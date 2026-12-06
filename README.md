# tiny-llm：从零训练迷你语言模型（B03）

[在线技术文档](https://csintro04.github.io/tiny-llm/) · [仓库文档索引](docs/README.md)

上海交通大学 Fall 2026 计算机科学导论小组项目。我们手写 Decoder-only Transformer，在 SmolLM-Corpus 1B 子集与 TinyStories 混合语料上，用自训练的 BPE-8192 词表做 next-token prediction。

| 实验主线 | 研究问题与结果 |
|---|---|
| [三种规模的模型训练](#模型规模) | s10m、s50m、s100m 的最终加权验证 loss 为 3.098、2.543、2.409。 |
| [s10m / s100m 架构消融](#架构消融) | 完整 Llama 式相对同档 GPT 的加权验证 loss 分别降低约 3.9% 和 1.46%。 |
| [KV Cache 推理加速](#kv-cache) | 在 RTX 5060 Laptop GPU 上，233-token prompt 下 s100m 加速 1.67×，s10m 为 0.98×。 |

![Llama 式 100M 在本机 CPU 上的 KV Cache 开关对比](docs/figures/app_compare.png)

同一个 prompt、同样的采样参数（T=0.8，top-k=50，seed=42）下三个模型的续写：

| prompt | s10m（0.01B） | s50m（0.05B） | s100m（0.1B） |
|---|---|---|---|
| Once upon a time | , there was a little boy named Timmy. Timmy loved to play with his toy car all day long. One day, Timmy's mommy gave him a big package of a new toy car… | , there was a little boy named Timmy. Timmy loved to play with his toy cars and trucks. One day, Timmy's mommy gave him a big box of blocks… | , there was a little boy named Timmy… One day, Timmy's mom told him it was time to take a bath. Timmy didn't want to stop playing, but he knew he had to listen to his mom. |
| The French Revolution began | in the aftermath of the Revolution, and the Roman Empire was the first settlement of the Roman Empire… | in the afternoon of 1864, and the French Revolution resulted in the establishment of its own government. Under Louis XIV's rule… | in the aftermath of the Revolutionary War, and on 17 September 1789, the French Revolution was declared an international war of war… |

三个模型都能写出通顺的儿童故事；说明文要到 0.1B 才开始"像样"，但事实仍然经常是编的。

---

## 快速运行 demo

不训练、只想打开界面看效果，三步：

```bash
# 1. 建环境（只需一次；镜像配置见第 1 节）
conda env create -f environment.yml        # 没有 NVIDIA 显卡（Mac 等）改用 environment-cpu.yml
conda activate tiny-llm

# 2. 下载训练好的模型（只需一次）：从第 4 节的交大云盘链接下载 tiny-llm-weights.tar，放到项目根目录后
tar xf tiny-llm-weights.tar -C runs/      # 得到 runs/{s10m,s50m,s100m}/ckpt_best.pt

# 3. 启动界面（在项目根目录运行）
python app/server.py --preload all
```

然后在浏览器打开 <http://127.0.0.1:7860>（WSL2 里启动的话，直接用 Windows 的浏览器打开这个地址即可）。

- 不需要 Node.js / pnpm：前端已经构建好放在 `app/web/dist/`，字体也打包在里面，**断网也能用**。
- 没有 GPU 也能跑（自动用 CPU，s100m 约 25 tok/s）。
- 想先确认一切正常：`python src/demo_check.py`（检查 GPU、三个 checkpoint、生成结果是否与记录一致）。
- 网页打不开时的备用界面：`python app/app.py --preload all`（Gradio 版，功能相同，没有流式输出）。
- 页面里有什么、怎么用，见第 6 节；答辩现场的演示流程见 `docs/defense/demo.md`。

## 1. 环境

开发机：RTX 5060 Ti 8GB（WSL2）；正式训练：云端 RTX 5090 32GB。两者都是 Blackwell（sm_120），**必须 PyTorch ≥ 2.7、CUDA ≥ 12.8**。

装之前先确认三件事（2026-11-20 在一台干净的 Linux 机器上从头复现时踩过坑）：

```bash
conda env list                # 已有同名 tiny-llm 时 conda env create 会直接失败：先换环境名或删旧环境
conda config --show-sources   # 要看的两个位置：~/.condarc 和 ~/miniconda3/.condarc（Miniconda 自带的会合并进来）
df -h .                       # 全量数据 + 训练输出，至少留 12GB
```

如果输出里还有 `defaults` 频道，按 [docs/design/01-environment.md 第 1 节](docs/design/01-environment.md) 去掉：`defaults` 和 `conda-forge` 混装容易出现 ABI 冲突，求解也会变慢。

1. 安装 Miniconda（安装包可从 TUNA 镜像 `https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/` 下载）。
2. 把 conda 和 pip 指向清华 TUNA 镜像。`~/.condarc`：

   ```yaml
   channels:
     - conda-forge
   show_channel_urls: true
   channel_priority: strict
   default_channels:
     - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
   custom_channels:
     conda-forge: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
   ```

   ```bash
   conda clean -i
   pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
   ```

3. 创建环境并自检：

   ```bash
   conda env create -f environment.yml     # 只用 conda-forge，PyTorch 2.14.1 + CUDA 12.9
   conda activate tiny-llm
   python src/check_env.py                 # 检查 GPU、bf16、SDPA、torch.compile
   ```

   在新机器上只走 conda-forge（TUNA 镜像）实测：环境创建 **94 秒**，`check_env.py` 全部通过（2026-11-20，18 核 CPU）。

详见 [docs/design/01-environment.md](docs/design/01-environment.md)。原生 Windows 上把配置里的 `compile` 设成 `false`。

**没有 NVIDIA 显卡（MacBook、无独显电脑）**：第 3 步改用 `conda env create -f environment-cpu.yml`（CPU 版 PyTorch，环境名同样是 `tiny-llm`），其余命令不变。`check_env.py` 会自动按 CPU 模式检查，训练时自动关闭 `torch.compile`。CPU 适合跑界面、生成、测试和 debug 模型，正式规模的训练还是要用 GPU。Mac 需要 Apple 芯片和 macOS 12+。详见 [01-environment.md 第 6.1 节](docs/design/01-environment.md)。

**CPU 上训练要加 `--dtype float32`**：配置默认 `dtype: bfloat16`，GPU 上没问题，但 CPU 要把 bf16 矩阵乘法交给硬件。支持 AVX512-BF16 的 CPU（Zen 4 等）可以直接跑；Intel 12 代以后的大小核（如 Core Ultra）没有 AVX512/AMX，bf16 会退化到极慢的软件实现——实测 30 分钟走不完 1 步，改成 fp32 后 2.4 秒/步（约 6.3k tok/s）。所以纯 CPU 复现用：

```bash
python src/train.py --config configs/debug.yaml --name my_debug --dtype float32
```

## 2. 数据

```bash
# 全量：下载约 3.5GB parquet，清洗、切验证集、训练 BPE-8192、编码成 uint16 的 .bin
python src/prepare.py --datasets smollm,tinystories --tokenizer bpe --vocab_size 8192 --shards all
# 快速版：每个来源只下 1 个分片（约 0.57GB，3–4 分钟），够跑 debug 模型
python src/prepare.py --datasets smollm,tinystories --tokenizer bpe --vocab_size 8192 --shards 1
```

如果 `huggingface.co` 连不上（国内网络下 DNS 解析失败是常见现象），先设镜像再跑同一条命令：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

下载会跳过已存在的文件，中断后重跑即可续上；但 `meta.json`、`tokenizer.json` 会重新生成（这两个文件在 git 里，建议在副本里跑，别覆盖主仓库的统计）。

- 需要至少 12GB 磁盘空间。全量用时约 25 分钟（编码约 13 分钟，6 核 CPU；下载看网速）。
- `--shards 1` 实测（2026-11-20，18 核 CPU）：下载 541MB，整条命令 **3 分 36 秒**（训练 BPE 58 秒 + 编码约 1 分半）；得到训练集 **2.54 亿 token**（SmolLM 1.32 亿 + TinyStories 1.22 亿，自然比例 52.1 : 47.9），验证集 549 万 token。debug 模型只训练约 2000 万 token，这个规模足够。
- 输出在 `data/processed/`：`{smollm,tinystories}_{train,val}.bin`、`meta.json`、`tokenizer.json`（后两个已经在 git 里）。
- 全量统计：训练集 16.3 亿 token（SmolLM 11.46 亿 + TinyStories 4.85 亿，自然比例约 70:30），验证集 1054 万 token。

来源、许可、清洗规则和丢弃统计见 [docs/report/data.md](docs/report/data.md)。

## 3. 训练

| 配置 | 结构（层/维/头） | 总参数 | 训练 token | 5090 用时 | 5090 显存峰值 | 本地 8GB 显卡的覆盖参数 |
|---|---|---|---|---|---|---|
| `configs/debug.yaml` | 4 / 256 / 4 | 5.39M | ~2000 万 | 本地 5060 Ti 约 1 分钟 | 1.6GB（本地） | 不需要 |
| `configs/s10m.yaml` | 6 / 384 / 6 | 13.99M | 3 亿 | 4.6 分钟 | 9.2GB | `--batch_size 64 --grad_accum 4` |
| `configs/s50m.yaml` | 10 / 640 / 10 | 54.81M | 10 亿 | 45 分钟 | 10.4GB | `--batch_size 32 --grad_accum 8` |
| `configs/s100m.yaml` | 14 / 768 / 12 | 105.92M | 15 亿 | 1 小时 56 分 | 16.5GB | `--batch_size 16 --grad_accum 16` |

```bash
python src/train.py --config configs/s10m.yaml                                 # 正式训练（5090）
python src/train.py --config configs/s10m.yaml --batch_size 64 --grad_accum 4  # 本地 8GB 显卡
python src/train.py --config configs/debug.yaml --name my_smoke --max_iters 50 # 冒烟测试
python src/train.py --config configs/debug.yaml --name my_overfit --overfit    # 过拟合测试：loss 应接近 0
python src/train.py --config configs/s100m.yaml --resume                       # 从 runs/s100m/ckpt_last.pt 续训
```

- 配置里的任何键都可以用 `--键 值` 覆盖（如 `--max_iters`、`--lr`、`--name`）。覆盖 batch 时保持 `batch_size × grad_accum = 256`，有效 batch 就和正式训练相同（131072 token/步）。
- 输出在 `runs/<name>/`：`config.yaml`（完整配置副本）、`log.csv`（step、train/val loss、学习率、tok/s、显存）、`loss_curve.png`、`ckpt_last.pt`、`ckpt_best.pt`、`ckpt_tok{100,300,1000}M.pt`。
- 本地 5060 Ti 上 s10m 约 18 分钟、s50m 约 3.6 小时、s100m 约 9 小时（冒烟实测吞吐估算）。
- 纯 CPU（18 核，`--dtype float32`）跑完整 debug 1200 步：训练 **50.8 分钟**，整条命令约 66 分钟（含 7 次评估和启动开销）；val loss 从 9.06 降到 **3.99**。不加 `--dtype float32` 会卡在 bf16，见第 1 节说明。

## 4. 下载训练好的模型（不想自己训练）

checkpoint 不进 git。原版演示包包含三个正式模型的仅权重 checkpoint，共 701 MB，可用于生成和评估。续训需要另存的完整 checkpoint。

- 交大云盘：<https://pan.sjtu.edu.cn/web/share/a028b655659437d77e18fdd72990daa8>（分享页包含多个归档文件，下载 demo 权重时选择 `tiny-llm-weights.tar`）
- 在项目根目录解压：`tar xf tiny-llm-weights.tar -C runs/`，得到 `runs/{s10m,s50m,s100m}/ckpt_best.pt`

自己训练完也可以这样导出：`python src/export.py --runs runs/s10m runs/s50m runs/s100m --out release/`。

实验 F 的三 seed 复评包已上传网盘。下载 `tiny-llm-architecture-reeval.tar` 和 `tiny-llm-architecture-reeval.tar.sha256`，约 1 GB。包内含 18 组最终权重、固定验证数据、分词器和原始复评表。在同版仓库的干净副本中校验、解包并复评。[训练手册第 8 步](docs/report/training_llama_ablation.md#8-从网盘复评三个-seed)

## 5. 命令行生成

```bash
python src/sample.py --run runs/s100m --prompt "Once upon a time"
python src/sample.py --run runs/s100m --prompt "Photosynthesis is the process" \
    --max_new_tokens 200 --temperature 0.8 --top_k 50 --top_p 0.95 --num_samples 3 --seed 42
python src/sample.py --run runs/s100m --ckpt ckpt_tok300M.pt --prompt "Once upon a time"  # 训练中途的模型
```

`--temperature 0` 是 greedy；`--top_k 0` 表示不限制。生成默认使用 KV cache；加 `--no_cache` 可关闭，用于对比旧速度。

没有 GPU 时自动用 CPU（默认的 `--device cuda` 检测不到显卡会退回 cpu）：debug 模型生成 80 个 token 实测 0.35 秒（**230 tok/s**，18 核 CPU）。刚训练完可以直接试：

```bash
python src/sample.py --run runs/repro_debug --prompt "Once upon a time" --max_new_tokens 80 --seed 42
```

## 6. 交互界面

```bash
python app/server.py                 # 网页界面，浏览器打开 http://127.0.0.1:7860
python app/server.py --preload all   # 启动时就加载三个正式模型（答辩演示用），约 0.74GB 显存
python app/server.py --port 8000     # 换端口
python app/app.py --preload all      # 备用：Gradio 版界面
```

架构：`app/server.py`（FastAPI 后端，生成复用 `src/sample.py`）+ `app/web/`（React + shadcn/ui 前端）。生成结果通过 SSE 流式返回，文字逐 token 出现；同一 seed 下与 `src/sample.py` 命令行的结果完全一致。

- **手稿创作**支持选择 checkpoint、调整采样参数、开关 KV Cache 和停止生成。实验 F、G 各组最终权重放在原 run 的 `runs/<run>/ckpt_last.pt` 后，对应的 GPT 与 Llama 式 10M、100M 模型会出现在下拉框。
- **生成对比**用同一个 prompt、同一组采样参数和同一 seed，依次展示续写。选择「模型规模」比较三个规模，选择「模型架构」比较同规模的 GPT 与 Llama 式，选择「KV Cache」查看同一个模型开关缓存时的输出、耗时和吞吐。
- **实验数据**下可切换模型规模、架构消融、KV Cache、对比图画廊和完整结果表。只看实验数据可用 `python app/server.py --preload none`，无需下载权重。

![手稿创作中的 Llama 式 100M 续写与 KV Cache 开关](docs/figures/app_single.png)

运行界面只需要 `tiny-llm` 环境：前端构建产物 `app/web/dist/` 已提交，`node_modules/` 不提交。修改前端需要 Node.js + pnpm（`conda env create -f app/web/environment.yml`），步骤见 `app/web/README.md`。

## 7. 结果摘要

### 模型规模

下表的加权验证 loss 来自三次正式训练日志。训练预算为约 3 亿、10 亿、15 亿 token。

| 模型 | 总参数 | 训练 token | val loss（加权） | SmolLM | TinyStories | 困惑度 | 5090 训练时长 |
|---|---|---|---|---|---|---|---|
| s10m | 13.99M | 0.30B | 3.098 | 3.629 | 1.845 | 22.2 | 4.6 min |
| s50m | 54.81M | 1.00B | 2.543 | 3.016 | 1.426 | 12.7 | 45.2 min |
| s100m | 105.92M | 1.50B | 2.409 | 2.865 | 1.330 | 11.1 | 115.9 min |

![val loss](docs/figures/val_overlay_tokens.png)

相同已训练 token 数下，大模型的验证 loss 也更低。五人盲评中，故事的评分到 0.05B 后提升有限，说明文到 0.1B 仍有改善。[实验 A 图表、盲评和复现命令](docs/report/experiments.md#实验-a模型规模)

### 架构消融

- **s10m** 在约 3 亿 token、六组架构、三个 seed 的固定窗口复评中，完整 Llama 式比 GPT 平均低约 3.9%，比仅 RoPE 平均低约 0.35%。RoPE 是改善最大的单项改动。[实验 F 与配对差值图](docs/report/experiments.md#实验-fs10m-架构消融)
- **s100m** 在约 15 亿 token、四组架构、seed `1337` 的固定窗口复评中，完整 Llama 式为 2.359，比 GPT 低 0.035（1.46%），比仅 RoPE 低 0.005。云端对原 checkpoint 重跑复评，结果在表格精度下一致。[实验 G 与训练曲线](docs/report/experiments.md#实验-gs100m-架构消融)

### KV Cache

生成时缓存每层历史 token 的 K/V，后续只前向新 token。RTX 5060 Laptop GPU 的 BF16、batch=1 实测中，233-token prompt 上 s100m 从 171 提升到 286 tok/s（1.67×），s10m 从 704 变为 688 tok/s（0.98×）。[实验 D、流程图与测速命令](docs/report/experiments.md#实验-dkv-cache-生成加速)

### 其他对照实验

- **实验 B（采样参数）**：greedy / 低温度会整句复读，T=1.5 会编出不存在的词；top-k=50 能在高温下兜底。推荐 T=0.7–0.8 + top-k=50。
- **实验 C（字符级 vs BPE）**：不同分词器的 loss 不能直接比，要换成 bits-per-byte。相同 token 预算下 BPE 更好（SmolLM 1.367 vs 1.602 bpb）。
- **实验 E（训练设置）**：s10m 上 lr 2e-3 比 1e-3 好（3.094 → 2.975），5e-4 欠拟合（3.256）；只用 TinyStories 把 TinyStories val 从 1.849 降到 1.559，但失去 SmolLM 能力。本机对照与云端 s10m 只差 0.13%。

完整结果、图表、样例和盲评见 [docs/report/experiments.md](docs/report/experiments.md)。模型结构和参数量见 [docs/report/model.md](docs/report/model.md)。

## 8. 测试

```bash
pytest tests/        # 数据、模型（形状/因果性/注意力等价/KV cache/过拟合）、训练、采样、评估、导出
python src/model.py  # 打印四档配置的参数量（按组件拆分）
```

在干净副本里（还没有 checkpoint）预期 **44 passed, 7 skipped**：跳过的是 `tests/test_server.py` 里需要 `runs/s10m/ckpt_best.pt` 的 7 个用例；按第 4 节下载权重或自己训练后再跑就会全部执行。2026-11-20 首次复现时是 35 passed（KV cache 扩展新增了 9 个测试），当时实测约 27 秒（18 核 CPU）。

## 目录结构

```
configs/      实验配置（debug / s10m / s50m / s100m / s10m_char）
src/          tokenizer.py  prepare.py  model.py  train.py  sample.py  utils.py
              evaluate.py  eval_prompts.py  bench_kv_cache.py  plot_compare.py  score_blind.py  export.py
              demo_check.py  check_env.py
app/          server.py（FastAPI 后端）  web/（React + shadcn/ui 前端）  app.py（Gradio 备用界面）  common.py
tests/        pytest 测试
data/         raw/（下载的 parquet，不进 git）  processed/（bin 不进 git；meta.json、tokenizer.json 进 git）
runs/         每次训练的输出（checkpoint 不进 git）
docs/         design/（阶段文档 00–08）  report/（数据、模型、实验）  defense/（问答、演示、PPT）
              results/（生成样例、盲评）  figures/（图和结果表）
```

文档索引见 [docs/README.md](docs/README.md)；要在这个项目上继续开发，先读 [docs/DEVELOPING.md](docs/DEVELOPING.md)。

## 数据许可

- SmolLM-Corpus 1B 子集（[ecreeth/1b-smollm-corpus](https://huggingface.co/datasets/ecreeth/1b-smollm-corpus)，源自 HuggingFaceTB/smollm-corpus）：**ODC-By 1.0**，使用时需署名。
- TinyStories（[roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)）：**CDLA-Sharing-1.0**，再分发数据需使用同样的许可。
- 本仓库不包含原始数据，只包含在它们上面训练出的分词器和统计信息。

## 参考文献

1. Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS. https://arxiv.org/abs/1706.03762
2. Karpathy, A. *nanoGPT*. https://github.com/karpathy/nanoGPT
3. HuggingFace LLM Course, Chapter 7.6: Training a causal language model from scratch. https://huggingface.co/learn/llm-course/en/chapter7/6
4. https://dujh22.github.io/Dujinhua_wiki/aml2024/
5. Eldan, R. & Li, Y. (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* https://arxiv.org/abs/2305.07759
6. Ben Allal, L. et al. (2024). *SmolLM-Corpus*. https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus
7. Lozhkov, A. et al. (2024). *FineWeb-Edu*. https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
8. Hoffmann, J. et al. (2022). *Training Compute-Optimal Large Language Models*（Chinchilla）. https://arxiv.org/abs/2203.15556
