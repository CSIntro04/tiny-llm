# s10m Llama 式架构消融训练手册

用同一台机器从头训练六组模型。每组训练 **2,290 步，共 300,154,880 token**。原版 GPT 是对照组，四个单项组用于判断各项改动的效果，完整组用于判断四项组合的效果。

## 1. 进入仓库并检查显卡

以下命令在 Linux 或 WSL2 的 **Bash** 中执行。服务器通过 SSH 登录时，可以先运行 `tmux new -s s10m-arch`，断开后用 `tmux attach -t s10m-arch` 回到同一个终端。

```bash
cd /实际路径/tiny-llm
test -f configs/s10m_arch.yaml && test -f src/model.py
nvidia-smi
df -h .
conda env list
```

如果训练机已有项目，先从当前工作区同步 `configs/s10m_arch.yaml`、`src/model.py`、`src/plot_compare.py` 和 `src/eval_prompts.py`。如果还没有 `tiny-llm` 环境，先[配置清华 TUNA 镜像](../design/01-environment.md#1-配置-conda-镜像condarc)，再按[快速开始](../guide/getting-started.md#选环境)创建环境。

```bash
# 首次创建环境时执行
conda env create -f environment.yml

# 每次开启新会话时执行
conda activate tiny-llm
python src/check_env.py
```

确认自检识别出实际使用的 RTX GPU，且 BF16、SDPA 检查通过。两张卡都要求 PyTorch ≥ 2.7、CUDA ≥ 12.8。Linux 或 WSL2 默认开启 `torch.compile`。如果在原生 Windows 的 Bash 中操作，或编译检查是唯一失败项，在第 3 步为该机器的所有组统一设 `compile=false`。

## 2. 准备同一份训练数据

优先从原训练机复制完整的 `data/processed/`，让四个 token 文件、分词器和混合比例来自同一份数据。运行下列命令，确认每个文件都有内容。

```bash
for file in data/processed/{smollm,tinystories}_{train,val}.bin \
            data/processed/{meta,tokenizer}.json; do
    if [[ -s "$file" ]]; then
        printf 'OK      %s\n' "$file"
    else
        printf 'MISSING %s\n' "$file"
    fi
done
```

拿不到全量数据时，从用于本次训练的仓库副本重新生成。下载前至少留 **12 GB** 给数据准备，另外留约 **6 GB** 给六组冒烟和正式 checkpoint。数据准备会重新写入 `data/processed/` 下的元数据和分词器。

```bash
python src/prepare.py --datasets smollm,tinystories \
  --tokenizer bpe --vocab_size 8192 --shards all
```

生成后重新执行文件检查。完整语料的自然混合比例约为 SmolLM 70% 和 TinyStories 30%。六组都使用这一份数据。

## 3. 选择机器并定义训练命令

正式对比在一台 GPU 上跑完六组。下列设置都保持每步 **131,072 token**。

| 机器 | `batch` | `accum` | 六组有效训练时间粗估 |
|---|---:|---:|---:|
| RTX 5090 32GB | 128 | 2 | 约 28 分钟 |
| RTX 5060 Ti 8GB | 64 | 4 | 约 1 小时 48 分钟 |
| 5060 Ti 显存不足时 | 32 | 8 | 用冒烟吞吐重算 |

时间按原版历史吞吐估算。编译、验证和存档计入额外墙钟时间。选定机器后，在**同一个 Bash 会话**粘贴下列代码。记下输出的 `tag`，重连后可以用它定位这轮训练。

```bash
batch=128; accum=2        # RTX 5090
# batch=64; accum=4       # RTX 5060 Ti 8GB
compile=true              # 原生 Windows 或统一使用 eager 时，改为 false
tag="$(date +%Y%m%d_%H%M%S)"
groups=(gpt rope swiglu rmsnorm no_bias llama)
printf '本轮 tag=%s，batch=%s，accum=%s，compile=%s\n' "$tag" "$batch" "$accum" "$compile"

run_arch() {
    local variant="$1" name="$2"
    local -a flags=()
    shift 2
    case "$variant" in
        gpt) ;;
        rope|swiglu|rmsnorm) flags=("--$variant" true) ;;
        no_bias) flags=(--bias false) ;;
        llama) flags=(--rope true --swiglu true --rmsnorm true --bias false) ;;
        *) printf '未知组名 %s\n' "$variant" >&2; return 2 ;;
    esac
    python src/train.py --config configs/s10m_arch.yaml --name "$name" \
      --batch_size "$batch" --grad_accum "$accum" --compile "$compile" \
      "${flags[@]}" "$@"
}
```

原版 `gpt` 使用配置默认值。`rope`、`swiglu`、`rmsnorm`、`no_bias` 各改一项。`rmsnorm` 组保留偏置，`llama` 才同时启用四项改动。[模型实现和六组参数量](model.md#s10m-架构变体)

## 4. 做 50 步冒烟并估算时间

先跑完整组，观察 `参数量`、`设备 cuda`、`131,072 token/步` 和最终 `完成：step 50`。完整组应显示约 13.77M 总参数。若 5060 Ti 报 CUDA OOM，改为 `batch=32; accum=8` 后重跑。下面的冒烟目录名包含 batch，改 batch 后会写入新目录。

```bash
time run_arch llama "smoke_arch_llama_b${batch}_${tag}" --stop_iter 50 --eval_iters 2
```

完整组成功后，用同样设置验证其他五组。`--stop_iter 50` 会保留正式训练的学习率计划。

```bash
for group in gpt rope swiglu rmsnorm no_bias; do
    time run_arch "$group" "smoke_arch_${group}_b${batch}_${tag}" \
      --stop_iter 50 --eval_iters 2 || break
done
```

如果任一组需要换 batch 或编译设置，用新 `tag` 和统一设置重新做六组冒烟。根据各组末三条训练日志的吞吐估时，显存取 `log.csv` 内的最大 `mem_gb`。下列命令还会拒绝未跑到第 50 步的记录。

```bash
python - "$tag" "$batch" "${groups[@]}" <<'PY'
import csv
import sys
from pathlib import Path
from statistics import mean

tag, batch, *groups = sys.argv[1:]
total = 0.0
for group in groups:
    path = Path("runs") / f"smoke_arch_{group}_b{batch}_{tag}" / "log.csv"
    with path.open() as file:
        rows = list(csv.DictReader(file))
    if not rows or int(rows[-1]["step"]) != 50 or not rows[-1]["val_loss"]:
        raise SystemExit(f"冒烟尚未完成：{path}")
    speeds = [float(row["tokens_per_sec"]) for row in rows if row["tokens_per_sec"]]
    speed = mean(speeds[-3:])
    memory = max(float(row["mem_gb"]) for row in rows if row["mem_gb"])
    minutes = 300_154_880 / speed / 60
    total += minutes
    print(f"{group:8s} {speed:>10,.0f} tok/s  {memory:.2f} GB  预计 {minutes:.1f} 分钟")
print(f"合计约 {total:.1f} 分钟有效训练")
PY
```

## 5. 正式训练六组

确认六组冒烟成功、显存和耗时符合预期后，执行下面的循环。每组分别写入 `runs/s10m_arch_<组名>_<tag>/`。

```bash
for group in "${groups[@]}"; do
    time run_arch "$group" "s10m_arch_${group}_${tag}" || break
done
```

每完成一组，终端会显示 `完成：step 2290`。目录内的 `log.csv` 记录 train/val loss、吞吐和显存，`config.yaml` 保存完整配置，`ckpt_last.pt` 保存最终权重和续训状态。

如果 SSH 断开，先回到 tmux 检查训练进程。如果训练确实停止并已保存 `ckpt_last.pt`，可以从那个 checkpoint 继续。例如恢复 `rope` 组：

```bash
run_arch rope "s10m_arch_rope_${tag}" --resume
```

如果打开了新 Bash，会话里重新粘贴第 3 步，再把 `tag`、batch、累积步数和编译设置恢复为原 run 的值。若还没有 `ckpt_last.pt`，换新 run 名从头跑。恢复后接着启动尚未跑过的组。中断发生在两个 checkpoint 之间时，日志可能含重复 step，做性能对比时优先使用同设置下连续完成的 run。

## 6. 生成对比图、验证表和续写样例

先在当前 Bash 会话检查评测用的 Python 和分词依赖。

```bash
conda activate tiny-llm
python -c "import sys; print(sys.executable); import tokenizers; print(tokenizers.__version__)"
```

如果报 `ModuleNotFoundError: No module named 'tokenizers'`，在同一个环境安装项目锁定的版本，再重新运行上面的导入检查。

```bash
conda install -n tiny-llm -c conda-forge tokenizers=0.23.3
```

`plot_compare.py` 只读取训练日志和配置。`evaluate.py` 和 `eval_prompts.py` 会通过模型加载器导入分词器。如果图和 `results.md` 已生成，依赖修复后可以直接从下方的 `python src/evaluate.py loss ...` 继续，沿用本轮的 `runs`、`ckpts` 和 `out`，训练结果可直接复用。

六组都显示完成后，执行下面的代码。它先检查每组日志以第 2,290 步验证结果结束，再依次绘图、复评和生成。若某一组用新 run 名重新训练，在构造 `runs` 数组后将对应路径替换为实际目录。

```bash
runs=()
for group in "${groups[@]}"; do runs+=("runs/s10m_arch_${group}_${tag}"); done
ckpts=()
for run in "${runs[@]}"; do ckpts+=("$run/ckpt_last.pt"); done
out="docs/results/architecture_${tag}"

python - "${runs[@]}" <<'PY' &&
import csv
import sys
from pathlib import Path

for name in sys.argv[1:]:
    run = Path(name)
    with (run / "log.csv").open() as file:
        last = list(csv.DictReader(file))[-1]
    if (int(last["step"]) != 2290 or int(last["tokens"]) != 300_154_880
            or not last["val_loss"] or not (run / "ckpt_last.pt").is_file()):
        raise SystemExit(f"未找到完成的正式训练：{run}")
PY
python src/plot_compare.py --runs "${runs[@]}" --skip_scaling --out "$out" &&
python src/evaluate.py loss --ckpts "${ckpts[@]}" --out "$out/ckpt_eval.md" &&
python src/eval_prompts.py --runs "${runs[@]}" --grid architecture --out "$out/samples.jsonl"
```

| 输出 | 看什么 |
|---|---|
| `val_overlay_tokens.png` | 相同 token 预算下，哪组验证 loss 降得更快 |
| `ckpt_eval.md` | 同一批验证窗口上的最终加权、SmolLM 和 TinyStories loss |
| `results.md` | 最终困惑度、参数量、有效训练时间、吞吐和峰值显存 |
| `samples.md`、`samples.jsonl` | 同提示词、同采样参数、同 seed 的续写 |

先看各组相对同机 `gpt` 的最终 loss 差值，再看吞吐和显存。loss 越低越好。四个单项组分别与 GPT 对照，完整组的变化以实际数据为准。本轮结论适用于 s10m、种子 1337 和这套训练配方。

## 7. 从服务器下载结果

第 6 步完成后，**先把整个 `docs/results/architecture_<tag>/` 下载到本地的同名位置**。`<tag>` 用本轮实际值。打开 `results.md`、`ckpt_eval.md`、`samples.md` 和 `val_overlay_tokens.png` 就能查看六组对比结果。只查看这批结果时，下载这个目录就够了。

如果还要在本地继续实验，按用途补下载以下文件。

| 用途 | 额外下载的文件 |
|---|---|
| 重画对比图 | 六组实际 run 目录中的 `log.csv` 和 `config.yaml`，保留各自的 `runs/<run 名>/` 路径。 |
| 用某组模型本地续写 | 该组的 `ckpt_last.pt` 和 `meta.json`。把服务器的 `data/processed/tokenizer.json` 放到该组的 run 目录，与 `meta.json` 放在一起。 |
| 重新计算六组验证 loss | 下载六组的 `ckpt_last.pt`，保留各自的 run 目录。另从服务器下载 `data/processed/` 下的 `smollm_val.bin`、`tinystories_val.bin`、`meta.json` 和 `tokenizer.json`，保留原目录结构。 |

对比图重画和验证复评都可以把训练集和原始语料留在服务器上。

## 8. 从网盘复评三个 seed

下载 `tiny-llm-architecture-reeval.tar` 和 `tiny-llm-architecture-reeval.tar.sha256` 到仓库根目录。使用与训练一致的代码版本，选择一份干净的仓库副本，避免解包覆盖正在使用的 `runs/` 或验证数据。复评包约 1 GB，包含六种架构在 seed `1337`、`2027` 和 `2028` 下的 18 个仅权重 `ckpt_last.pt`，以及 SmolLM、TinyStories 验证数据、配套 tokenizer 和 `ckpt_eval_reference.md`。续训请使用服务器上的完整 checkpoint。

激活 `tiny-llm` 环境，在 Bash 中运行下面的命令。`--n_batches 100 --batch_size 16` 与原复评一致，每种语料使用约 0.82M 个验证 token。

```bash
shasum -a 256 -c tiny-llm-architecture-reeval.tar.sha256 &&
tar -xf tiny-llm-architecture-reeval.tar &&
(
    ckpts=()
    while IFS= read -r run; do
        ckpts+=("$run/ckpt_last.pt")
    done < runs.txt
    python src/evaluate.py loss --ckpts "${ckpts[@]}" \
      --n_batches 100 --batch_size 16 --out ckpt_eval_reproduced.md
)
```

确认 `ckpt_eval_reproduced.md` 有 18 行 checkpoint，每行都是 `300M`，再与 `ckpt_eval_reference.md` 比较。优先使用 5090 的 CUDA/BF16 环境复评原表数值。Mac 可以在 CPU 上运行，耗时和末位数值可能有差异。[三 seed 结果与对比图](experiments.md#三个-seed-的统一复评)
