# 快速开始

从课程组仓库获取代码。以下命令均在项目根目录执行。

```bash
git clone https://github.com/CSIntro04/tiny-llm.git
cd tiny-llm
```

## 选环境

使用 Miniconda 和 Python 3.12。macOS 或没有 NVIDIA 显卡的机器用 CPU 环境。

```bash
conda env create -f environment-cpu.yml
conda activate tiny-llm
python src/check_env.py
```

CUDA 机器把第一个命令的文件换成 `environment.yml`。RTX 50 系列需要支持其架构的 PyTorch 构建，检查 PyTorch ≥ 2.7、CUDA ≥ 12.8。安装渠道和清华 TUNA 镜像配置见 [环境设计](../design/01-environment.md)。

## 浏览实验数据

演示的 React 前端已随仓库构建。直接启动后打开 [本地界面](http://127.0.0.1:7860)，在「实验数据」中查看训练曲线、架构消融和 KV Cache 记录。这个入口只需要 Python 环境。

```bash
python app/server.py --preload none
```

## 使用训练好的模型续写

从[交大云盘](https://pan.sjtu.edu.cn/web/share/a028b655659437d77e18fdd72990daa8)选择基础权重包 `tiny-llm-weights.tar`（约 701 MB），下载到新克隆的项目根目录。仓库已提供配套分词器。下面的命令只提取三个模型的权重，保留已有文件。先用命令行试写一句，再启动网页。没有 CUDA 时会自动使用 CPU。

```bash
tar -xkf tiny-llm-weights.tar -C runs/ s10m/ckpt_best.pt s50m/ckpt_best.pt s100m/ckpt_best.pt
python src/sample.py --run runs/s10m --prompt "Once upon a time" --max_new_tokens 16 --seed 42
python app/server.py --preload all
```

在网页「手稿创作」中选择 checkpoint，在「生成对比」中使用相同 prompt、采样参数和 seed 比较模型规模。需要备用界面时，停止 FastAPI 后运行 `python app/app.py --preload all`。

| 要做的事 | 所需文件 |
| --- | --- |
| 体验三档模型 | 基础权重包中的 `ckpt_best.pt` 和配套分词器 |
| 运行 GPT 与完整 Llama 式的架构对比 | 演示所用架构 run 的 `ckpt_last.pt` 和配套分词器。具体 run 从 `app/common.py` 的 `ARCHITECTURE_RUNS` 核对 |
| 复算架构实验指标 | 最终 checkpoint、固定验证集及其元数据。按 [s10m 复评](../report/training_llama_ablation.md#8-从网盘复评三个-seed) 和 [s100m 复评](../report/training_s100m_architecture.md#6-重跑已完成批次的固定窗口复评) 操作 |
| 从中断处继续训练 | 原始训练 checkpoint 和匹配的训练数据。参见 [断点续训](./training.md#产物与断点续训) |

复评实验 F 时，从[交大云盘](https://pan.sjtu.edu.cn/web/share/a028b655659437d77e18fdd72990daa8)另行下载 `tiny-llm-architecture-reeval.tar` 和同名的 `.sha256` 校验文件。对附带 SHA-256 文件的归档，先在归档所在目录执行 `shasum -a 256 -c <校验文件>`，再查看 `tar -tf <归档>` 的目录层级。复评包可能同时包含 `runs/` 与 `data/processed/`，应在独立副本中按包内说明解压。

## 自检与排查

- 有基础权重时运行 `python src/demo_check.py`，核对环境、三个 checkpoint 和历史生成参考。运行 `pytest tests/` 可检查数据、模型、训练、采样、评估、导出和接口。
- 网页有实验数据但没有可选模型时，检查 `runs/<run>/` 下的 checkpoint 文件名和分词器元数据。
- 端口已占用时，用 `python app/server.py --port 8000` 换端口。更改 React 界面后，按 [前端开发说明](https://github.com/CSIntro04/tiny-llm/blob/main/app/web/README.md) 重建 `app/web/dist/`。
- 从头训练请走 [数据与训练流程](./training.md)。无 GPU 的完整历史案例见 [CPU 环境复现记录](../report/reproduction.md)。
