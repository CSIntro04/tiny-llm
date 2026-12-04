# 数据准备与训练复现

按 [快速开始](./getting-started.md) 建立 Python 环境。命令在项目根目录运行。每次新训练都使用独立的 `--name`。

## 准备数据

预处理按来源读取 SmolLM-Corpus 1B 子集和 TinyStories 的指定 Parquet 分片。清洗移除无效文本。SmolLM 按文档内容的哈希切出验证集，相同文本会被分到同一侧；TinyStories 使用官方验证分片。分词器训练只使用训练集，编码后分别保存各来源的训练与验证流。文本之间用 EOS 分隔，磁盘上的 token ID 保存为 uint16。SmolLM 默认验证比例为 0.005，实际选择方式见 [数据说明](../report/data.md)。

```bash
# 在干净副本中先准备小数据，避免覆盖正式训练使用的文件。
python src/prepare.py --datasets smollm,tinystories --tokenizer bpe --vocab_size 8192 --shards 1

# 正式数据在另一个干净副本中准备。开始前确认磁盘剩余至少 12 GB。
python src/prepare.py --datasets smollm,tinystories --tokenizer bpe --vocab_size 8192 --shards all
```

`meta.json` 记录语料统计、词表及分词器文件信息和自然混合权重。`data.mix: natural` 按各来源训练 token 比例混合。配置显式权重时，由训练入口归一化。两个拆分的 `.bin`、元数据和分词器必须来自同一处理版本。小样本数据只用于流程排查。

## 冒烟与配置

```bash
python src/model.py
python src/train.py --config configs/debug.yaml --name smoke_docs_debug \
  --max_iters 50 --batch_size 4 --eval_iters 2 --dtype float32 --compile false
```

重复运行时更换实验名。训练器读取 YAML，并接受成对的 `--键 值` 覆盖已有字段。关键设置分布在顶层 `seed`、`dtype`、`compile`，以及 `model`、`data` 和 `train` 三节。预计超过十分钟的训练先与课程组确认。

| 设置 | 含义 |
| --- | --- |
| `batch_size` × `grad_accum` × `block_size` | 每次优化器更新处理的 token 数 |
| `lr`、`min_lr`、`warmup_iters` | 线性增大学习率后，按 cosine 调度衰减到下限 |
| `max_iters`、`stop_iter` | 完整训练步数，及可选的本次提前退出步数 |
| `eval_interval`、`eval_iters` | 验证频率和每个来源抽取的评估 batch 数 |

## 优化器与验证

微批次的损失除以累积次数再反向传播。累积完应用全局梯度裁剪，更新 AdamW 并清空梯度。这样可在显存受限时缩小单次前向的批大小，同时保持每个更新步处理的 token 数。CUDA 正式训练用 BF16 autocast，CPU 冒烟可用 float32。

训练期间按来源计算验证交叉熵，并按混合权重汇总。读取最终训练结果时应同时检查各来源和加权指标。正式配置见 [训练设置](../report/model.md#4-训练设置)。架构实验需遵循 [s10m](../report/training_llama_ablation.md) 和 [s100m](../report/training_s100m_architecture.md) 的统一数据、预算和评估流程。

## 产物与断点续训

`runs/<name>/` 保存解析后的 `config.yaml`、元数据、`log.csv`、`loss_curve.png` 和 checkpoint。`ckpt_last.pt` 对应最近保存点，`ckpt_best.pt` 对应历史最低验证 loss，正式配置还可在指定 token 预算处存档。完整 checkpoint 包含模型、AdamW 状态、步数、验证最优值和随机数状态。发布权重可用于推理和评估，续训依赖原始快照。

```bash
python src/train.py --config runs/smoke_docs_debug/config.yaml --resume
```

执行时把 `smoke_docs_debug` 替换为实际目录名。若上一段使用 `--stop_iter` 暂停，续训时将它覆盖到下一暂停点，或传入 `--stop_iter null` 跑完原计划。保留 `max_iters` 可维持原有的学习率计划。

## 常见故障

- 文件缺失时核对 `data.dir`、来源列表及 train/val 文件。训练、生成之间发生词表尺寸错误时，核对 tokenizer 与 checkpoint 的版本。
- CUDA 显存不足时先减小 micro-batch，并相应增加梯度累积，再考虑缩短上下文或开启梯度检查点。梯度检查点用反向阶段重算部分前向来节省激活显存。
- 更改模型或训练逻辑后，按 [开发指南](../DEVELOPING.md) 运行 pytest，并用 `--overfit` 在一个固定 batch 上确认 loss 能接近零。
