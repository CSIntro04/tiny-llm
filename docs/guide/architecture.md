# 模型与系统数据流

项目实现的是英文自回归语言模型。训练时对序列每个位置预测下一个 token。生成时把采出的 token 拼回上下文，再预测下一个。

```text
Parquet → prepare.py → 分来源、分 split 的 token 文件 + tokenizer.json + meta.json
                           ↓
                    utils.get_batch → train.py → model.GPT
                                                     ↓
                                               checkpoint
                                                     ↓
                             CLI / FastAPI / Gradio ← sample.py
                                                     ↓
                               评估表、训练曲线、续写样例与盲评
```

## 数据到批次

`prepare.py` 负责下载、清洗、切分和编码。`tokenizer.py` 提供 BPE 和字符级接口。BPE 逐步合并常见的相邻符号，能用一个 token 表示常见子词，同时保留拆分较罕见单词的能力。字符级方案用独立字符作为单位，词表通常更小，同一文本通常需要更多 token。

`get_batch` 按配置权重为每个样本抽一个来源，用 `np.memmap` 从该来源读取连续 `T+1` 个 token。`x=t[:-1]`、`y=t[1:]`，堆叠后均为 `(B,T)` 的 int64 张量。一条窗口只来自同一语料来源，可能跨该来源中相邻文档的边界。清洗、EOS 和来源比例见 [数据集说明](../report/data.md)。

## 从 token ID 到 logits

| 步骤 | 张量形状 | 原理 |
| --- | --- | --- |
| 输入嵌入 | `(B,T) → (B,T,C)` | 查 token 表。GPT 基线叠加可学习的绝对位置嵌入 |
| 学习注意力投影 | `(B,T,C) → (B,H,T,D)` | 将 Q、K、V 各拆成 `H` 个头，`D=C/H` |
| 因果自注意力 | `(B,H,T,D) → (B,T,C)` | 用缩放后的 QK 点积对 V 加权。掩码只允许当前位置看见自己及更早位置，避免训练时读取未来答案 |
| 前馈与残差 | `(B,T,C) → (B,T,C)` | 每个位置独立做前馈变换，注意力和前馈分支各自与残差流相加 |
| 输出投影 | 训练 `(B,T,V)`，生成 `(B,1,V)` | 复用输入 token 嵌入矩阵作为输出权重。训练计算交叉熵，生成只需要最后一个位置 |

每个 Block 在注意力和前馈之前归一化，堆叠全部 Block 后再做最终归一化。主路径使用 PyTorch 的 scaled dot-product attention，由 PyTorch 按设备与输入选择内核。教学用 `manual_attn` 展开缩放、掩码和 softmax，测试对比两个实现。交叉熵是实际下一个 token 的负对数概率的平均值，下降表示模型对目标 token 分配了更高的概率。

## 规模与架构开关

词表默认 8,192，上下文默认 512，每头 64 维。debug、s10m、s50m、s100m 分别使用 4、6、10、14 层。正式规格约为 10.65M、49.24M、99.23M 非嵌入参数。参数总数还包含 token 嵌入和适用时的位置嵌入，权重共享只计一次。详细拆分见 [模型报告](../report/model.md)。

| 开关 | 张量在何处变化 | 目的 |
| --- | --- | --- |
| `rope` | 根据每个位置旋转 Q、K 的成对维度 | 将位置信息引入注意力点积，替代可学习的绝对位置表 |
| `swiglu` | 前馈分支将 SiLU 门控与另一条输入投影逐元素相乘 | 让一个投影控制另一个投影的激活，实验配置按相近参数预算比较 |
| `rmsnorm` | 以均方根缩放最后一维 | 用输入的幅度归一化，省去均值中心化 |
| `bias` | 控制线性层和归一化中的可选偏置 | 单独比较移除偏置的影响 |

完整 Llama 式组合开启 RoPE、SwiGLU、RMSNorm，并关闭 bias。项目保持同一个 `GPT` 类和生成接口，具体结构随 checkpoint 中的配置恢复。它仍使用本项目的词表和训练流程。

## 源码入口

| 模块 | 读代码时先找 |
| --- | --- |
| 数据 | `prepare.py` 的预处理入口、`tokenizer.py` 的加载接口、`utils.py` 的 `get_batch` |
| 模型 | `model.py` 的 `GPTConfig`、`Block`、`GPT.forward`、`GPT.forward_cached` |
| 训练 | `train.py` 的 `train`、`estimate_loss`、`save_checkpoint` |
| 生成与界面 | `sample.py` 的 `sample_next`、`generate_stream`，以及 `app/server.py` |
| 评估与导出 | `evaluate.py`、`eval_prompts.py`、`plot_compare.py`、`plot_ablation.py`、`score_blind.py`、`export.py` |

[Python 源码](https://github.com/CSIntro04/tiny-llm/tree/main/src) · [交互界面源码](https://github.com/CSIntro04/tiny-llm/tree/main/app) · [开发指南](../DEVELOPING.md)
