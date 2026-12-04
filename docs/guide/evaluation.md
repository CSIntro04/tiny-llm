# 评测口径与结论

训练日志、离线复评、续写样例、人工盲评和测速分别回答不同的问题。对照时记录 checkpoint、数据窗口、token 预算、采样参数和运行设备。

## 读懂指标

| 指标 | 计算口径 | 适用场景 |
| --- | --- | --- |
| 验证 loss | 文档语料的下一个 token 交叉熵。各来源单独统计，并按数据混合权重汇总 | 同数据、同分词器的模型比较 |
| 困惑度 | `exp(loss)` | 直观解释同词表下模型对下一个 token 的不确定性 |
| BPB | 将同一段原文的负对数似然换算为每字节的 bit 数 | 字符级和 BPE 的序列长度不同时做跨分词器对照 |
| distinct-2 | 不同二元组数量除以二元组总数 | 描述续写重复程度，配合样例和盲评解读 |
| tok/s | 生成的 token 数除以计时秒数 | 同设备、精度、batch、prompt 长度和生成长度下比较吞吐 |

训练日志的定期评估与 `evaluate.py loss` 固定窗口的复评使用不同取样流程。比较模型时先选定一个口径，再对照按来源和加权结果。比较不同架构时应使用同一批验证窗口，并尽量按 seed 成对计算差值。

## 实验 A–G

| 实验 | 比较内容 | 阅读入口 |
| --- | --- | --- |
| A | s10m、s50m、s100m 的最终指标、相同已训练 token 下的复评、训练进展与盲评 | [模型规模](../report/experiments.md#实验-a模型规模) |
| B | 同一模型改变采样温度和候选范围 | [采样参数](../report/experiments.md#实验-b采样参数) |
| C | 字符级与 BPE，使用 BPB 对齐原文长度 | [分词对照](../report/experiments.md#实验-c字符级-vs-bpe) |
| D | 同一 checkpoint 开关缓存，比较速度与输出 | [KV Cache](../report/experiments.md#实验-dkv-cache-生成加速) |
| E | s10m 的学习率和数据配比对照 | [训练设置](../report/experiments.md#实验-e训练设置对比学习率--数据配比) |
| F | s10m 单项架构改动及完整 Llama 式，三个 seed 配对复评 | [s10m 架构消融](../report/experiments.md#实验-fs10m-架构消融) |
| G | s100m 四组架构，seed 1337 的统一复评 | [s100m 架构消融](../report/experiments.md#实验-gs100m-架构消融) |

## 三条主线

- **模型规模。** 三档模型的训练结束加权 loss 为 3.098、2.543、2.409，训练预算分别为 0.30B、1.00B、1.50B token。规模和预算一起变化。对照固定在 3 亿已训练 token 时，复评为 3.082、2.843、2.810。后两者仍处在各自学习率调度的训练中段。
- **架构消融。** s10m 完整 Llama 式相对同 seed GPT 的加权验证 loss 平均下降约 3.9%，RoPE 是四个单项中改善最大的。s100m 完整组比 GPT 低 1.46%，该批次只有 seed 1337，尚缺跨 seed 的验证。
- **缓存。** RTX 5060 Laptop、batch 1、BF16、233-token prompt、固定生成 200 token 时，s100m 吞吐从 171 增至 286 tok/s（1.67 倍），s10m 从 704 到 688 tok/s。较短 prompt 的 s100m 对照出现了 BF16 数值分叉，测速结论取决于具体计算条件。

![三档模型的加权验证 loss 随已训练 token 数变化](../figures/val_overlay_tokens.png)

## 重跑评估

通过 [实验报告的复现命令](../report/experiments.md#复现命令) 获取固定提示词、采样网格和评估命令。`src/evaluate.py loss` 复算验证 loss，`bpb` 对齐原文字节口径，`src/eval_prompts.py` 输出续写样例，`src/score_blind.py` 汇总人工评价，`src/plot_compare.py` 从运行日志重建曲线。复算时先用独立输出路径，以便和已有档案逐项核对。
