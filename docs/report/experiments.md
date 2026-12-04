# 对比实验结果

实验计划见 [06-experiments.md](../design/06-experiments.md)。不同设备上的测速会受硬件、精度和运行条件影响。

| 主线 | 观察到的结果 |
|---|---|
| [模型规模](#实验-a模型规模) | 三次正式训练的最终加权验证 loss 为 3.098 → 2.543 → 2.409。 |
| [架构消融](#架构消融对照) | 固定窗口复评中，完整 Llama 式相对同档 GPT 在 s10m 三 seed 平均降低约 3.9%，在 s100m 的 seed `1337` 降低 1.46%。 |
| [KV Cache](#实验-dkv-cache-生成加速) | RTX 5060 Laptop GPU 上，233-token prompt 下 s100m 为 1.67×，s10m 为 0.98×。 |

| 实验 | 变量 | 状态 |
|---|---|---|
| A | 模型规模 0.01B / 0.05B / 0.1B | ✅（含五人盲评） |
| B | 采样参数（temperature × top-k，greedy，top-p） | ✅ |
| C | 分词方式（字符级 vs BPE） | ✅ |
| D | KV Cache 生成加速 | ✅ |
| E | 训练设置（lr ×0.5 / ×2、只用 TinyStories） | ✅ |
| F | s10m 架构消融 | ✅（六组，三 seed） |
| G | s100m 架构消融 | ✅（四组，seed `1337`） |

**其他对照结果**

- **采样**：greedy / 低温度会整句复读，T=1.5 会编出不存在的词；top-k=50 能在高温下兜底。推荐 T=0.7–0.8 + top-k=50。
- **分词**：用 bits-per-byte 衡量时，相同 token 预算下 BPE 在 SmolLM 上为 1.367，字符级为 1.602。
- **训练设置**：s10m 上 lr 2e-3 的加权验证 loss 为 2.975，原学习率为 3.094，5e-4 为 3.256。只用 TinyStories 时，TinyStories 验证 loss 从 1.849 降到 1.559，SmolLM 验证 loss 上升。

---

## 实验 A：模型规模

### 设置

| 固定 | 值 |
|---|---|
| 数据 | SmolLM 1B 子集 + TinyStories，同一组 bin，自然比例混合（70.3% : 29.7%） |
| 分词器 | 同一个 BPE-8192 |
| 有效 batch | 256 × 512 = 131072 token/步 |
| 调度 | warmup 200 步 + cosine 衰减到 lr/10 |
| 其余 | AdamW β=(0.9, 0.95)，weight decay 0.1，grad clip 1.0，seed 1337，bf16 |

| 变化 | s10m | s50m | s100m |
|---|---|---|---|
| 层 / 维 / 头 | 6 / 384 / 6 | 10 / 640 / 10 | 14 / 768 / 12 |
| 峰值 lr | 1e-3 | 6e-4 | 4e-4 |
| 训练 token | 3 亿 | 10 亿 | 15 亿 |
| 配置 | `configs/s10m.yaml` | `configs/s50m.yaml` | `configs/s100m.yaml` |

三个模型都在云端 RTX 5090 上一次训练完成（2026-11-15），中间没有续训。

### 最终结果

| 模型 | 总参数 | 非 emb 参数 | 训练 token | val（加权） | val SmolLM | val TinyStories | 困惑度 | 训练时长 | 平均 tok/s | 显存峰值 | ckpt 文件 / 仅权重 | 生成速度* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s10m | 13.99M | 10.65M | 0.30B | 3.098 | 3.629 | 1.845 | 22.2 | 4.6 min | 1117k | 9.2 GB | 168 / 56 MB | ~360 tok/s |
| s50m | 54.81M | 49.24M | 1.00B | 2.543 | 3.016 | 1.426 | 12.7 | 45.2 min | 370k | 10.4 GB | 658 / 219 MB | ~290 tok/s |
| s100m | 105.92M | 99.23M | 1.50B | 2.409 | 2.865 | 1.330 | 11.1 | 115.9 min | 216k | 16.5 GB | 1271 / 424 MB | ~200 tok/s |

- val 取训练结束时最后一次评估（与 `ckpt_best.pt` 相同，三个模型的 val loss 都是一路下降，最好的就是最后的）。表由 `src/plot_compare.py` 生成，原表在 `figures/results.md`。
- \* 生成速度：本地 RTX 5060 Ti，batch=1，200 个新 token，没有 KV cache（见 `samples_A.md`）。小模型生成也只快不到 2 倍：每一步都要从 Python 发起一次完整前向，batch=1 时 GPU 大部分时间在等，速度主要受每步固定开销限制，而不是计算量。加 KV cache 后的对比见实验 D（测试机器是 RTX 5060 Laptop，绝对值和本表不可直接比）。

### 相同已训练 token 数下的比较

训练时每 200 步才评估一次，3 亿 token 处最近的一次评估在 2.88 亿。所以这里用 `src/evaluate.py` 对训练中途保存的 `ckpt_tok*.pt` 重新评估：每个 checkpoint 都在**同一批** 0.82M 个验证 token 上计算 loss。

| 已训练 token | s10m | s50m | s100m |
|---|---|---|---|
| 1 亿 | 3.592 | 3.357 | 3.357 |
| 3 亿 | **3.082**（训练结束） | 2.843 | 2.810 |
| 10 亿 | — | **2.529**（训练结束） | 2.467 |
| 15 亿 | — | — | **2.394**（训练结束） |

加粗的是各模型训练结束时的值（学习率已经衰减到最低）。其他格子是训练中途的值，那时学习率还很高，**loss 比"专门只训练到这么多 token"偏高**。也就是说，这张表的比较对大模型是不利的。分来源的数字见 `figures/ckpt_eval.md`。

### 图

| 加权 val loss（横轴 token，对数） | 训练时间 |
|---|---|
| ![](../figures/val_overlay_tokens.png) | ![](../figures/val_overlay_time.png) |
| **SmolLM** val loss | **TinyStories** val loss |
| ![](../figures/val_smollm_overlay.png) | ![](../figures/val_tinystories_overlay.png) |
| **Scaling**：参数量 vs 最终 val loss | **train − val**（看过拟合） |
| ![](../figures/scaling.png) | ![](../figures/train_val_gap.png) |

### 生成样例

固定 10 个 prompt（故事、说明文各 5 个），每个模型 `temperature=0.8, top_k=50, seed=42`，最多 200 个新 token。全部样例见 [samples_A.md](../results/samples_A.md)。

| prompt | s10m | s50m | s100m |
|---|---|---|---|
| Lily wanted to | play with her friends, but they had to be careful and not go near the pond. "Go away, hay!" it said. Lily was sad and said, "You are not careful, hay. Go away!" But she was too lazy to leave the pond… | play with the hoop too, but she couldn't find one. She asked her mom if they could make a swing hoop for her. Her mom said yes and they went to the store to make the hoop… | play with the ball, but Lily said, "No, it's mine. You have your own toys." Lily felt sad and went to sit on a bench. She saw Tim and wanted to play with him… |
| The French Revolution began | in the aftermath of the Revolution, and the Roman Empire was the first settlement of the Roman Empire. In the 17th Century, the French Revolution brought new powers to the Roman Republic… | in the afternoon of 1864, and the French Revolution resulted in the establishment of its own government. Under Louis XIV's rule, France and Spain had to separate from the Catholic world… | in the aftermath of the Revolutionary War, and on 17 September 1789, the French Revolution was declared an international war of war… |

自动指标（distinct-2 = 不同 bigram 数 / bigram 总数，越高越不重复）：

| 模型 | 故事 distinct-2 | 说明文 distinct-2 |
|---|---|---|
| s10m | 0.890 | 0.642 |
| s50m | 0.908 | 0.728 |
| s100m | 0.900 | 0.783 |

### 学习过程：s100m 的四个 checkpoint

同一个 prompt、同一个 seed，全部样例见 [samples_progress.md](../results/samples_progress.md)。

| checkpoint | Once upon a time | Photosynthesis is the process |
|---|---|---|
| 1 亿 token | , there was a little boy named Timmy. Timmy loved to play with his toy car. He would drive the car around the park where it went… | of the process of the human brain, which we will be on a better equation for the development of the human brain… |
| 3 亿 token | , there was a little boy named Timmy. Timmy loved to play with his toy cars and trucks. One day, Timmy's mommy gave him a new toy truck. The new one was red and shiny… | of the process of the biological process that is used in the human body. It is one of the main processes of physical body… |
| 10 亿 token | …Timmy's mommy told him a new toy for his birthday. It was a big, red truck that could make sounds and move by itself… | of the process of photosynthesis, and the chemical reaction takes place in the food chain… plants convert carbon dioxide to oxygen… |
| 15 亿（最终） | …One day, Timmy's mom told him it was time to take a bath. Timmy didn't want to stop playing, but he knew he had to listen to his mom… | of the photosynthesis that converts light energy (solar) into chemical energy (solar or solar), where it forms chemical bonds with carbon dioxide (CO2) and water vapor… |

最早保存的 checkpoint 是 1 亿 token，那时故事已经通顺，看不到"乱码"阶段（"乱码 → 有词"发生在前几百步，val loss 从 9.2 降到 5 左右的时候）。说明文则是从"语法对但内容空洞、跑题"逐渐变成"开始提到光能、CO2 等相关概念"。

### 人工盲评

- 打分表：[blind_eval/sheet.md](../results/blind_eval/sheet.md)。30 条样本打乱顺序，看不到模型名，只有编号 S01–S30；答案在 [blind_eval/key.json](https://github.com/CSIntro04/tiny-llm/blob/main/docs/results/blind_eval/key.json)。
- 五位打分人各自独立打分，填好的表在 `docs/results/blind_eval/R1.md`–`R5.md`（匿名编号；R4、R5 是后来补充的两份）。每条 4 项，每项 1–5 分：语法、连贯、事实（只评说明文）、重复（越少分越高）。
- 汇总：`python src/score_blind.py --sheets docs/results/blind_eval/R*.md --flip_repeat R3`，完整结果在 [blind_eval/summary.md](../results/blind_eval/summary.md)。

**数据处理（如实记录）**：
- R3 的"重复"一项明显是反着打的：这一项和 distinct-2 的相关系数是 −0.75，R1、R2 分别是 +0.58、+0.73。例如 S21 是 s50m 整段复读，R1、R2 给 1 分和 2 分，R3 给 5 分。判断为把规则理解成了"重复越多分越高"，因此这一项按 6−x 换算。换算后，R3 与另外两人在这一项上的相关系数为 +0.72 和 +0.59，和其他项的一致程度相当，说明这样换算是合理的。
- R3 在 S01 的"重复"填了 0，超出 1–5 范围，记为缺失。
- R3、R5 给故事类也打了"事实"分，按规则不计入。
- R4 整体打分偏松：四项均分为 4.60 / 3.33 / 3.20 / 3.87，比其他四人高约 1 分（R1、R2、R3、R5 的语法均分在 2.83–3.43）；和其他人的两两相关系数也偏低（多在 +0.22 到 +0.51）。"重复"一项和 distinct-2 的相关系数是 +0.41，方向正常，所以没有剔除或换算。打分偏松只会整体抬高绝对分数，不影响模型之间的排序：去掉 R4 重新汇总，三个模型在各项上的高低关系不变。

| 模型 | 故事：语法 | 故事：连贯 | 故事：重复 | 说明文：语法 | 说明文：连贯 | 说明文：事实 | 说明文：重复 |
|---|---|---|---|---|---|---|---|
| s10m | 3.36 | 2.20 | 2.76 | 2.24 | 1.40 | 1.44 | 1.60 |
| s50m | 4.28 | 3.32 | 3.57 | 3.04 | 2.04 | 1.84 | 2.40 |
| s100m | 4.32 | 3.04 | 3.92 | 3.56 | 2.28 | 2.80 | 2.68 |

每条样本先对五人取平均，再对同一模型、同一类别的 5 个 prompt 平均。每格只有 5 条样本，相差 0.2 以内基本可以看作持平。打分人之间的一致性（两两相关系数，共 10 对）：不含 R4 的 6 对多数在 +0.45 到 +0.93 之间；含 R4 的 4 对偏低，多在 +0.22 到 +0.51。"事实"一项 R1–R3 只有 +0.10、R1–R4 是 −0.08：说明文样本大多事实错误，大家都打在 1–2 分（R4 偏 3 分），分数挤在一起，相关系数就不稳定。

（只有 R1–R3 三人时的结果：s10m / s50m / s100m 故事语法 3.00 / 4.07 / 4.07，说明文事实 1.47 / 1.47 / 2.67。加入 R4、R5 后绝对分数整体略升，结论不变。）

### 结论

1. **参数越多 val loss 越低，但收益递减。** 加权 val loss 从 s10m 到 s50m 下降 0.555（3.098 → 2.543），从 s50m 到 s100m 只下降 0.134（→ 2.409）。按训练计算量 C ≈ 6·N·D 算，三个模型分别约 2.5e16、3.3e17、9.5e17 FLOPs。每增加 10 倍计算量，loss 前一段下降约 0.50，后一段只下降约 0.29。三个点不在同一条直线上，往右越来越平，这和 scaling law 的幂律形状一致：loss 越接近数据本身的熵，就越难再往下降。
2. **规模收益在难、易两个语料上不一样。** 从 s10m 到 s100m，SmolLM 的 loss 下降 0.76（3.63 → 2.87），TinyStories 下降 0.52（1.85 → 1.33）。绝对值上，规模对难的 SmolLM 帮助更大。TinyStories 的 loss 本来就低（词汇少、句式固定），s10m 已经能写出通顺的故事，样例里看不出三个模型的明显差别，故事的 distinct-2 也都在 0.89–0.91。说明文的差别更明显：distinct-2 从 0.64 升到 0.78，s10m 会反复说同样的词组（"Roman Empire … Roman Empire"）。
3. **相同 token 数下，大模型学得更快。** 已训练 3 亿 token 时，s10m 的学习率已经衰减完，状态最有利，loss 是 3.082；而 s50m（2.843）和 s100m（2.810）的学习率还很高，loss 仍然低 0.24–0.27。这说明大模型每个 token 学到的更多，并不只是因为"看的数据多"。不过在 1 亿 token 时，s50m 和 s100m 完全一样（都是 3.357）：训练早期瓶颈在数据，规模的优势还没体现出来。
4. **三个模型都没有过拟合。** train − val 的差值一直在 ±0.08 内波动（见 gap 图）。s100m 训练了 15 亿 token，相当于 0.92 轮，大部分数据只看过一次，所以 train loss 本身就近似于在没见过的数据上测出来的 loss。三条曲线的起伏几乎同步，因为三个模型用同一个随机种子，读到的 batch 顺序相同，某些 batch 恰好比较难。
5. **人能感知到规模带来的差距，但故事和说明文不一样。** 盲评（五人）中，故事类从 s10m 到 s50m 提升很明显：语法从 3.36 到 4.28，连贯从 2.20 到 3.32。但 s50m 和 s100m 的故事分几乎一样（4.28 / 3.32 vs 4.32 / 3.04），这和 TinyStories 上 val loss 只差 0.10 一致：写简单故事，0.05B 已经接近这个任务的上限。说明文则一直到 s100m 都在进步：语法 2.24 → 3.04 → 3.56；事实性 1.44 → 1.84 → 2.80，s50m → s100m 这一步提升最大。不过三个模型的说明文连贯分都不超过 2.3，**0.01B 能写故事、写不了说明文；0.1B 的说明文也只是"像样"，还谈不上可靠**。人工打的"重复"分和自动指标 distinct-2 的走向一致（说明文 1.60 → 2.40 → 2.68，distinct-2 为 0.64 → 0.73 → 0.78）。
6. **成本。** s100m 的训练时间是 s10m 的 25 倍（115.9 vs 4.6 分钟），换来 val loss 下降 0.69、困惑度从 22.2 降到 11.1。s50m → s100m 多花 2.6 倍时间，只换来 0.13 的 loss 下降。如果只看 TinyStories 风格的故事，s10m 已经够用；要写说明文，还是大模型更好，但即使是 0.1B 也经常编造事实（例如"French Revolution … 1864"、"Louis XIV"）。

---

## 实验 B：采样参数

### 设置

- 模型：s100m（`ckpt_best.pt`）。
- 设置：temperature ∈ {0.3, 0.7, 1.0, 1.5} × top-k ∈ {不限, 50}，外加 greedy（T=0）和 T=1.0 + top-p=0.9，共 10 组。
- prompt：故事 2 个（Once upon a time / Lily wanted to），说明文 2 个（Photosynthesis is the process / The water cycle describes）。
- seed 1、2、3，每条最多 200 个新 token。全部 120 条样例见 [samples_B.md](../results/samples_B.md)。

### 自动指标

| 设置 | 平均 distinct-2 | 平均长度（token） |
|---|---|---|
| greedy | 0.529 | 162 |
| T=0.3 | 0.510 | 180 |
| T=0.3, k=50 | 0.510 | 180 |
| T=0.7 | 0.757 | 174 |
| T=0.7, k=50 | 0.705 | 177 |
| T=1.0 | 0.961 | 174 |
| T=1.0, k=50 | 0.940 | 183 |
| T=1.0, p=0.9 | 0.944 | 173 |
| T=1.5 | 1.000 | 201 |
| T=1.5, k=50 | 0.984 | 179 |

### 样例（Photosynthesis is the process，seed 1）

| 设置 | 续写 |
|---|---|
| greedy | of converting organic matter into chemical energy. What is the difference between photosynthesis and photosynthesis? Photosynthesis is the process of converting organic matter into chemical energy. What is the difference between photosynthesis and photosynthesis? … |
| T=0.3 | of converting organic compounds into chemical energy. - The process of photosynthesis involves the conversion of organic compounds into chemical energy. - The process of photosynthesis involves the conversion of organic compounds into chemical energy. … |
| T=0.7 | of converting sunlight into energy using photosynthesis. The photosynthesis process is the process by which plants and animals convert sunlight into electricity. In this process, plants are converted by photosynthesis to produce energy. … |
| T=1.0, k=50 | of converting sunlight into energy using photosynthesis. The photosynthesis process involves several stages that form the base of photosynthesis. Each stage involves different types of photosynthesis, such as: … |
| T=1.5 | of making clean alpha sprints from the Cariboo chrysog stored on the crop drain flats. A producer literature highlight: all robust carbay citropmic maps and other bystanders have considerable sexual qualities … |
| T=1.5, k=50 | of making living beings with enough living elements from the air that helps protect the plants and animals on the planet at that level. Aerobic Phase Air is a combination for stabilizing and cooling … |

### 结论

1. **低温度会重复，而且保守。** greedy 和 T=0.3 的 distinct-2 只有约 0.51–0.53，说明文里整句循环（"What is the difference between photosynthesis and photosynthesis?" 一遍遍出现）。原因是每一步都选概率最高的词，一旦生成了一个循环，循环里的每一步本身都是"最可能"的，模型就跳不出来。故事类在 greedy 下反而很通顺，因为 TinyStories 的句式本来就高度固定。
2. **高温度会乱。** T=1.5 的 distinct-2 达到 1.000，完全没有重复，但文本已经是乱码，出现了"Cariboo chrysog""citropmic"这类不存在的词。除以 T>1 会把分布拉平，词表尾部大量本来几乎不可能的 token 一起分到了可观的概率。所以 **distinct-2 高不代表质量好**，只能和人工阅读结合起来看。
3. **top-k 在高温度下能兜底。** 同样是 T=1.5，加上 top-k=50 后，只从概率最高的 50 个词里抽，拼写基本正常，句子大体合语法（虽然内容荒诞）。在 T=0.3 时，top-k 完全不起作用（两组输出逐字相同）：低温下前 50 名以外的词概率本来就接近 0。top-p=0.9 和 top-k=50 在 T=1.0 下效果接近。
4. **推荐设置**：T=0.7–0.8 + top-k=50。这组既不容易陷入循环，也很少出现拼写错误，所以界面默认值用 T=0.8、top-k=50。

---

## 实验 C：字符级 vs BPE

### 设置

| | s10m（BPE） | s10m_char（字符级） |
|---|---|---|
| 词表 | 8192（BPE） | 336（出现 ≥100 次的字符 + `<|endoftext|>` + `<unk>`） |
| 结构 | 6 / 384 / 6 | 相同 |
| 参数（非 emb / 总） | 10.65M / 13.99M | 10.65M / 10.97M |
| 数据 | 全部分片，70:30 | 每个来源 1 个分片（3 亿 token 已足够），显式指定 70:30 |
| 训练 token | 3 亿 | 3 亿（≈ 3 亿字符，约为 BPE 版文本量的 1/4） |
| 上下文 512 | ≈ 2000 个字符 | 512 个字符 |
| 其余 | 相同（lr 1e-3、2290 步、有效 batch 131072、seed 1337） | 相同 |
| 训练环境 | 云端 RTX 5090 | 本地 RTX 5060 Ti（64 × 4） |

数据：`python src/prepare.py --tokenizer char --shards 1 --out_dir data/processed_char`。配置：`configs/s10m_char.yaml`。2026-11-15 在本地 RTX 5060 Ti 上训练：初始 loss 5.81 ≈ ln(336)，最终字符级 val loss 0.967（SmolLM 1.104 / TinyStories 0.643），训练用时 16.0 分钟，平均 311k tok/s，显存峰值 3.1GB。曲线见 `runs/s10m_char/loss_curve.png`。

**为什么不能直接比 loss**：字符级每个 token 是 1 个字符，BPE 每个 token 平均约 3.9 个字符，"每个 token 的 loss"衡量的东西不一样。所以换算成 **bits-per-byte**：`bpb = 总 NLL / ln2 / UTF-8 字节数`。`src/evaluate.py bpb` 把同一段验证原文（从 BPE 的 val.bin 解码回文本）分别用两种分词器编码后计算，两个模型评估的是完全相同的文本。

### 结果

验证原文：每个来源取 BPE val.bin 的前 30 万个 token，解码回原文（SmolLM 约 116 万字节，TinyStories 约 120 万字节）。原表在 `figures/bpb.md`。

| run | 分词器（词表） | SmolLM loss | SmolLM 字节/token | **SmolLM bpb** | TinyStories loss | TinyStories 字节/token | **TinyStories bpb** |
|---|---|---|---|---|---|---|---|
| s10m | BPE（8192） | 3.665 | 3.87 | **1.367** | 1.897 | 4.01 | **0.683** |
| s10m_char | 字符级（336） | 1.114 | 1.00 | **1.602** | 0.643 | 1.00 | **0.929** |
| s50m | BPE（8192） | 3.054 | 3.87 | **1.139** | 1.486 | 4.01 | **0.535** |
| s100m | BPE（8192） | 2.903 | 3.87 | **1.082** | 1.396 | 4.01 | **0.502** |
| s10m `ckpt_tok100M`（参考） | BPE（8192） | — | 3.87 | **1.579** | — | 4.01 | **0.830** |

最后一行是参考对照：BPE 版 s10m 训练到 1 亿 token 时的中途 checkpoint，看过约 3.9 亿字节文本；字符级版训练结束时看过约 3 亿字节。两者看过的文本量接近，但 BPE 这个 checkpoint 的学习率还没衰减完，对它不利。

生成样例：同样 10 个 prompt，T=0.8、top-k=50、seed=42。字符级最多生成 800 个字符，约等于 BPE 的 200 个 token。全部样例见 [samples_C.md](../results/samples_C.md)。

| prompt | s10m_char（字符级） | s10m（BPE） |
|---|---|---|
| Once upon a time | , she saw a big cat in a big car. It was shiny. The cat looked scary! The cat went outside and wanted to play. The cat was so pretty! The cat said to the cat, "No, Tom, it's time to play!" … Tom thought for a moment. He told Tom to kiss his mom… | , there was a little boy named Timmy. Timmy loved to play with his toy car all day long. One day, Timmy's mommy gave him a big package of a new toy car. Timmy was so happy to show his mommy and daddy… |
| The French Revolution began | portraying on an Athena Moon Castle and Matters. They were also begun to confer for many of these women on their own. Compared with praying things and mathematics… | in the aftermath of the Revolution, and the Roman Empire was the first settlement of the Roman Empire. In the 17th Century, the French Revolution brought new powers… |

### 结论

1. **相同 token 预算下，BPE 明显更好。** 换算成 bpb 后，字符级在 SmolLM 上是 1.602，BPE 是 1.367，高 17%；在 TinyStories 上是 0.929 和 0.683，高 36%。字符级的 loss（1.11）看起来远低于 BPE（3.67），但这只是因为每个 token 只要猜一个字符，要预测的内容少得多。**不同分词器之间直接比 loss 会得出完全错误的结论**，必须换算到 bpb。
2. **差距主要来自"看过的文本量"和"上下文能覆盖多少原文"。** 训练 3 亿 token，字符级只看了约 3 亿字节文本，BPE 看了约 11.6 亿字节；上下文 512 个 token，字符级只覆盖约 100 个英文单词，BPE 覆盖约 400 个。拿看过文本量接近的 BPE 中途 checkpoint 对照（最后一行），SmolLM 上两者几乎一样（1.579 vs 1.602），TinyStories 上 BPE 仍然好一些（0.830 vs 0.929）。另外，同样一段文本，字符级要做大约 4 倍的前向计算。
3. **字符级的长处是不会拼出不存在的词，但内容连贯性差。** 生成样例里，字符级模型拼写基本正确，语法也大体通顺，但很快会丢掉前文的主题（"The cat said to the cat""He told Tom to kiss his mom"）；说明文完全跑题，从"French Revolution"写到"Athena Moon Castle"。原因是它的上下文只有约 100 个词，还要先把很多容量花在"怎么拼单词"上。BPE 把常见单词和词根直接做成 token，模型可以把容量用在语义上。
4. **字符级的好处是词表小。** embedding 只有 336 × 384 ≈ 0.13M 参数，BPE 是 3.15M。总参数少了 3M，但非 embedding 部分完全相同，所以模型的"计算能力"没有变化。词表很小，几乎不会遇到没见过的词：字符级只有极少数低频字符会变成 `<unk>`，这在评估中让字符级略占便宜，但影响很小。

---

## 实验 D：KV Cache 生成加速

### 生成流程

开启缓存后，模型保留每层历史 token 的键（K）和值（V）。当前 token 的查询（Q）仍与窗口内全部 K/V 做注意力，这样可省掉每一步对历史 token 的重复前向。

~~~mermaid
flowchart LR
    A["Prefill：处理当前 prompt 窗口，保存各层 K/V"] --> B["采样得到新 token"]
    B --> C{"缓存已达 512 token？"}
    C -- 否 --> D["Decode：只前向新 token，追加各层 K/V"]
    C -- 是 --> E["重建：用最后 512 token 重新 prefill"]
    D --> B
    E --> B
~~~

`src/sample.py` 的 `_cached_logits` 决定何时重建；`src/model.py` 的 `forward_cached` 保存各层 K/V。单层每个 K 或 V 张量的形状为 `(B, n_head, T, head_size)`。缓存张量本身约占 `2 × 层数 × B × T × 隐藏维度 × 每元素字节数`，BF16 每元素 2 字节。当前实现通过 `torch.cat` 追加，也会产生拷贝和临时分配。

窗口滑动时，绝对位置编码需要从新窗口起点重新编号。当前实现对绝对位置编码和 RoPE 变体都走重建分支，因此三个未触窗的测速用例无法量化重建后的吞吐。

### 设置

| 固定项 | 值 |
|---|---|
| 机器 | 本地 RTX 5060 Laptop（和实验 A 的 RTX 5060 Ti 数字不可直接比绝对值） |
| 精度 | bf16，`torch.autocast` |
| batch | 1 |
| 采样 | greedy（`temperature=0`），`stop_at_eot=False`，固定生成 200 token |
| prompt | 用固定句子拼成约 250 token；BPE 边界导致实际为 233 token，表中写实际值 |
| 计时 | 两种模式各预热一次，重复 2 次取最快一次，前后 `torch.cuda.synchronize()` |
| 脚本 | `src/bench_kv_cache.py` |

### 结果

| 模型 | prompt token | 新 token | no-cache | cache | 加速比 | 两种模式 token 一致 |
|---|---|---|---|---|---|---|
| s10m | 233 | 200 | 704 tok/s | 688 tok/s | 0.98x | 是 |
| s100m | 4 | 200 | 256 tok/s | 292 tok/s | 1.14x | 否（bf16 数值分叉） |
| s100m | 233 | 200 | 171 tok/s | 286 tok/s | 1.67x | 是 |

### 结论

1. **同一 s100m checkpoint 的收益随实测 prompt 改变。** 4 token 时为 1.14×，233 token 时为 1.67×。
2. **s10m 在实测条件下基本持平。** batch=1 时，Python 调度、内核启动和拼接缓存的开销可能抵消小模型省下的计算。
3. **两条计算路径复用同一组权重。** CPU FP32 的测试覆盖逐 token 一致性。GPU BF16 下，计算顺序不同可能改变非常接近的 logits 的排序，表中的短 prompt 因此出现 greedy 续写分叉。历史样例的复现比较使用无缓存路径。

从项目根目录运行[实验 D 的三条测速命令](#复现命令)。脚本输出实际编码后的 prompt 长度、开关缓存各自的吞吐和加速比。目标 250 token 的 prompt 在原实测中编码为 233 token。
## 实验 E：训练设置对比（学习率 / 数据配比）

### 设置

固定：s10m（6 层 / 384 维 / 6 头，13.99M 参数），BPE-8192，上下文 512，有效 batch
64 × 4 × 512 = 131072 token/步，2290 步 = 3 亿 token，warmup 200 + cosine，
AdamW β=(0.9, 0.95)、weight decay 0.1、grad clip 1.0、seed 1337、bf16。
硬件是本地 RTX 5060 Laptop 8GB；`s10m_ctl` 用来隔离本机与云端 5090 的差异。

| run | 变化 | lr | 数据 |
|---|---|---|---|
| `s10m_ctl` | 本机对照 | 1e-3 | SmolLM + TinyStories（70.3 : 29.7） |
| `s10m_lr5e-4` | 学习率 ×0.5 | 5e-4 | 同上 |
| `s10m_lr2e-3` | 学习率 ×2 | 2e-3 | 同上 |
| `s10m_tts` | 只用 TinyStories | 1e-3 | TinyStories |

### 结果

| run | val（加权） | SmolLM | TinyStories | 困惑度 | 有效训练 | 最大 grad norm | 显存 |
|---|---|---|---|---|---|---|---|
| `s10m_ctl` | **3.094** | 3.621 | 1.849 | 22.1 | 33.6 min | 1.69 | 4.74 GB |
| `s10m_lr5e-4` | 3.256 | 3.795 | 1.982 | 25.9 | 35.4 min | 2.24 | 4.74 GB |
| `s10m_lr2e-3` | **2.975** | 3.490 | 1.758 | 19.6 | 35.6 min | 1.57 | 4.74 GB |
| `s10m_tts` | 1.559* | — | **1.559** | 4.8 | 33.0 min | 2.46 | 4.74 GB |

\* `s10m_tts` 的加权 val 只有 TinyStories 一个来源，不能和混合数据的 3.094 直接比较；
跨数据配比应看 `val_tinystories`。

| ![](../figures/ablation_val.png) | ![](../figures/ablation_tinystories.png) |
|---|---|
| 混合数据的加权 val（只画 3 组，避免误比） | TinyStories val（四组都在） |

本机对照和云端 `s10m`：**3.0944 vs 3.0983**，差 0.004（约 0.13%），说明同有效 batch、
同 seed 下硬件差异可以忽略。

### 结论

1. **lr ×2 在固定 300M token 预算下最好。** 2.975，比 1e-3 对照低 0.119（−3.85%）；
   到 100M token 时已经领先（3.390 vs 3.578）。没有发散，最大 grad norm 1.57，
   比对照的 1.69 还低。
2. **lr ×0.5 明显欠拟合。** 3.256，比对照差 0.161（+5.2%）；同样 2290 步内学习率太小，
   loss 一直没追上。最大 grad norm 2.24，但不代表更稳，只是更新步子小、方向更一致。
3. **只用 TinyStories 能在 TinyStories 上明显更好，但代价是丢掉 SmolLM。**
   `val_tinystories` 从 1.849 降到 1.559（−0.290，−15.7%）；加权 val 1.559 不能和
   混合数据的 3.094 直接比。
4. **硬件不是问题。** 本机 5060 Laptop 的对照和云端 5090 的 `s10m` 几乎一样
   （3.0944 vs 3.0983），说明本地 8GB 显存跑正式配置得到的结论可以迁移。
5. **成本**：四组都在 4.74GB 显存、140–152k tok/s，单组有效训练 33–36 分钟。
   `s10m_tts` 的墙钟 329.5 分钟包含约 5 小时电脑休眠，不是训练变慢。
6. **局限**：每组只有一个 seed，lr ×2 的 0.119 优势还需要重复实验确认；
   结论只适用于 s10m、300M token、这套 warmup/cosine 设置，不能直接外推到 s50m/s100m。

## 架构消融对照

| 组别 | 相对 GPT 的架构改动 | s10m | s100m |
|---|---|---|---|
| GPT | 学习型绝对位置编码、GELU MLP、LayerNorm、保留偏置 | 3 seed | seed `1337` |
| 仅 RoPE | 对每个注意力头的 Q、K 做位置旋转，替代绝对位置向量 | 3 seed | seed `1337` |
| 仅 SwiGLU | 将 GELU MLP 换成带门控的前馈层 | 3 seed | seed `1337` |
| 仅 RMSNorm | 按均方根归一化，单项组保留原平移参数 | 3 seed | — |
| 仅去偏置 | 关闭线性层与归一化偏置 | 3 seed | — |
| 完整 Llama 式 | 同时启用 RoPE、SwiGLU、RMSNorm，关闭偏置 | 3 seed | seed `1337` |

每档内部以同 seed 的 GPT 为基准，差值为「变体加权验证 loss − GPT 加权验证 loss」。最终 checkpoint 复评在每种语料的相同 819,200 个验证 token 上完成，按训练数据混合比例计算加权 loss，负值表示改善。实验 A 的最终训练日志与 F/G 的固定窗口复评对应不同读数。s10m 约训练 3 亿 token，s100m 约训练 15 亿 token，且学习率调度不同，因此跨档差值同时包含这些训练条件的影响。复现配置与命令见两档手册。[s10m 训练与三 seed 复评](training_llama_ablation.md) · [s100m 训练与固定窗口复评](training_s100m_architecture.md)

## 实验 F：s10m 架构消融

每次训练 2,290 步、300,154,880 token。六种架构各跑 seed 1337、2027 和 2028，训练配方沿用 RTX 5090 的 batch、BF16、数据、分词器和学习率计划。四个单项组各自和同 seed 的 GPT 比较，完整 Llama 式组验证组合效果。参数表见[模型说明](model.md#s10m-架构变体)。

### 正式结果

服务器实验 `20261130_234100` 的六组均以 `128 × 2` 完成。下表取各组训练日志 step 2290 的验证 loss，差值为该组减去 GPT。性能指标和分语料结果见 [结果表](../results/architecture_20261130_234100/results.md) 。

![首批 s10m 架构实验的加权验证 loss 曲线](../results/architecture_20261130_234100/val_overlay_tokens.png)

| 组别 | 最终加权验证 loss | 相对 GPT |
|---|---:|---:|
| GPT | 3.0966 | — |
| RoPE | 2.9813 | −0.1153 |
| SwiGLU | 3.0204 | −0.0762 |
| RMSNorm | 3.0990 | +0.0024 |
| 去偏置 | 3.1121 | +0.0154 |
| 完整 Llama 式 | **2.9755** | **−0.1211** |

完整 Llama 式将加权 loss 降低约 3.9%，困惑度从 22.12 降至 19.60。在四个单项组中，RoPE 的降幅最大。完整组比 RoPE 单项再低约 0.0059，三 seed 复评见下文。完整组的训练吞吐约 118.0 万 token/s，GPT 约 118.9 万 token/s（−0.7%）。CUDA 峰值已分配显存从 9.10 GB 增至 9.96 GB（+0.85 GB）。这些数字来自同一训练预算和 seed 1337。

### 最终 checkpoint 复评

六组 `ckpt_last.pt` 在固定验证窗口上重新评估，每种语料各评估约 0.82M token。加权 loss 的六组排名与训练日志一致。完整 Llama 式在两种语料上都最低，加权 loss 比 GPT 低 0.122（约 4.0%），比 RoPE 低 0.006。全部六组见[复评表](../results/architecture_20261130_234100/ckpt_eval.md)。

| 组别 | 加权验证 loss | SmolLM | TinyStories |
|---|---:|---:|---:|
| GPT | 3.080 | 3.607 | 1.836 |
| RoPE | 2.964 | 3.475 | 1.754 |
| 完整 Llama 式 | **2.958** | **3.471** | **1.743** |

### 三个 seed 的统一复评

统一复评 18 个 `ckpt_last.pt`，每种语料各用约 0.82M 个固定验证 token。下表按同 seed 计算加权 loss 差值，负值表示该组更低，数值基于复评表显示的三位小数。[18 组复评原表](../results/architecture_3seeds_20261201_125540/ckpt_eval.md) · [复评包下载与复现步骤](training_llama_ablation.md#8-从网盘复评三个-seed)

| 组别 | 对照组 | seed 1337 | seed 2027 | seed 2028 | 平均差值 |
|---|---|---:|---:|---:|---:|
| 完整 Llama 式 | GPT | −0.122 | −0.120 | −0.120 | **−0.1207** |
| RoPE | GPT | −0.116 | −0.105 | −0.110 | −0.1103 |
| SwiGLU | GPT | −0.077 | −0.068 | −0.075 | −0.0733 |
| RMSNorm | GPT | +0.003 | +0.001 | −0.001 | +0.0010 |
| 去偏置 | GPT | +0.016 | +0.014 | −0.009 | +0.0070 |
| 完整 Llama 式 | RoPE | −0.006 | −0.015 | −0.010 | −0.0103 |

![各架构相对同 seed GPT 的加权验证 loss 差值](../results/architecture_3seeds_20261201_125540/paired_val_delta.png)

完整 Llama 式相对 GPT 的加权 loss 平均降低约 **3.9%**，相对仅 RoPE 平均降低约 **0.35%**。两种语料在三个 seed 上都支持这一排序。四个单项里，RoPE 改善最大，SwiGLU 也在三个 seed、两种语料上都有改善。RMSNorm 和去偏置的加权差值随 seed 改变方向。结论限于 s10m、约 300M token 和这套训练配方。

本地核对了 14 个 run 的配置和最终训练日志，均完成 step 2290、300,154,880 token。RoPE 和完整 Llama 式的 seed 2027、2028 来自服务器统一复评表及对应的两份原始复评输出。

### 生成样本

每组用相同的 5 个故事提示词和 5 个说明文提示词续写，共 60 条。完整 Llama 式的说明文平均 distinct-2（不同二元组的占比）为 0.774，GPT 和 RoPE 分别为 0.637 和 0.604。三组对 `Photosynthesis is the process` 的续写都有重复和主题偏移。故事组中，GPT 在 `Lily wanted to` 后转写 Timmy，完整 Llama 式保留了 Lily，但把对话角色从 Ben 换成了 Tom。这批样本只覆盖一个采样 seed，distinct-2 反映重复程度，生成质量仍需更大样本的人工评估。见[生成样本](../results/architecture_20261130_234100/samples.md)和[原始 JSONL](https://github.com/CSIntro04/tiny-llm/blob/main/docs/results/architecture_20261130_234100/samples.jsonl)。

### 开跑前

在 Linux 或 WSL2 的 Bash 中，从项目根目录运行。激活 `tiny-llm` 环境，运行 `python src/check_env.py`，确认四个 `data/processed/{smollm,tinystories}_{train,val}.bin` 和原版对应的 `meta.json`、`tokenizer.json` 都在。如果缺数据，优先从已有训练机复制同一份，或按 [README 的数据准备流程](https://github.com/CSIntro04/tiny-llm/blob/main/README.md#2-数据)恢复。

在同一个 Bash 会话里定义以下函数。5090 用 `128 × 2`，5060 Ti 8GB 先用 `64 × 4`。若任何一组显存不足，把该机器上所有正式组统一改成 `32 × 8`。若在原生 Windows 环境运行，六组统一加 `--compile false`。

```bash
gpu=(--batch_size 128 --grad_accum 2)       # RTX 5090
# gpu=(--batch_size 64 --grad_accum 4)      # RTX 5060 Ti 8GB
# gpu=(--batch_size 32 --grad_accum 8)      # 5060 Ti 显存不足时
groups=(gpt rope swiglu rmsnorm no_bias llama)

run_arch() {
    local variant="$1" name="$2"
    local -a arch=()
    shift 2
    case "$variant" in
        gpt) ;;
        rope|swiglu|rmsnorm) arch=("--$variant" true) ;;
        no_bias) arch=(--bias false) ;;
        llama) arch=(--rope true --swiglu true --rmsnorm true --bias false) ;;
        *) return 2 ;;
    esac
    python src/train.py --config configs/s10m_arch.yaml --name "$name" "${gpu[@]}" "${arch[@]}" "$@"
}
```

### 50 步冒烟

在 5060 Ti 上用完整组核验显存。在哪张卡上正式训练，就先在那张卡上测六组。用 `--stop_iter 50` 保留正式学习率计划，用最后三条训练日志的平均 tok/s 估时（每组训练秒数约为 300,154,880 除以该组 tok/s）。`time` 给出包含编译、评估和存档的 50 步墙钟时间，显存看日志的 `mem_gb`。项目规则要求预计超过 10 分钟的训练先确认。

以原版的历史吞吐粗估，5090 六组合计约 28 分钟有效训练，5060 Ti 约 1 小时 48 分钟。各架构的 CUDA 实测吞吐和墙钟时间以本轮冒烟为准。

```bash
# 5060 Ti 仅验证显存时
time run_arch llama "smoke_arch_5060ti_b${gpu[1]}_llama" --stop_iter 50 --eval_iters 2

# 在选定的正式训练机上逐组测量
for group in "${groups[@]}"; do
    time run_arch "$group" "smoke_arch_b${gpu[1]}_${group}" --stop_iter 50 --eval_iters 2 || break
done
```

### 正式训练与评测

每组写入独立的 `runs/s10m_arch_*` 目录。中断后如已有 `ckpt_last.pt`，用相同组名、硬件覆盖和架构参数，加 `--resume` 继续该组。重新训练或重复冒烟时换新组名。

```bash
for group in "${groups[@]}"; do
    time run_arch "$group" "s10m_arch_${group}" || break
done
```

确认六组都完成 step 2290 后，再生成对比结果。

```bash
runs=(runs/s10m_arch_{gpt,rope,swiglu,rmsnorm,no_bias,llama})
ckpts=()
for run in "${runs[@]}"; do ckpts+=("$run/ckpt_last.pt"); done
out=docs/results/architecture
python src/plot_compare.py --runs "${runs[@]}" --skip_scaling --out "$out"
python src/evaluate.py loss --ckpts "${ckpts[@]}" --out "$out/ckpt_eval.md"
python src/eval_prompts.py --runs "${runs[@]}" --grid architecture --out "$out/samples.jsonl"
```

`results.md` 汇总最终加权与分语料 loss、困惑度、参数量、训练时间、吞吐及峰值显存。`ckpt_eval.md` 用固定验证窗口复评最终 checkpoint。生成脚本用固定提示词、temperature 0.8、top-k 50 和 seed 42。对照时记录 GPU、PyTorch/CUDA 版本、编译设置和 batch，按已训练 token 对齐，并报告每组相对 GPT 的 loss、吞吐和显存差值。复现多 seed 对比时，对六组分别用 `--seed 1337`、`--seed 2027` 和 `--seed 2028`，每次指定新的 run 名，再把 18 个最终 checkpoint 交给同一条复评命令。

---

## 实验 G：s100m 架构消融

原版 GPT、仅 RoPE、仅 SwiGLU 和完整 Llama 式四组均在同一台 RTX 5090 上从头训练。统一使用 seed `1337`、相同 BPE-8192 数据及自然混合比例、上下文 512、BF16、`torch.compile`、micro-batch 64 和梯度累积 4。每组训练 11,450 步，共 1,500,774,400 token。完整 Llama 式启用 RoPE、SwiGLU、RMSNorm 并移除 bias。[训练与复评手册](training_s100m_architecture.md)

### 固定窗口复评

对每组的 `ckpt_last.pt` 计算验证 loss。每种语料使用同一批固定随机窗口（100 批 × 16 个窗口 × 512 token，共 819,200 token），按数据混合比例计算加权 loss。负差值表示验证 loss 更低。[原始复评表](../results/architecture_s100m_seed1337_20261202_180821/ckpt_eval.md)

| 组别 | 加权验证 loss ↓ | 相对 GPT | SmolLM ↓ | TinyStories ↓ |
|---|---:|---:|---:|---:|
| 原版 GPT | 2.394 | 基准 | 2.850 | 1.317 |
| 仅 RoPE | 2.364 | −0.030 | 2.814 | 1.300 |
| 仅 SwiGLU | 2.400 | +0.006 | 2.858 | 1.318 |
| 完整 Llama 式 | **2.359** | **−0.035** | **2.808** | **1.298** |

完整 Llama 式在两种语料上的验证 loss 均最低。加权 loss 相对 GPT 降低 **1.46%**，相对仅 RoPE 再降低 **0.005**。RoPE 是本轮收益最大的单项改动。仅 SwiGLU 在 s100m 的这轮试验中略高于 GPT，在实验 F 的 s10m 三个 seed 中均低于 GPT。两档实验的训练预算及学习率调度也不同，因此这个方向差异无法单独归因于模型规模。s100m 只做了 seed `1337`，跨 seed 的稳定性和 RMSNorm、去 bias 各自的影响仍未验证。

云端对同一批四个 checkpoint 重跑评估后，checkpoint 名、训练 token 数和三列验证 loss 均与原表一致，loss 一致到表格显示的三位小数。[云端重跑表](../results/architecture_s100m_seed1337_20261202_180821/ckpt_eval_reproduced.md)

![s100m 四组加权验证 loss 随训练 token 数变化](../results/architecture_s100m_seed1337_20261202_180821/val_overlay_tokens.png)

四组的有效训练时间在 112.0–115.8 分钟之间。GPT 和仅 SwiGLU 的峰值已分配显存约 16.4 GB，仅 RoPE 和完整 Llama 式约 18.5 GB。[训练统计](../results/architecture_s100m_seed1337_20261202_180821/results.md) · [续写样例](../results/architecture_s100m_seed1337_20261202_180821/samples.md)

---

## 复现命令

```bash
python src/plot_compare.py --runs runs/s10m runs/s50m runs/s100m --out docs/figures/
python src/evaluate.py loss --ckpts runs/s10m/ckpt_tok100M.pt runs/s50m/ckpt_tok100M.pt runs/s100m/ckpt_tok100M.pt \
    runs/s10m/ckpt_best.pt runs/s50m/ckpt_tok300M.pt runs/s100m/ckpt_tok300M.pt \
    runs/s50m/ckpt_best.pt runs/s100m/ckpt_tok1000M.pt runs/s100m/ckpt_best.pt --out docs/figures/ckpt_eval.md
python src/eval_prompts.py --runs runs/s10m runs/s50m runs/s100m --grid scale --out docs/results/samples_A.jsonl
python src/eval_prompts.py --runs runs/s100m --grid progress --out docs/results/samples_progress.jsonl
python src/eval_prompts.py --runs runs/s100m --grid sampling --out docs/results/samples_B.jsonl
# 实验 C
python src/prepare.py --tokenizer char --shards 1 --out_dir data/processed_char
python src/train.py --config configs/s10m_char.yaml
python src/evaluate.py bpb --runs runs/s10m runs/s10m_char runs/s50m runs/s100m
# 实验 D：KV cache 速度对比
python src/bench_kv_cache.py --run runs/s10m --prompt_tokens 250 --max_new_tokens 200 --repeats 2
python src/bench_kv_cache.py --run runs/s100m --prompt_tokens 4 --max_new_tokens 200 --repeats 2
python src/bench_kv_cache.py --run runs/s100m --prompt_tokens 250 --max_new_tokens 200 --repeats 2
# 上面的 eval_prompts 默认关闭 cache，保证和历史样例一致；只测速度时加 --use_cache
python src/eval_prompts.py --runs runs/s100m --grid sampling --use_cache --out /tmp/samples_speed.jsonl
# 实验 E
python src/train.py --config configs/s10m_ctl.yaml
python src/train.py --config configs/s10m_lr5e-4.yaml
python src/train.py --config configs/s10m_lr2e-3.yaml
python src/train.py --config configs/s10m_tts.yaml
python src/plot_ablation.py --runs runs/s10m_ctl runs/s10m_lr5e-4 runs/s10m_lr2e-3 runs/s10m_tts --out docs/figures/
```
