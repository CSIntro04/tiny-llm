# 答辩问题清单与参考回答

汇总 01–08 各阶段文档末尾的"答辩可能被问的问题"。每题 2–4 句参考回答，尽量给出代码位置和本项目的实测数字。**每位组员都要能回答全部问题**，不只是自己负责的部分。概念速查见 [glossary.md](glossary.md)。

## 一、整体

**什么是 next-token prediction？为什么它能学到语言？**
给定前面的 token，预测下一个 token 的概率分布；训练目标是让真实的下一个 token 概率尽量大。要把这件事做好，模型必须学会语法（下一个词的词性）、常识（"plants convert ... into"后面接什么）和上下文关系（前文出现的名字）。这个目标不需要人工标注，任何文本都能当训练数据。

**Decoder-only 是什么？和原始 Transformer 的 Encoder-Decoder 有什么区别？**
原始 Transformer 是翻译模型：编码器双向读完原文，解码器一边看编码器输出一边逐词生成译文。Decoder-only 去掉了编码器和交叉注意力，只保留带因果掩码的自注意力层，输入和输出是同一个序列。GPT 系列都是这种结构，适合"续写"这种任务。

**整个流程是什么？**
文本 → 清洗 → BPE 编码成 token id → 存成 uint16 的 .bin（`src/prepare.py`）→ 随机截取长度 513 的片段，x 是前 512 个、y 是后 512 个（`src/utils.py:15`）→ 模型输出每个位置对下一个 token 的打分 → cross entropy 损失 → 反向传播 + AdamW（`src/train.py`）→ 生成时每步取最后一个位置的分布抽样（`src/sample.py` 的 `generate`）。

## 二、数据与词元化

**两个数据集分别是什么？为什么混合？比例怎么定的？**
SmolLM-Corpus 1B 子集是教育类网页（FineWeb-Edu 87%）和合成教科书（Cosmopedia 13%），词汇和知识面广；TinyStories 是只用儿童词汇的短故事，结构简单，小模型也能写出连贯的故事。混合后可以分来源看 val loss，观察规模收益在难/易文本上的差别。比例按各来源训练 token 数自然混合（70.3% : 29.7%），训满一轮时每个 token 恰好看一遍。

**什么是 token？BPE 怎么训练？**
token 是模型处理的基本单位，每个 token 对应一个整数 id。BPE 从 256 个字节开始，反复统计语料里最常出现的相邻对并合并成新符号，直到词表达到 8192。可以现场跑 `python src/tokenizer.py` 演示手写 BPE：前几次合并是 `h+e → he`、`' '+t → ' t'`、`' t'+he → ' the'`（`src/tokenizer.py:183`）。正式训练用的是 HF `tokenizers` 库的 ByteLevel BPE，算法相同，速度快得多。

**词表为什么选 8192？embedding 占多少参数？**
embedding 是 V×C 的表，词表越大，参数越多：s10m 的 embedding 是 8192×384 = 315 万；如果用 GPT-2 的 50257 词表就是 1930 万，比模型其余部分（1065 万）还大。但词表太小会把一个词切成很多碎片，512 的上下文能装的内容变少。8192 下平均每个 token 约 3.9 个字符，是两者的折中。

**SmolLM 的验证集怎么切的？为什么按文档切？**
没有官方验证集，我们按文档哈希切出 0.5%（`src/prepare.py:171`，`is_val`）。按文档而不是按 token 切，是为了避免同一篇文章的前半段在训练集、后半段在验证集，让 val loss 偏乐观。用哈希而不是随机数，结果只取决于文档内容，可复现，重复文档也一定落在同一边。

**x 和 y 是什么关系？**
y 就是 x 向右移一位：`x = data[i : i+512]`，`y = data[i+1 : i+513]`。位置 t 的预测目标是位置 t+1 的真实 token，所以一个长度 512 的序列同时提供了 512 道"预测下一个词"的题。

**数据许可是什么？要注意什么？**
SmolLM 是 ODC-By 1.0，使用时需要署名；TinyStories 是 CDLA-Sharing-1.0，再分发数据时要用同样的许可。我们的仓库不包含原始数据，只包含分词器和统计信息，README 里写了署名。

## 三、模型

**注意力的计算过程和张量形状？**（`src/model.py` 的 `_attend` / `forward`）
输入 `(B,T,C)` 经过 `c_attn` 变成 `(B,T,3C)`，拆成 q、k、v 各 `(B,T,C)`；再 view 成 `(B,T,nh,hs)`、transpose 成 `(B,nh,T,hs)`，让每个头独立计算。`q @ kᵀ / √hs` 得到 `(B,nh,T,T)` 的打分矩阵，第 i 行是位置 i 对各位置的关注程度；加因果掩码、softmax 后乘 v 得到 `(B,nh,T,hs)`，最后 transpose + view 合并回 `(B,T,C)`，经过 `c_proj` 混合各头的信息。

**因果掩码的作用？去掉会怎样？**
掩码让位置 i 只能看到 j ≤ i 的位置。训练时一次喂入整句并行预测每个位置的下一个词，如果位置 i 能看到 i+1，就等于直接看到了答案：训练 loss 会降得极低，但生成时没有未来信息，模型完全不会写。测试 `tests/test_model.py` 里检查了"修改位置 t 之后的 token，位置 0..t 的 logits 不变"。

**为什么除以 √d？**
q、k 每一维近似独立、方差为 1 时，点积的方差是 hs（64）。不缩放的话打分的数值很大，softmax 会接近 one-hot，梯度几乎为零。除以 √hs 把方差拉回 1。

**多头的意义？**
把 768 维拆成 12 个 64 维的子空间，每个头独立算注意力，可以同时关注不同的关系，比如一个头看前一个词、一个头看句子主语。参数量和单头一样，只是分组计算。

**残差连接和 LayerNorm 的作用？Pre-LN 和 Post-LN 的区别？**（`src/model.py` 的 `Block.forward`）
残差 `x = x + f(x)` 让子层只学"增量"，梯度可以沿恒等路径直接传回浅层，深层网络才训练得动。LayerNorm 把每个 token 的向量归一化，稳定数值范围。原论文是 Post-LN（先加残差再归一化），我们用 Pre-LN（归一化放在子层之前），残差路径上没有任何变换，深层训练更稳定，不太依赖 warmup。

**权重共享省了多少参数？为什么合理？**（`src/model.py:195`）
输出层 `lm_head` 和输入的 `wte` 用同一个 V×C 矩阵，s100m 省 629 万参数，s10m 省 315 万（占总参数 22%）。合理性在于：输入时"id → 向量"和输出时"向量 → 和每个词有多像"是同一种语义对应关系，共享后两边互相提供训练信号，实践中效果通常更好。

**参数量怎么算？每层为什么约 12C²？**
注意力有 4 个 C×C 矩阵（q、k、v、输出投影）= 4C²，MLP 有 C×4C 和 4C×C 两个矩阵 = 8C²，合计 12C²；再加上 bias 和两个 LayerNorm 共 13C。s100m：12×768² + 13×768 = 7,087,872 每层，×14 层再加 embedding 6,291,456 和位置编码 393,216，总共 105.92M。`python src/model.py` 打印按组件拆分的统计，见 [model.md](../report/model.md)。

**为什么位置编码是必须的？**
注意力只看 q、k 的内容，对顺序不敏感：打乱输入顺序，输出也只是跟着打乱。所以要把位置信息加进输入。我们用可学习的绝对位置编码 `wpe`（512×C），因此上下文最长 512。

## 四、损失

**为什么用 cross entropy？**（`src/model.py:237`）
每个位置都是一个 8192 类的分类问题。cross entropy 就是正确 token 的 −log p 的平均，最小化它等价于最大化训练数据的似然。它对"自信地猜错"惩罚很重，梯度形式也很简单（softmax 输出减 one-hot）。

**初始 loss 为什么 ≈ ln(V)？**
随机初始化时 logits 都接近 0，softmax 接近均匀分布，每个 token 的概率约 1/8192，loss = −ln(1/8192) = ln 8192 ≈ 9.01。我们实测 s10m 初始 val loss 9.07，s100m 9.18，符合预期；明显偏高的话说明初始化有问题。

**困惑度是什么？**
困惑度 = exp(loss)，可以理解为"模型平均在多少个候选词里犹豫"。s100m 的 val loss 2.409，困惑度 11.1；s10m 是 22.2。

## 五、训练

**为什么用 AdamW 而不是 SGD？和 Adam 有什么区别？**
Adam 给每个参数自适应地调整步长（用梯度一阶、二阶矩的估计），对 Transformer 这种各层梯度量级差异很大的模型比 SGD 好调得多。AdamW 把 weight decay 和梯度更新解耦，直接对参数乘一个衰减系数，而不是加到梯度里经过 Adam 的缩放。我们只对二维权重做 decay，bias 和 LayerNorm 不做（`src/model.py:281`）。

**warmup 解决什么问题？为什么后期要降学习率？**（`src/utils.py:110`）
刚开始参数是随机的、梯度方向不可靠，Adam 的二阶矩估计也还不准，一上来就用大步长容易发散，所以前 200 步从 0 线性升到峰值。之后按余弦曲线降到峰值的 1/10：后期用小步长在低谷附近精细收敛。我们的实验也看到，学习率衰减完的 checkpoint 比同 token 数但学习率还高的 checkpoint loss 低。

**梯度裁剪的作用？**（`src/train.py:236`）
如果所有参数梯度的总范数超过 1.0，就整体等比缩小到 1.0。偶尔遇到特别难的 batch 会产生很大的梯度，裁剪防止一步把参数"打飞"。方向不变，只限制步长。

**梯度累积是什么？和直接用大 batch 等价吗？**（`src/train.py:225-232`）
显存放不下 256 条序列时，把它拆成几个 micro-batch 依次前向、反向，梯度累加起来再更新一次参数。每个 micro-batch 的 loss 先除以累积次数，累加结果就等于大 batch 的平均梯度。数学上等价（只差浮点误差），差别只在 BatchNorm 这种依赖 batch 统计量的层，我们的模型没有。本地 8GB 显卡训练 s100m 就是 16 × 16。

**bf16 和 fp16 有什么区别？为什么 bf16 不需要 GradScaler？**
两者都是 16 位。fp16 指数位只有 5 位，能表示的最小数大约 6e-8，小梯度会下溢成 0，所以要先把 loss 放大（GradScaler）。bf16 有 8 位指数，和 fp32 的范围相同，只是精度低一些，不会下溢，所以不需要缩放。我们用 autocast：矩阵乘法用 bf16，参数和优化器状态仍是 fp32。

**训练 loss 和验证 loss 的差距说明了什么？**
差距大（train 远低于 val）说明过拟合，在背训练集。我们三个模型的 train − val 一直在 ±0.08 内波动（`docs/figures/train_val_gap.png`），没有过拟合：s100m 只训练了 0.92 轮，大部分数据只看过一次。

**一个 epoch 是多少步？你们的模型看了几遍数据？**
训练集 16.3 亿 token，每步 131072 token，一轮约 12,437 步。s10m 训练 2,290 步（约 18%），s50m 7,630 步（61%），s100m 11,450 步（0.92 轮），都没有超过一轮。

**为什么 50 系显卡需要 CUDA 12.8？**
RTX 50 系是 Blackwell 架构（sm_120），只有 CUDA 12.8 以上的编译器能为它生成 kernel。老版本 PyTorch 没有这些 kernel，会报 `no kernel image is available`。

## 六、生成

**模型输出的是什么？怎么从 logits 变成一个具体的词？**（`src/sample.py` 的 `sample_next`）
模型对最后一个位置输出 8192 个打分（logits）。先除以 temperature，再按 top-k / top-p 把候选范围之外的打分设成 −∞，softmax 变成概率分布，最后按概率随机抽一个 token。把它接到输入末尾，重复这个过程。

**temperature 的数学含义？T→0 和 T→∞ 分别会怎样？**
概率 = softmax(z / T)。T < 1 放大打分差距，分布更尖；T > 1 缩小差距，分布更平。T→0 时变成 one-hot，就是 greedy（总选概率最大的）；T→∞ 时变成均匀分布，完全随机。实验 B：T=1.5 时出现了"Cariboo chrysog"这类不存在的词。

**top-k 和 top-p 的区别？各自的优缺点？**
top-k 只在概率最高的 k 个词里抽，简单，但 k 是固定的：模型很确定时 k=50 也嫌多，很不确定时又嫌少。top-p 保留累计概率刚好达到 p 的最小集合，候选数量随分布自动变化。实验 B 中 T=1.0 下 top-k=50 和 top-p=0.9 效果接近；T=1.5 时 top-k=50 能把乱码拉回正常拼写。

**为什么 greedy 解码容易重复？**
每步都选最可能的词，一旦生成了一个循环，循环里的每一步本身都是"最可能"的，模型就跳不出来。实验 B 里 greedy 的说明文整句复读"What is the difference between photosynthesis and photosynthesis?"，distinct-2 只有 0.53。

**上下文超过 512 个 token 怎么办？**
位置编码只有 512 个，生成时只保留最后 512 个 token 作为输入（`src/sample.py` 的 `_cached_logits`），更早的内容模型看不到。用 KV cache 时，cache 长度到 512 会丢掉旧 cache、重新 prefill 最后 512 个 token，保持和原来一样的滑动窗口。

**生成一段文本时模型前向了多少次？**
分两种说法。**调用次数**仍然是一步一次：首轮 prefill 一次，之后每生成一个 token 再 decode 一次，生成 200 个 token 约 201 次。**每次的计算量**变了：没有 cache 时每次都要为整个前缀算 K/V 和注意力，有 cache 时每次只算新 token，历史 K/V 直接复用。

**KV cache 缓存什么？为什么不缓存 q？**
缓存每层每个头已经算过的 K 和 V。q 是"当前位置想找什么信息"，只对当前这个新 token 有意义，用完就丢；K/V 是"历史位置提供什么信息"，后面的 token 还要反复用到，所以只缓存 K/V。位置编码和因果掩码也要处理：新 token 的位置从 cache 长度开始，带 cache 一次输入多个 token 时要传按绝对位置切好的掩码。

**有 cache 和没 cache 的输出为什么可能不一样？**
数学上应该一致。但 GPU bf16 下"整段前向"和"增量 decode"的计算顺序不同，logits 会有极小误差，greedy 在差距很小时可能选到不同 token。CPU fp32 的测试里两者逐 token 一致；历史样例对比（`demo_check`、`eval_prompts`）默认关闭 cache 就是为了避免这个误差。答辩演示的界面默认开着 cache，所以现场输出可能在若干 token 后和 PPT、讲稿里的样例不同；前面逐字相同、后面换了一条同样合理的续写，就是这个原因，不是模型或代码出错。

## 七、实验

**你们的对比公平吗？控制了哪些变量？**
三个模型用同一份数据、同一个分词器、同一个随机种子、同样的有效 batch（131072 token/步）、同样的 warmup 和 cosine 调度、同样的优化器设置。只有结构、学习率和训练 token 数不同，学习率是按模型大小选的常用值。

**三个模型训练的 token 数不同，怎么保证比较公平？**
除了比最终 loss，还用训练中途保存的 `ckpt_tok100M/300M/1000M.pt` 在同一批验证数据上重新评估（`src/evaluate.py`）。在 3 亿 token 处，s10m 3.082，s50m 2.843，s100m 2.810，大模型仍然更低，而且这时大模型的学习率还没衰减，比较对它们是不利的。

**为什么大模型学习率要小？**
参数越多、层越深，同样的学习率下每一步对输出的影响越大，训练更容易不稳定。经验上峰值学习率随宽度增大而减小，我们用 1e-3、6e-4、4e-4。

**什么是 scaling law？你们的结果符合吗？**
loss 随参数量和数据量按幂律下降：每多花 10 倍计算量，loss 下降的幅度越来越小，最终趋近数据本身的熵。我们三个点的计算量约 2.5e16、3.3e17、9.5e17 FLOPs，每 10 倍计算量，前一段 loss 降 0.50、后一段降 0.29，往右越来越平，和幂律的形状一致（`docs/figures/scaling.png`）。只有三个点，不足以拟合出可靠的指数。

**0.1B 模型的数据够吗？怎么判断欠拟合还是过拟合？**
看 train 和 val 的差距：过拟合时 train 明显低于 val；我们的差距一直在 ±0.08 内，没有过拟合。s100m 用了 15 亿 token，约 14 token/参数，比 Chinchilla 的约 20 略少，val loss 到最后还在下降，所以更可能是欠拟合，多给数据还会更好。

**为什么小模型在 TinyStories 上还行，在 SmolLM 上差很多？**
TinyStories 词汇少、句式固定，s10m 的 loss 就已经到 1.85；SmolLM 是真实网页和教科书，词汇和知识面广得多，需要记住的东西多，模型容量就成了瓶颈。从 s10m 到 s100m，SmolLM 降了 0.76，TinyStories 只降了 0.52。

**temperature 设多少最好？为什么？**
我们推荐 T=0.7–0.8 加 top-k=50，界面默认 T=0.8。更低会陷入循环，更高会出现乱码；这组设置既不容易复读，也很少拼错词。但"最好"取决于任务，distinct-2 高不代表质量好，要结合人工阅读看。

**盲评是怎么做的？结果可信吗？**
30 条样本打乱顺序、隐藏模型名，五位打分人独立按语法、连贯、事实、重复打 1–5 分。R3 的"重复"一项和自动指标的相关系数是 −0.75（其他四人都是正的），判断为理解反了规则，按 6−x 换算；R4 整体打分偏松（均分高约 1 分），但去掉 R4 后模型排序不变，所以保留。这些都在文档里如实记录了。每格只有 5 条样本，相差 0.2 以内看作持平。

**字符级和 BPE 为什么不能直接比 loss？**
字符级每个 token 是 1 个字符，BPE 每个 token 约 3.9 个字符，"每个 token 的 loss"衡量的东西不一样。我们换算成 bits-per-byte（总 NLL / ln2 / 字节数），在同一段原文上比较：SmolLM 上 BPE 1.367、字符级 1.602，BPE 更好。

**三个模型的输出差异和 loss 的差距一致吗？**
基本一致。s10m 到 s50m 的 loss 差距大（0.555），盲评里故事的语法、连贯分也提升明显；s50m 到 s100m 的 loss 只差 0.134，故事分几乎一样，只有说明文还在进步。

**为什么 s10m 的消融结论比 s100m 更稳？**
s10m 的六组各跑三个训练 seed，每个变体和同 seed 的 GPT 配对。s100m 的四组只跑 seed `1337`，云端额外评估一次的是同一批 checkpoint。两档都观察到仅 RoPE 是收益最大的已测单项。SwiGLU 在两档的方向不同，模型规模、训练预算和学习率调度都发生了变化。[架构消融对照](../report/experiments.md#架构消融对照)

**为什么同样打开 KV Cache，s100m 加速明显，s10m 基本持平？**
增量生成省下历史 token 的前向计算。小模型在 batch=1 时每步计算量较小，Python 调度、内核启动和拼接缓存仍有开销。RTX 5060 Laptop GPU、BF16、233-token prompt 下，s100m 从 171 到 286 tok/s，s10m 从 704 到 688 tok/s。窗口满后当前实现会重新 prefill，原测试的三组输入都未触窗。[KV Cache 测速](../report/experiments.md#实验-dkv-cache-生成加速)

## 八、复现与环境

**怎么证明别人能照着 README 复现？**
2026-11-20 在一台完全干净的 Linux 机器上（Intel Core Ultra 5 125H，18 线程，无 NVIDIA 显卡）用 `git worktree` 拉出副本、新建独立环境，从头跑通：建环境 94 秒；`check_env.py` 三项通过；`pytest tests/` 35 passed / 7 skipped（KV cache 扩展后无 checkpoint 为 44 passed / 7 skipped）；`--shards 1` 数据 3 分 36 秒、2.54 亿训练 token；debug 模型 1200 步（fp32）训练 50.8 分钟，val 9.06 → 3.99；`sample.py` 正常生成，230 tok/s。全程只用 README 里的命令，记录在 [01-environment.md](../design/01-environment.md) 的环境记录。

**没有 GPU 怎么办？**
用 `environment-cpu.yml` 建环境（环境名同样是 `tiny-llm`）：`check_env.py` 自动按 CPU 检查，`train.py` 自动关闭 `torch.compile`，`sample.py` 和两套界面自动退回 CPU。CPU 能跑测试、生成、界面和 debug 训练；正式规模的训练仍需要 GPU。CPU 训练要加 `--dtype float32`（除非 CPU 支持 AVX512-BF16）。

**为什么 CPU 上 bf16 会慢到不可用？**
bf16 矩阵乘法要靠 CPU 指令集加速：Zen 4 等支持 AVX512-BF16 的 CPU 没问题；Intel 12 代以后的大小核（如 Core Ultra）没有 AVX512/AMX，PyTorch 会退回极慢的软件实现——实测 30 分钟走不完 1 步。加 `--dtype float32` 后 2.4 秒/步（约 6.5k tok/s）。这是硬件限制，不是代码 bug；GPU 上继续用 bf16。

**HuggingFace 下载失败怎么办？**
国内网络下 `huggingface.co` 经常 DNS 解析失败，先 `export HF_ENDPOINT=https://hf-mirror.com` 再跑 `prepare.py`。脚本按文件下载、已下载的会跳过，中断后重跑同一条命令即可续上；注意 `meta.json`、`tokenizer.json` 会重新生成，建议在副本里跑。

**conda 建环境很慢或报错怎么办？**
先 `conda config --show-sources`，两个位置都要看（`~/.condarc` 和 `~/miniconda3/.condarc`）；去掉 `defaults`、设 `channel_priority: strict`，再 `conda clean -i`。只用 conda-forge + TUNA 实测 94 秒。环境名冲突时报 `prefix already exists`，用 `-n` 换个名字，不要删掉现有可用环境。

## 九、展望与个人

**如果给你们更多时间/算力，下一步做什么？**
先为 s100m 增加配对 seed，看 RoPE 和完整组相对 GPT 的收益是否稳定。推理侧可以测量窗口重建的耗时，再验证预分配缓存能否减少 `torch.cat` 的开销。若要扩展上下文长度，需要单独评估长序列的质量与速度。

**这个项目里你个人负责什么？遇到的最大问题是什么？**（各自准备，提纲）
- A（数据 + 采样 + KV cache）：TinyStories 约 6% 的故事引号乱码（`â€™`），修复前一个分片要丢 3.2 万篇，修复后全量只丢 406 篇；top-p 实现时第一个让累计概率超过 p 的 token 要保留；KV cache 要处理位置偏移、带 cache 的因果掩码和超过 512 后的窗口重建。
- B（模型 + 训练）：权重共享与初始化的顺序；`load_model` 直接读到 GPU 时 AdamW 状态白占显存；本地 8GB 跑不动正式训练，改到云端 5090。
- C（实验 + 界面 + 报告）：相同 token 数比较要单独评估中途 checkpoint；盲评 R3 反向打分的发现和处理；字符级 vs BPE 必须换算到 bpb。

## 附：5 分钟答辩演示脚本

现场操作细节、预期输出和兜底方案见 [demo.md](demo.md)。

1. **三模型对比（1 分钟）**：打开界面"三模型对比"页，输入 "Once upon a time"，默认参数（T=0.8，top-k=50，seed=42）生成。讲：三个模型都能写故事；再换 "The French Revolution began"，s10m 反复说"Roman Empire"，s100m 开始出现 1789 这样的正确年份，但事实仍然是编的。
2. **调温度（1 分钟）**：切到「手稿创作」，用 s100m 续写 `Photosynthesis is the process`。固定 top-k=50，对照 T=0 和 0.8 的输出。
3. **实验结果（1.5 分钟）**：打开「实验数据」，依次展示规模曲线、架构消融对照和 KV Cache 吞吐。
4. **代码（1.5 分钟）**：打开 `src/model.py` 的 `CausalSelfAttention.forward`，讲注意力 forward 的形状变化、因果掩码、为什么除以 √hs。

## 待办

- [ ] 每位组员完成一次模拟答辩（另一位组员随机抽 5 题）。
- [x] 另一位组员在干净环境里按 README 从头跑到 debug 模型生成。（2026-11-20，无 GPU 的 Linux 机器；环境创建 94 秒、数据 3 分 36 秒、debug 1200 步 50.8 分钟、生成 230 tok/s，记录见 [01-environment.md](../design/01-environment.md)）
