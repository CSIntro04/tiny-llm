<p align="center">
  <img src="docs/defense/slides/百事不如可口-小猫.png" width="160" alt="百事不如可口，抱着可乐的小猫">
</p>

<h1 align="center">tiny-llm</h1>
<p align="center">
  <strong>从零训练一个迷你语言模型</strong><br>
  只要不断猜下一个词，就能学会讲故事吗？
</p>

<p align="center">
  <a href="https://csintro04.github.io/tiny-llm/guide/getting-started.html#选环境"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat&amp;logo=python&amp;logoColor=white"></a>
  <a href="src/model.py"><img alt="PyTorch 2.14" src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white"></a>
  <a href="https://csintro04.github.io/tiny-llm/report/model.html#3-参数量统计"><img alt="Models 10M / 50M / 100M" src="https://img.shields.io/badge/Models-10M_%2F_50M_%2F_100M-F5C542?style=flat&amp;logo=huggingface&amp;logoColor=FFD21E"></a>
  <a href="https://csintro04.github.io/tiny-llm/"><img alt="Docs VitePress" src="https://img.shields.io/badge/Docs-VitePress-2D9469?style=flat&amp;logo=vitepress&amp;logoColor=white"></a>
  <a href="https://pan.sjtu.edu.cn/web/share/a028b655659437d77e18fdd72990daa8"><img alt="Weights Download" src="https://img.shields.io/badge/Weights-Download-8656C7?style=flat&amp;logo=icloud&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="#亲自试试">快速开始</a> ·
  <a href="https://csintro04.github.io/tiny-llm/">在线文档</a> ·
  <a href="https://csintro04.github.io/tiny-llm/guide/architecture.html">模型原理</a> ·
  <a href="https://csintro04.github.io/tiny-llm/report/experiments.html">实验报告</a>
</p>

这是上海交通大学 2026 年秋季「计算机科学导论」B03 小组项目。我们用 PyTorch 手写了一个 Decoder-only Transformer，自己训练分词器，再用英文故事和网页语料从零训练了三种规模的模型。

## 三个模型，一个 Timmy

我们只写了开头的四个词，三个模型居然把第一句续写得一字不差。

> **Once upon a time**, there was a little boy named Timmy.

接下来，Timmy 的一天有了三个版本。

| 模型 | 接下来发生了什么？ |
| --- | --- |
| 🐣 10M | 妈妈送给 Timmy 一辆新玩具车，他高兴地拿给爸妈看。 |
| 🐥 50M | Timmy 搭的积木塔倒了。朋友提议一起再搭一座。 |
| 🐓 100M | 妈妈催 Timmy 去洗澡。洗着洗着，他发现最爱的玩具卡车不见了。 |

表格概述了三段[英文续写](https://csintro04.github.io/tiny-llm/results/samples_A.html#once-upon-a-time)。我们把温度固定在 0.8，top-k 设为 50，随机种子设为 42。

讲童话挺像那么回事，考历史就露馅了。50M 模型把[法国大革命](https://csintro04.github.io/tiny-llm/results/samples_A.html#the-french-revolution-began)的开端写成了「1864 年的一个下午」。

## 亲自试试

用 CPU 就能续写，无需重新训练或安装 Node.js。装好 Miniconda，从[交大云盘](https://pan.sjtu.edu.cn/web/share/a028b655659437d77e18fdd72990daa8)下载 **`tiny-llm-weights.tar`**（约 701 MB），放到新克隆的项目根目录，在该目录运行以下命令。

```bash
# Mac 或没有 NVIDIA 显卡的电脑用 CPU 版。有 NVIDIA 显卡时改用 environment.yml
conda env create -f environment-cpu.yml
conda activate tiny-llm
tar -xkf tiny-llm-weights.tar -C runs/ s10m/ckpt_best.pt s50m/ckpt_best.pt s100m/ckpt_best.pt
python app/server.py --preload all
```

打开[本地网页](http://127.0.0.1:7860)，在「生成对比」里选「模型规模」，输入 `Once upon a time`。试着只换一个随机种子，这次主角还叫 Timmy 吗？

![网页的生成对比界面，展示同一个模型开关 KV Cache 时的续写和速度](docs/figures/app_compare.png)

只想看训练曲线？建好环境后直接运行 `python app/server.py --preload none`，免下载权重。遇到问题请看[快速开始与排查](https://csintro04.github.io/tiny-llm/guide/getting-started.html)。

## 我们发现了什么？

**[模型越大，故事就越好吗？](https://csintro04.github.io/tiny-llm/report/experiments.html#实验-a模型规模)**<br>
随着模型和训练数据量一起增加，验证损失从 3.098 降到 2.543，再到 2.409。可在五人盲评中，50M 和 100M 的故事语法得分只差了 0.04 分（满分 5 分）。

**[换成 Llama 式架构呢？](https://csintro04.github.io/tiny-llm/report/experiments.html#实验-fs10m-架构消融)**<br>
在 10M 规模下，我们用三个随机种子分别训练、复评。完整的 Llama 式架构比 GPT 基线的验证损失平均低了约 3.9%。

**[开了 KV Cache 就一定更快吗？](https://csintro04.github.io/tiny-llm/report/experiments.html#实验-dkv-cache-生成加速)**<br>
在 RTX 5060 Laptop GPU 上，给定 233 个 token 的开头，再生成 200 个 token，100M 模型的速度达到原来的 **1.67 倍**，10M 模型却只有 **0.98 倍**。

## 想挖得更深？

- **自己跑一遍**　[快速开始](https://csintro04.github.io/tiny-llm/guide/getting-started.html) · [数据与训练](https://csintro04.github.io/tiny-llm/guide/training.html)
- **读懂代码**　[模型与数据流](https://csintro04.github.io/tiny-llm/guide/architecture.html) · [推理与交互](https://csintro04.github.io/tiny-llm/guide/inference.html)
- **做个新实验**　[七组对照实验](https://csintro04.github.io/tiny-llm/report/experiments.html) · [开发指南](https://csintro04.github.io/tiny-llm/DEVELOPING.html)

---

训练语料来自 [SmolLM-Corpus 1B 子集](https://huggingface.co/datasets/ecreeth/1b-smollm-corpus)（ODC-By 1.0）和 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)（CDLA-Sharing-1.0）。[数据与许可](https://csintro04.github.io/tiny-llm/report/data.html) · [参考文献](https://csintro04.github.io/tiny-llm/README.html#参考文献)
