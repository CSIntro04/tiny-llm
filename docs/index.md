---
layout: home

hero:
  name: tiny-llm
  text: 从零训练迷你语言模型
  tagline: 上海交通大学计算机科学导论 B03 项目。从语料清洗和手写 Transformer 到训练、生成与评测。
  actions:
    - theme: brand
      text: 启动本地演示
      link: /guide/getting-started
    - theme: alt
      text: 阅读系统实现
      link: /guide/architecture
    - theme: alt
      text: 查看实验结果
      link: /guide/evaluation

features:
  - title: 数据与训练
    details: 用 SmolLM-Corpus 和 TinyStories 构建分词数据，训练三档 Decoder-only Transformer。
    link: /guide/training
  - title: 推理与交互
    details: 从命令行采样到 FastAPI 流式接口，理解 KV Cache 和网页中的生成对比。
    link: /guide/inference
  - title: 复现与维护
    details: 查阅复现记录、阶段设计、图表、代码地图与答辩材料。
    link: /README
---
