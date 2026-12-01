| run | checkpoint | 已训练 token | val（加权） | val SmolLM | val TinyStories |
|---|---|---|---|---|---|
| s10m_arch_rope_seed2028_20261201_011104 (14M) | ckpt_last.pt | 300M | 2.967 | 3.479 | 1.758 |
| s10m_arch_llama_seed2028_20261201_011104 (14M) | ckpt_last.pt | 300M | 2.957 | 3.468 | 1.748 |

每个来源在同一批 0.82M 个验证 token 上评估（固定随机窗口）。
