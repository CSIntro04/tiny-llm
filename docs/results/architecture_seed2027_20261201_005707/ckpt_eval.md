| run | checkpoint | 已训练 token | val（加权） | val SmolLM | val TinyStories |
|---|---|---|---|---|---|
| s10m_arch_rope_seed2027_20261201_005707 (14M) | ckpt_last.pt | 300M | 2.968 | 3.480 | 1.759 |
| s10m_arch_llama_seed2027_20261201_005707 (14M) | ckpt_last.pt | 300M | 2.953 | 3.465 | 1.744 |

每个来源在同一批 0.82M 个验证 token 上评估（固定随机窗口）。
