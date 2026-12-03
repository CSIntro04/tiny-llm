| run | checkpoint | 已训练 token | val（加权） | val SmolLM | val TinyStories |
|---|---|---|---|---|---|
| s100m_arch_gpt_seed1337_20261202_180821 (106M) | ckpt_last.pt | 1501M | 2.394 | 2.850 | 1.317 |
| s100m_arch_rope_seed1337_20261202_180821 (106M) | ckpt_last.pt | 1501M | 2.364 | 2.814 | 1.300 |
| s100m_arch_swiglu_seed1337_20261202_180821 (106M) | ckpt_last.pt | 1501M | 2.400 | 2.858 | 1.318 |
| s100m_arch_llama_seed1337_20261202_180821 (105M) | ckpt_last.pt | 1501M | 2.359 | 2.808 | 1.298 |

每个来源在同一批 0.82M 个验证 token 上评估（固定随机窗口）。
