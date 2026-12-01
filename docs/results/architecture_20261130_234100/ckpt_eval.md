| run | checkpoint | 已训练 token | val（加权） | val SmolLM | val TinyStories |
|---|---|---|---|---|---|
| s10m_arch_gpt_20261130_234100 (14M) | ckpt_last.pt | 300M | 3.080 | 3.607 | 1.836 |
| s10m_arch_rope_20261130_234100 (14M) | ckpt_last.pt | 300M | 2.964 | 3.475 | 1.754 |
| s10m_arch_swiglu_20261130_234100 (14M) | ckpt_last.pt | 300M | 3.003 | 3.523 | 1.775 |
| s10m_arch_rmsnorm_20261130_234100 (14M) | ckpt_last.pt | 300M | 3.083 | 3.609 | 1.840 |
| s10m_arch_no_bias_20261130_234100 (14M) | ckpt_last.pt | 300M | 3.096 | 3.621 | 1.853 |
| s10m_arch_llama_20261130_234100 (14M) | ckpt_last.pt | 300M | 2.958 | 3.471 | 1.743 |

每个来源在同一批 0.82M 个验证 token 上评估（固定随机窗口）。
