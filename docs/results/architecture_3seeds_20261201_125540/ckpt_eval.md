| run | checkpoint | 已训练 token | val（加权） | val SmolLM | val TinyStories |
|---|---|---|---|---|---|
| s10m_arch_gpt_20261130_234100 (14M) | ckpt_last.pt | 300M | 3.080 | 3.607 | 1.836 |
| s10m_arch_rope_20261130_234100 (14M) | ckpt_last.pt | 300M | 2.964 | 3.475 | 1.754 |
| s10m_arch_swiglu_20261130_234100 (14M) | ckpt_last.pt | 300M | 3.003 | 3.523 | 1.775 |
| s10m_arch_rmsnorm_20261130_234100 (14M) | ckpt_last.pt | 300M | 3.083 | 3.609 | 1.840 |
| s10m_arch_no_bias_20261130_234100 (14M) | ckpt_last.pt | 300M | 3.096 | 3.621 | 1.854 |
| s10m_arch_llama_20261130_234100 (14M) | ckpt_last.pt | 300M | 2.958 | 3.471 | 1.743 |
| s10m_arch_rope_seed2027_20261201_005707 (14M) | ckpt_last.pt | 300M | 2.968 | 3.480 | 1.759 |
| s10m_arch_llama_seed2027_20261201_005707 (14M) | ckpt_last.pt | 300M | 2.953 | 3.465 | 1.744 |
| s10m_arch_rope_seed2028_20261201_011104 (14M) | ckpt_last.pt | 300M | 2.967 | 3.479 | 1.758 |
| s10m_arch_llama_seed2028_20261201_011104 (14M) | ckpt_last.pt | 300M | 2.957 | 3.468 | 1.748 |
| s10m_arch_gpt_seed2027_20261201_125540 (14M) | ckpt_last.pt | 300M | 3.073 | 3.598 | 1.830 |
| s10m_arch_gpt_seed2028_20261201_125540 (14M) | ckpt_last.pt | 300M | 3.077 | 3.601 | 1.838 |
| s10m_arch_swiglu_seed2027_20261201_125540 (14M) | ckpt_last.pt | 300M | 3.005 | 3.525 | 1.775 |
| s10m_arch_swiglu_seed2028_20261201_125540 (14M) | ckpt_last.pt | 300M | 3.002 | 3.521 | 1.774 |
| s10m_arch_rmsnorm_seed2027_20261201_125540 (14M) | ckpt_last.pt | 300M | 3.074 | 3.600 | 1.831 |
| s10m_arch_rmsnorm_seed2028_20261201_125540 (14M) | ckpt_last.pt | 300M | 3.076 | 3.600 | 1.838 |
| s10m_arch_no_bias_seed2027_20261201_125540 (14M) | ckpt_last.pt | 300M | 3.087 | 3.615 | 1.840 |
| s10m_arch_no_bias_seed2028_20261201_125540 (14M) | ckpt_last.pt | 300M | 3.068 | 3.589 | 1.834 |

每个来源在同一批 0.82M 个验证 token 上评估（固定随机窗口）。
