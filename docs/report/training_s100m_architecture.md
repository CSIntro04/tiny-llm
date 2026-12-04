# s100m 架构消融训练方案

已完成 seed `1337` 的四组正式训练和云端复评。结果见[实验 G](experiments.md#实验-gs100m-架构消融)。

建议在 **RTX 5090 上先跑四组，每组从头训练 15 亿 token**。比较完整 Llama 式结构在 s100m 上的收益、RoPE 和 SwiGLU 各自的收益，以及完整组比最好的单项组多改善多少。已有 s10m 三种子结果中，RoPE 和 SwiGLU 的收益更一致，完整组比 RoPE 的加权验证 loss 平均再低 **0.0103**。[s10m 三种子结果](experiments.md#三个-seed-的统一复评)

## 实验矩阵和预算

| 顺序 | 组别 | 相对 GPT 的改动 | 总参数 | 非嵌入参数 |
|---|---|---|---:|---:|
| 1 | `gpt` | 原版对照 | 105.916M | 99.232M |
| 2 | `rope` | 仅换 RoPE | 105.523M | 99.232M |
| 3 | `swiglu` | 仅换 SwiGLU | 105.931M | 99.246M |
| 4 | `llama` | RoPE + SwiGLU + RMSNorm + 去掉 bias | 105.404M | 99.113M |
| 可选 | `rmsnorm` | 仅换 RMSNorm，保留 bias | 105.916M | 99.232M |
| 可选 | `no_bias` | 仅去掉 bias | 105.797M | 99.113M |

六组总参数相差不到 **0.5%**。s100m 的 SwiGLU 中间宽度为 2048，三张前馈权重矩阵的权重总数等于原版两张矩阵的权重总数。[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)

统一使用 seed `1337`、同一份 `data/processed/`、上下文 `512`、BF16、`batch_size=64` 和 `grad_accum=4`。每步 **131,072 token**，共 **11,450 步 / 1,500,774,400 token**。学习率沿用 `4e-4`、200 步 warmup 和 cosine 衰减。[s100m 正式配置](https://github.com/CSIntro04/tiny-llm/blob/main/configs/s100m.yaml)

- **四组约 7 小时 44 分钟有效训练，建议预留 9–10 小时墙钟。** 原版 GPT 在 5090 上的历史记录是 115.9 分钟、稳定吞吐约 216k tok/s、峰值已分配显存 16.49 GB。其他架构的速度和显存以冒烟为准。[历史训练日志](https://github.com/CSIntro04/tiny-llm/blob/main/runs/s100m.out)
- **六组约 11 小时 35 分钟有效训练。** 若报告需要四项改动各自的 s100m 单项结果，跑满六组。若主要关心完整组能否稳定胜过 GPT，优先把额外两组预算用在 seed `2027` 的 GPT 与 Llama 配对复跑。
- **已有数据之外，四组建议留 40 GB，六组建议留 60 GB。** 每个含优化器状态的 checkpoint 约 1.27 GB，每个正式 run 最多保留 5 个，每个冒烟 run 最多保留 2 个。5060 Ti 8GB 可用于小批量冒烟或复评，正式组集中在同一台 5090 上。

## 1. 在 5090 上准备环境和配置

在仓库根目录用同一个 Bash 会话执行。SSH 用户可先运行 `tmux new -s s100m-arch`。服务器代码需包含 s10m 架构消融实现。

```bash
conda activate tiny-llm
nvidia-smi
df -h .
python src/check_env.py
python -c 'import torch, tokenizers; assert torch.cuda.is_available()'

for f in data/processed/{smollm,tinystories}_{train,val}.bin \
         data/processed/{meta,tokenizer}.json; do
    if [[ ! -s "$f" ]]; then
        printf '缺少 %s\n' "$f"
    fi
done
```

自检通过、文件齐全后继续。若缺处理后的数据，优先从原训练机同步整份 `data/processed/`。[数据准备步骤](training_llama_ablation.md#2-准备同一份训练数据)

训练启动器要求命令行覆盖的键已存在于 YAML。下面从原配置生成临时副本，加入三个默认关闭的架构开关。记下 `tag`，重连时用它定位本轮训练。

```bash
config="$(mktemp /tmp/tiny-llm-s100m-arch.XXXXXX)"
python - "$config" <<'PY'
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path("configs/s100m.yaml").read_text())
cfg["model"].update(rope=False, swiglu=False, rmsnorm=False)
Path(sys.argv[1]).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

tag="$(date +%Y%m%d_%H%M%S)"
seed=1337
batch=64
accum=4
groups=(gpt rope swiglu llama)
# 完整六组用 groups=(gpt rope swiglu llama rmsnorm no_bias)
printf 'tag=%s seed=%s batch=%s accum=%s\n' "$tag" "$seed" "$batch" "$accum"

run_arch() {
    local group="$1" name="$2"
    local -a flags=()
    shift 2
    case "$group" in
        gpt) ;;
        rope|swiglu|rmsnorm) flags=("--$group" true) ;;
        no_bias) flags=(--bias false) ;;
        llama) flags=(--rope true --swiglu true --rmsnorm true --bias false) ;;
        *) return 2 ;;
    esac
    python -u src/train.py --config "$config" --name "$name" \
        --seed "$seed" --batch_size "$batch" --grad_accum "$accum" \
        "${flags[@]}" "$@"
}
```

## 2. 每组先跑 50 步

```bash
for group in "${groups[@]}"; do
    time run_arch "$group" "smoke_s100m_arch_${group}_b${batch}_${tag}" \
        --stop_iter 50 --eval_iters 2 || break
done
```

每组都应显示 `完成：step 50`。用各组末几条稳定吞吐估算正式训练时间，公式为 **1,500,774,400 ÷ tok/s ÷ 3600**，单位为小时。若任一组 OOM，所有组统一改成 `batch=32` 和 `accum=8`，换新 `tag` 重跑冒烟。这样有效 batch 和 token 预算一致。冒烟验证训练、评估和存档，架构排序看正式训练结果。

## 3. 正式训练

```bash
for group in "${groups[@]}"; do
    name="s100m_arch_${group}_seed${seed}_${tag}"
    time run_arch "$group" "$name" || break
done
```

每组结束应显示 `完成：step 11450`。若训练中断且该组已保存 `ckpt_last.pt`，设置 `group` 为实际中断的组，恢复本轮的 `tag`、`seed`、`batch`、`accum` 后续训。若换了 Bash 会话，先重新执行第 1 步定义函数，再恢复这些变量。

```bash
group=rope  # 替换为实际中断的组
name="s100m_arch_${group}_seed${seed}_${tag}"
run_arch "$group" "$name" --resume
```

续训成功后接着运行尚未启动的组。若补 seed `2027`，先保存本轮结果，设 `groups=(gpt llama)`、`seed=2027` 并更新 `tag`，再执行正式训练。

## 4. 统一复评并判断结果

确认所有计划组的 `log.csv` 都以第 **11,450 步**的验证结果结束，各组目录都有 `ckpt_last.pt`。每种语料使用与 s10m 复评相同设置的固定验证窗口，共约 **0.82M 验证 token**。

```bash
runs=()
ckpts=()
for group in "${groups[@]}"; do
    run="runs/s100m_arch_${group}_seed${seed}_${tag}"
    runs+=("$run")
    ckpts+=("$run/ckpt_last.pt")
done
out="docs/results/architecture_s100m_seed${seed}_${tag}"

python src/plot_compare.py --runs "${runs[@]}" --skip_scaling --out "$out" &&
python src/evaluate.py loss --ckpts "${ckpts[@]}" \
    --n_batches 100 --batch_size 16 --out "$out/ckpt_eval.md" &&
python src/eval_prompts.py --runs "${runs[@]}" \
    --grid architecture --out "$out/samples.jsonl"
```

先看 `ckpt_eval.md` 里同 seed 相对 GPT 的加权验证 loss 差值，再看 SmolLM 和 TinyStories 各自的差值。`val_overlay_tokens.png` 用于比较相同 token 预算下的验证 loss，`val_overlay_time.png` 用于比较相同有效训练时间下的验证 loss。单 seed 的小幅差距用配对复跑确认。如果要和 s10m 对照相近 token 预算下的收益，可另外复评 s100m 的 `ckpt_tok300M.pt`，并在报告中注明两档总训练预算和学习率调度不同。

## 5. 下载结果

先下载整个 `docs/results/architecture_s100m_seed<seed>_<tag>/`，再下载各组 `runs/<run 名>/` 下的 `log.csv`、`config.yaml` 和 `meta.json`。若后续在本地复评，再下载各组的 `ckpt_last.pt`，以及 `data/processed/` 下的 `smollm_val.bin`、`tinystories_val.bin`、`meta.json` 和 `tokenizer.json`，保留目录结构。

## 6. 重跑已完成批次的固定窗口复评

在仓库根目录执行。优先使用原训练机的 CUDA 和 BF16 环境复现报告数值。命令将新表写入 `ckpt_eval_reproduced.md`，保留原表。

```bash
conda activate tiny-llm
out=docs/results/architecture_s100m_seed1337_20261202_180821
python -u src/evaluate.py loss \
    --ckpts runs/s100m_arch_{gpt,rope,swiglu,llama}_seed1337_20261202_180821/ckpt_last.pt \
    --n_batches 100 --batch_size 16 --out "$out/ckpt_eval_reproduced.md"
```

核对四组的训练量均为 `1501M`，三列 loss 与原表保留到三位小数的值一致。此次云端重跑结果已保存。[原始复评表](../results/architecture_s100m_seed1337_20261202_180821/ckpt_eval.md) · [云端重跑表](../results/architecture_s100m_seed1337_20261202_180821/ckpt_eval_reproduced.md)
