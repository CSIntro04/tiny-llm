"""手写 GPT / Llama 式 Decoder-only Transformer。

结构：token embedding + 可学习位置编码 → L 个 Pre-LN Block（因果自注意力 + MLP）
      → 最后的 LayerNorm → lm_head（与 token embedding 共享权重）→ logits。

记号：B = batch 大小，T = 序列长度，C = n_embd，nh = n_head，hs = C // nh，V = vocab_size。

推理时用 `GPT.forward_cached` 复用每层已经算过的 k/v（KV cache），训练仍然走 `GPT.forward`。

运行 `python src/model.py` 打印四档预设的参数量和资源粗估。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 512  # 最大上下文长度 T
    n_layer: int = 6  # L：Block 层数
    n_head: int = 6  # nh：注意力头数
    n_embd: int = 384  # C：隐藏维度；每个头的维度 hs = C // nh
    dropout: float = 0.0
    bias: bool = True  # Linear 和 LayerNorm 是否带 bias
    grad_ckpt: bool = False  # 梯度检查点（显存不够时开）
    manual_attn: bool = False  # True：手写注意力（教学/对比）；False：用 SDPA
    rope: bool = False  # 用旋转位置编码替换可学习位置嵌入
    swiglu: bool = False  # 用门控前馈替换 GELU 前馈
    rmsnorm: bool = False  # 用均方根归一化替换 LayerNorm


# 四档模型规模（词表、上下文长度用 GPTConfig 的默认值）
MODEL_PRESETS: dict[str, dict] = {
    "debug": dict(n_layer=4, n_embd=256, n_head=4),
    "s10m": dict(n_layer=6, n_embd=384, n_head=6),
    "s50m": dict(n_layer=10, n_embd=640, n_head=10),
    "s100m": dict(n_layer=14, n_embd=768, n_head=12),
}


class CausalSelfAttention(nn.Module):
    """多头因果自注意力：(B, T, C) -> (B, T, C)。"""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd 必须能被 n_head 整除"
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        self.manual_attn = cfg.manual_attn
        # 一个 Linear 同时算出 q、k、v，比三个 Linear 更快（一次大矩阵乘法）
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        # 多头结果拼接后再做一次线性变换，混合各个头的信息
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # 因果掩码：下三角为 1。register_buffer 让它跟着 .to(device) 走，但不是可训练参数；
        # persistent=False：不存进 state_dict（它可以随时重建，没必要占 checkpoint）
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size),
                             persistent=False)
        self.rope = cfg.rope
        if self.rope:
            hs = cfg.n_embd // cfg.n_head
            if hs % 2:
                raise ValueError("RoPE 要求每个注意力头的维度为偶数")
            inv_freq = 10_000.0 ** (-torch.arange(0, hs, 2, dtype=torch.float32) / hs)
            angles = torch.arange(cfg.block_size, dtype=torch.float32)[:, None] * inv_freq
            self.register_buffer("rope_cos", angles.cos(), persistent=False)
            self.register_buffer("rope_sin", angles.sin(), persistent=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, C) -> (B, nh, T, hs)：把 nh 移到前面，后面的矩阵乘法对每个头独立进行。"""
        B, T, C = x.shape
        return x.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # (B, nh, T, hs) 的相邻维度两两旋转，(T, hs/2) 的角度沿 batch 和头广播。
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)

    def _project_qkv(
        self, x: torch.Tensor, past_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = self.c_attn(x).split(self.n_embd, dim=-1)  # (B, T, 3C) -> 3 个 (B, T, C)
        q, k, v = self._split_heads(q), self._split_heads(k), self._split_heads(v)
        if self.rope:
            positions = slice(past_len, past_len + x.size(1))
            cos = self.rope_cos[positions].to(q.dtype)
            sin = self.rope_sin[positions].to(q.dtype)
            q, k = self._rotate(q, cos, sin), self._rotate(k, cos, sin)
        return q, k, v

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                past_len: int) -> torch.Tensor:
        """q: (B, nh, T, hs)，k/v: (B, nh, past_len+T, hs) -> (B, nh, T, hs)。"""
        _, nh, T, hs = q.shape

        if self.manual_attn:
            # 打分：(B, nh, T, hs) @ (B, nh, hs, past+T) -> (B, nh, T, past+T)
            # 除以 sqrt(hs)：点积的方差随 hs 增大，不缩放会让 softmax 过尖、梯度消失
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
            # 因果掩码按 query 的绝对位置切片：位置 past_len+i 只能看 key 列 0..past_len+i
            att = att.masked_fill(
                ~self.mask[:, :, past_len:past_len + T, :past_len + T], float("-inf")
            )
            att = F.softmax(att, dim=-1)  # 每行变成和为 1 的权重
            att = self.attn_dropout(att)
            return att @ v  # (B, nh, T, past+T) @ (B, nh, past+T, hs)

        dropout_p = self.dropout if self.training else 0.0
        if past_len == 0:
            # prefill / 普通前向：query 和 key 长度相同，可以直接用因果模式
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=dropout_p
            )
        if T == 1:
            # 标准 decode：cache 里全是过去，没有未来 key，不需要掩码
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=False, dropout_p=dropout_p
            )
        # 带 cache 一次输入多个 token：SDPA 的 is_causal 从左上角对齐会错位，
        # 所以显式传切片后的布尔掩码（True = 参与注意力）
        causal = self.mask[0, 0, past_len:past_len + T, :past_len + T]
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=causal, is_causal=False, dropout_p=dropout_p
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self._project_qkv(x, past_len=0)
        y = self._attend(q, k, v, past_len=0)
        # 合并多头：(B, nh, T, hs) -> (B, T, nh, hs) -> (B, T, C)
        # transpose 后内存不连续，view 之前必须 contiguous()
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))

    def forward_cached(self, x: torch.Tensor,
                       past_kv: tuple[torch.Tensor, torch.Tensor] | None = None
                       ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """带 KV cache 的注意力：x 是新 token，past_kv 是之前算过的 (k, v)。

        past_kv=None 表示 prefill；返回 (y, (k_all, v_all))，k/v 形状 (B, nh, past+T, hs)。
        训练仍然走 forward()，这个接口只用于推理。
        """
        B, T, C = x.shape
        past_len = 0 if past_kv is None else past_kv[0].size(2)
        # 只旋转新 Q/K，缓存里的 K 已经带有各自的位置。
        q, k, v = self._project_qkv(x, past_len)
        if past_kv is not None:
            k_all = torch.cat([past_kv[0], k], dim=2)  # (B, nh, past+T, hs)
            v_all = torch.cat([past_kv[1], v], dim=2)
        else:
            k_all, v_all = k, v

        y = self._attend(q, k_all, v_all, past_len)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y)), (k_all, v_all)


class MLP(nn.Module):
    """逐位置的前馈网络：C -> 4C -> GELU -> C。"""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        # 三张矩阵用约 8C/3 的中间宽度（向上取 64 的倍数），权重数接近原 MLP。
        hidden = math.ceil((8 * cfg.n_embd / 3) / 64) * 64
        self.c_gate = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.c_up = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, C) -> 两个 (B, T, hidden)，门控相乘后投影回 C。
        return self.dropout(self.c_proj(F.silu(self.c_gate(x)) * self.c_up(x)))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, bias: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        # 单项消融保留平移参数，用相同的 bias 开关独立控制它。
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 只按最后一维的均方根缩放，不减均值；统计量用 FP32 计算。
        x_fp32 = x.float()
        y = (x_fp32 * torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + 1e-5)).to(x.dtype)
        y = y * self.weight.to(x.dtype)
        return y if self.bias is None else y + self.bias.to(x.dtype)


class Block(nn.Module):
    """一个 Transformer 层（Pre-LN）：注意力负责位置间交换信息，MLP 负责每个位置上的非线性变换。"""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        norm = RMSNorm if cfg.rmsnorm else nn.LayerNorm
        self.ln_1 = norm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = norm(cfg.n_embd, bias=cfg.bias)
        self.mlp = SwiGLU(cfg) if cfg.swiglu else MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 残差连接：子层只学"增量"，梯度可沿 x 这条恒等路径直接传回浅层
        # Pre-LN：LayerNorm 放在子层之前，深层训练更稳定
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

    def forward_cached(self, x: torch.Tensor,
                       past_kv: tuple[torch.Tensor, torch.Tensor] | None = None
                       ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """缓存版 Block：只对当前 x（通常是 1 个新 token）做 MLP，并把新的 k/v 返回。"""
        a, present = self.attn.forward_cached(self.ln_1(x), past_kv)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # token id -> 向量
        # 可学习的绝对位置编码：注意力本身不区分顺序，必须显式告诉模型"第几个位置"
        self.wpe = None if cfg.rope else nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        norm = RMSNorm if cfg.rmsnorm else nn.LayerNorm
        self.ln_f = norm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # 权重共享：输出层"向量 -> 每个 token 的打分"与输入"id -> 向量"用同一张表，省 V×C 个参数
        self.lm_head.weight = self.wte.weight

        # 初始化：先 tie 再初始化，两者指向同一个 Parameter，不会被拆开
        self.apply(self._init_weights)
        # 残差分支的输出投影缩小初始幅度：残差流上叠加了 2L 个分支（每层 attn + mlp），
        # 不缩小的话深层模型初始输出方差会随层数增大
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _embed(self, idx: torch.Tensor, offset: int = 0) -> torch.Tensor:
        x = self.wte(idx)  # (B, T, C)
        if self.wpe is not None:
            pos = torch.arange(offset, offset + idx.size(1), device=idx.device)
            x = x + self.wpe(pos)  # (T, C) 沿 batch 广播
        return self.drop(x)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx: (B, T) token id。有 targets 时返回 (logits (B,T,V), loss)；否则 (logits (B,1,V), None)。"""
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"序列长度 {T} 超过 block_size {self.cfg.block_size}"
        x = self._embed(idx)
        for block in self.blocks:
            if self.cfg.grad_ckpt and self.training:
                # 梯度检查点：前向不保存块内激活，反向时重算一遍，用计算换显存
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)  # (B, T, V)
            # cross entropy = 正确 token 的 -log p 的平均；最小化它 = 最大化训练数据似然
            # 展平成 (B*T, V) 和 (B*T,)，每个位置都是一道"预测下一个 token"的分类题
            # targets 可能是切片得到的非连续张量（如 data[:, 1:]），用 reshape 而不是 view
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
            return logits, loss
        # 推理时只需要最后一个位置的预测，省掉 T-1 个位置的 lm_head 计算
        logits = self.lm_head(x[:, [-1], :])  # (B, 1, V)；用 [-1] 保留 T 维
        return logits, None

    def forward_cached(
        self, idx: torch.Tensor,
        caches: list[tuple[torch.Tensor, torch.Tensor] | None],
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """带 KV cache 的推理前向：idx 是本次新输入的 token，返回 (logits, new_caches)。

        caches 长度等于 n_layer，每项是 None（该层还没有缓存）或 (k, v)。
        首轮 prefill 传 [None] * n_layer；之后每次只传 1 个新 token 和上一轮的 cache。
        cache 里的 k/v 形状是 (B, nh, past_len, hs)，位置编码从 past_len 开始。
        """
        B, T = idx.shape
        assert T >= 1, "带 KV cache 的前向至少需要 1 个 token"
        assert len(caches) == len(self.blocks), "caches 长度必须等于层数"
        past_len = 0 if caches[0] is None else caches[0][0].size(2)
        assert past_len + T <= self.cfg.block_size, (
            f"位置 {past_len + T} 超过 block_size {self.cfg.block_size}"
        )
        x = self._embed(idx, past_len)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for block, past_kv in zip(self.blocks, caches):
            x, present = block.forward_cached(x, past_kv)
            new_caches.append(present)
        x = self.ln_f(x)
        # 生成只需要最后一个位置的预测，(B, 1, V)
        logits = self.lm_head(x[:, [-1], :])
        return logits, new_caches

    def num_params(self, non_embedding: bool = True) -> int:
        """参数量。parameters() 会对共享的 lm_head/wte 去重，只算一次。
        non_embedding=True 时减去 wte 和 wpe。"""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel()
            if self.wpe is not None:
                n -= self.wpe.weight.numel()
        return n

    def configure_optimizers(
        self, weight_decay: float, lr: float, betas: tuple[float, float]
    ) -> torch.optim.AdamW:
        """二维及以上的权重（Linear、Embedding）做 weight decay；bias 和 LayerNorm 参数不做。
        衰减 bias/LayerNorm 没有正则化意义，反而会限制它们的缩放/平移能力。"""
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        print(f"decay 参数 {sum(p.numel() for p in decay):,}，"
              f"不 decay 参数 {sum(p.numel() for p in no_decay):,}")
        use_fused = next(self.parameters()).is_cuda  # fused 内核把多个张量的更新合并，CUDA 上更快
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=use_fused)


def param_breakdown(model: GPT) -> dict[str, int]:
    """按组件统计参数量。lm_head 与 wte 共享，named_parameters() 只列出一次（记在 wte 下）。
    "每层"几项是单个 Block 的数，乘以 n_layer 才是全部层。"""
    groups = {"wte": 0, "wpe": 0, "每层 attn": 0, "每层 mlp": 0, "每层 LN": 0, "ln_f": 0}
    for name, p in model.named_parameters():
        if name.startswith("blocks."):
            if not name.startswith("blocks.0."):
                continue  # 每层结构相同，只统计第 0 层
            part = name.split(".")[2]  # attn / mlp / ln_1 / ln_2
            key = {"attn": "每层 attn", "mlp": "每层 mlp"}.get(part, "每层 LN")
        else:
            key = name.split(".")[0]
        groups[key] += p.numel()
    return groups


def _report() -> None:
    """打印四档预设的参数量（含按组件拆分），以及按 docs/design/00-roadmap.md 的方法粗估的显存和计算量。"""
    print(f"{'名称':<6} {'层/维/头':<10} {'非emb(M)':>9} {'总参数(M)':>10} "
          f"{'权重+优化器(GB)':>15} {'FLOPs/token(M)':>15}")
    rows = {}
    for name, preset in MODEL_PRESETS.items():
        cfg = GPTConfig(**preset)
        with torch.device("meta"):  # meta 设备只记录形状不分配内存，构建 s100m 也是瞬间完成
            model = GPT(cfg)
        n_total = model.num_params(non_embedding=False)
        n_non_emb = model.num_params(non_embedding=True)
        rows[name] = (cfg, param_breakdown(model), n_total)
        # fp32 参数 4 + 梯度 4 + AdamW 两个状态 8 = 16 字节/参数（不含激活）
        state_gb = 16 * n_total / 1e9
        # 每 token 训练 FLOPs ≈ 6N（前向 2N + 反向 4N）+ 注意力的 12·L·T·C
        flops = 6 * n_total + 12 * cfg.n_layer * cfg.block_size * cfg.n_embd
        arch = f"{cfg.n_layer}/{cfg.n_embd}/{cfg.n_head}"
        print(f"{name:<8} {arch:<12} {n_non_emb / 1e6:>9.2f} {n_total / 1e6:>10.2f} "
              f"{state_gb:>15.2f} {flops / 1e6:>15.0f}")

    # 公式：每层 attn = c_attn(3C²+3C) + c_proj(C²+C) = 4C²+4C
    #       每层 mlp  = c_fc(4C²+4C) + c_proj(4C²+C) = 8C²+5C
    #       每层 LN   = 2 个 LayerNorm × (weight C + bias C) = 4C      → 每层合计 12C²+13C
    print("\n按组件拆分（参数个数；lm_head 与 wte 共享，不重复计）")
    keys = list(next(iter(rows.values()))[1])
    print(f"{'组件':<10}" + "".join(f"{n:>14}" for n in rows))
    for k in keys:
        print(f"{k:<10}" + "".join(f"{b[k]:>14,}" for _, b, _ in rows.values()))
    per_layer = [sum(b[k] for k in keys if k.startswith("每层")) for _, b, _ in rows.values()]
    print(f"{'每层合计':<10}" + "".join(f"{v:>14,}" for v in per_layer))
    print(f"{'×层数':<10}" + "".join(f"{v * c.n_layer:>14,}"
                                    for v, (c, _, _) in zip(per_layer, rows.values())))
    print(f"{'总计':<10}" + "".join(f"{t:>14,}" for _, _, t in rows.values()))


if __name__ == "__main__":
    _report()
