"""CH14: grouped causal attention GQA with RoPE, without repeating the K/V heads."""
from __future__ import annotations

import math
import torch
from torch import nn

from .attention import (
    QKVProjection, _LOW_DTYPES, _require_finite, _require_mask,
    _require_tensor, _without_autocast,
)
from .causal_attention import _require_head_tensor
from .rope_attention import RoPECausalMultiHeadAttention


def grouped_causal_scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """q:[B,Hq,T,Dh], k:[B,Hkv,T,Dh], v:[B,Hkv,T,Dv].

    Query h uses the key and the value of group floor(h/G), G=Hq/Hkv.
    We do not repeat K/V: we merge the query's G and T into G*T before the product.
    Each query is normalized along the key axis T alone. Padding and the future are masked.
    We return context:[B,Hq,T,Dv] and weights:[B,Hq,T,T] in the original type.
    """
    for tensor, name in ((q, "q"), (k, "k"), (v, "v")):
        _require_head_tensor(tensor, name)
    b, hq, t, dh = q.shape
    bk, hkv, tk, dk = k.shape
    if bk != b or tk != t or dk != dh or v.shape[:3] != (b, hkv, t):
        raise ValueError("incompatible q, k, v shapes: expected [B,Hq,T,Dh], [B,Hkv,T,Dh], [B,Hkv,T,Dv]")
    if hq % hkv != 0:
        raise ValueError("query heads must be divisible by key/value heads")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise TypeError("q, k and v must have the same dtype")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k and v must be on the same device")
    _require_mask(valid_mask, (b, t), q.device, "valid_mask")

    g = hq // hkv
    dtype = q.dtype
    work_dtype = torch.float32 if dtype in _LOW_DTYPES else dtype
    with _without_autocast(q.device):
        # [B,Hkv,G*T,Dh] @ [B,Hkv,Dh,T] -> [B,Hkv,G*T,T].
        qw = q.to(work_dtype).reshape(b, hkv, g*t, dh)
        kw, vw = k.to(work_dtype), v.to(work_dtype)
        dots = qw @ kw.transpose(-2, -1)
        _require_finite(dots, "dot products")

        # we restore the query axis T before building the causal mask; we do not mix G and T in masking.
        scores = dots.reshape(b, hq, t, t) / math.sqrt(dh)
        _require_finite(scores, "attention scores")
        pos = torch.arange(t, device=q.device)
        keep = (pos[:, None] >= pos[None, :])[None, None, :, :]
        if valid_mask is not None:
            keep = keep & valid_mask[:, None, :, None] & valid_mask[:, None, None, :]

        masked = scores.masked_fill(~keep, float("-inf"))
        has_key = keep.any(dim=-1, keepdim=True)
        row_max = masked.amax(dim=-1, keepdim=True)
        row_max = torch.where(has_key, row_max, torch.zeros_like(row_max))
        shifted = masked - row_max
        _require_finite(shifted.masked_fill(~keep, 0.0), "shifted valid attention scores")
        numerators = torch.exp(shifted)
        denominator = numerators.sum(dim=-1, keepdim=True)
        _require_finite(denominator, "softmax denominator")
        denominator = torch.where(has_key, denominator, torch.ones_like(denominator))
        weights = numerators / denominator
        _require_finite(weights, "attention weights")

        # [B,Hkv,G*T,T] @ [B,Hkv,T,Dv] -> [B,Hkv,G*T,Dv].
        context = weights.reshape(b, hkv, g*t, t) @ vw
        context = context.reshape(b, hq, t, v.size(-1))
        _require_finite(context, "attention context")
        context, weights = context.to(dtype), weights.to(dtype)
        _require_finite(context, "returned attention context")
        _require_finite(weights, "returned attention weights")
    return context, weights


class _GroupedQKVProjection(nn.Module):
    """Full-width Q, and compressed K/V; we cut the first head of each group at initialization.

    Reusing the full CH13 initialization makes Q and the chosen K/V match
    the CH13 heads at the same seed, without sharing storage or restricting training.
    """

    def __init__(self, source: QKVProjection, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.embedding_dim = source.embedding_dim
        self.head_dim = self.embedding_dim // num_heads
        self.kv_dim = num_kv_heads * self.head_dim
        group_size = num_heads // num_kv_heads
        self.q_weight = nn.Parameter(source.q_weight.detach().clone())
        for name in ("k", "v"):
            full = getattr(source, f"{name}_weight").detach()
            # [Hkv,G,Dh,d] -> [Hkv,Dh,d] -> [Hkv*Dh,d].
            subset = full.reshape(
                num_kv_heads, group_size, self.head_dim, self.embedding_dim,
            )[:, 0].reshape(self.kv_dim, self.embedding_dim).clone()
            _require_finite(subset, f"{name}_weight initialization")
            self.register_parameter(f"{name}_weight", nn.Parameter(subset))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _require_tensor(x, "x")
        if x.size(-1) != self.embedding_dim:
            raise ValueError(f"x last dimension must equal embedding_dim={self.embedding_dim}")
        work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
        outputs = []
        with _without_autocast(x.device):
            x_work = x.to(work_dtype)
            for name, width in (("q", self.embedding_dim), ("k", self.kv_dim), ("v", self.kv_dim)):
                weight = getattr(self, f"{name}_weight")
                QKVProjection._check_parameter(weight, (width, self.embedding_dim), x, f"{name}_weight")
                y = x_work @ weight.to(work_dtype).T
                _require_finite(y, f"{name} projection matmul")
                y = y.to(x.dtype)
                _require_finite(y, f"{name} projection output")
                outputs.append(y)
        return outputs[0], outputs[1], outputs[2]


class GQACausalAttention(RoPECausalMultiHeadAttention):
    """RoPE on Q and the compressed K only, then GQA attention; Hkv=Hq is MHA, and Hkv=1 is MQA.

    The K/V initialization picks the first head of each adjacent group in the CH13 initialization.
    offset is a shared shift of the positions only, not a KV cache interface.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        num_kv_heads: int,
        max_context: int = 128,
        *,
        base: float = 10000.0,
        seed: int = 2026,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        if type(num_heads) is not int or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer")
        if type(num_kv_heads) is not int or num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be a positive integer")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        super().__init__(embedding_dim, num_heads, max_context, base=base, seed=seed, dtype=dtype, device=device)
        self.num_kv_heads = num_kv_heads
        self.group_size = num_heads // num_kv_heads
        # the temporary full-width QKV units are replaced, and no hidden parameters remain.
        self.qkv = _GroupedQKVProjection(self.qkv, num_heads, num_kv_heads)

    def forward(
        self, x: torch.Tensor, *, valid_mask: torch.Tensor | None = None, offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, v = self.qkv(x)
        b, t, d = x.shape
        _require_mask(valid_mask, (b, t), x.device, "valid_mask")

        def split(z: torch.Tensor, heads: int) -> torch.Tensor:
            return z.reshape(b, t, heads, self.head_dim).transpose(1, 2)

        q_rot = self.rope(split(q, self.num_heads), offset=offset)
        k_rot = self.rope(split(k, self.num_kv_heads), offset=offset)
        context, weights = grouped_causal_scaled_dot_product_attention(
            q_rot, k_rot, split(v, self.num_kv_heads), valid_mask=valid_mask,
        )
        merged = context.transpose(1, 2).reshape(b, t, d)
        QKVProjection._check_parameter(self.out_weight, (d, d), x, "out_weight")
        work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
        with _without_autocast(x.device):
            out = merged.to(work_dtype) @ self.out_weight.to(work_dtype).T
            _require_finite(out, "output projection matmul")
            out = out.to(x.dtype)
            _require_finite(out, "returned output projection")
        if valid_mask is not None:
            out = out.masked_fill(~valid_mask[:, :, None], 0.0)
        return out, weights
