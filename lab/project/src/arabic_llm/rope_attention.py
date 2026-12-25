"""CH13: the same CH08 attention, but with Q and K rotated before computing the products."""
from __future__ import annotations

import torch

from .attention import (
    QKVProjection, _LOW_DTYPES, _require_finite, _require_mask, _without_autocast,
)
from .causal_attention import CausalMultiHeadAttention, causal_scaled_dot_product_attention
from .rope import RotaryEmbedding


class RoPECausalMultiHeadAttention(CausalMultiHeadAttention):
    """The same initialization; rotating Q/K only, not V.

    offset is a shared shift of the query and key sequence, not a KV-cache.
    """
    def __init__(
        self, embedding_dim: int, num_heads: int, max_context: int = 128, *,
        base: float = 10000.0, seed: int = 2026,
        dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(embedding_dim, num_heads, seed=seed, dtype=dtype, device=device)
        self.rope = RotaryEmbedding(self.head_dim, max_context, base=base)

    def forward(
        self, x: torch.Tensor, *, valid_mask: torch.Tensor | None = None, offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, v = self.qkv(x)
        b, t, d = x.shape
        _require_mask(valid_mask, (b, t), x.device, "valid_mask")

        def split(z: torch.Tensor) -> torch.Tensor:
            return z.reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2)

        q_rot = self.rope(split(q), offset=offset)
        k_rot = self.rope(split(k), offset=offset)
        context, weights = causal_scaled_dot_product_attention(
            q_rot, k_rot, split(v), valid_mask=valid_mask,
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
