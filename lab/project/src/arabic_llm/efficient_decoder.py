"""CH17: switching the attention path in the CH16 model without changing the weights."""
from __future__ import annotations

import torch
from torch import nn

from .attention import QKVProjection, _LOW_DTYPES, _require_finite, _require_mask, _without_autocast
from .efficient_attention import (
    _check_backend, _check_block_size, efficient_grouped_causal_attention,
)
from .gqa_attention import GQACausalAttention
from .model_config import ModelConfig
from .modern_decoder import ModernDecoderLM


class EfficientGQACausalAttention(nn.Module):
    """We keep the same CH16 projections and RoPE and replace the context computation.

    The source is the CH16 unit that the constructor passes; we do not register the source itself or build
    second copies of its weights. We return (output, None) instead of allocating the weights matrix.
    """
    def __init__(
        self, source: GQACausalAttention, *, backend: str = "sdpa_auto",
        block_size: int = 64,
    ) -> None:
        super().__init__()
        if not isinstance(source, GQACausalAttention):
            raise TypeError("source must be GQACausalAttention")
        _check_backend(backend)
        _check_block_size(block_size)
        self.embedding_dim = source.embedding_dim
        self.num_heads = source.num_heads
        self.num_kv_heads = source.num_kv_heads
        self.head_dim = source.head_dim
        self.group_size = source.group_size
        # the names are fixed so that strict load_state_dict from CH16 accepts them.
        self.qkv = source.qkv
        self.rope = source.rope
        self.out_weight = source.out_weight
        self.backend = backend
        self.block_size = block_size
        self.train(source.training)

    def forward(
        self, x: torch.Tensor, *, valid_mask: torch.Tensor | None = None,
        offset: int = 0,
    ) -> tuple[torch.Tensor, None]:
        q, k, v = self.qkv(x)
        b, t, d = x.shape
        _require_mask(valid_mask, (b, t), x.device, "valid_mask")

        def split(z: torch.Tensor, heads: int) -> torch.Tensor:
            return z.reshape(b, t, heads, self.head_dim).transpose(1, 2)

        q_rot = self.rope(split(q, self.num_heads), offset=offset)
        k_rot = self.rope(split(k, self.num_kv_heads), offset=offset)
        context = efficient_grouped_causal_attention(
            q_rot, k_rot, split(v, self.num_kv_heads), valid_mask=valid_mask,
            backend=self.backend, block_size=self.block_size,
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
        return out, None


class EfficientDecoderLM(ModernDecoderLM):
    """An extension of CH16 with the same language function and initialization; only the way the context is computed differs.

    Each block receives the attention output and does not need the weights. backend is specific to the implementation and
    is not added to ModelConfig or state_dict. There is no new parameter or KV memory.
    """
    def __init__(
        self, config: ModelConfig, *, backend: str = "sdpa_auto",
        block_size: int = 64, seed: int = 2026, base: float = 10000.0,
        eps: float = 1e-5, dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        _check_backend(backend)
        _check_block_size(block_size)
        super().__init__(config, seed=seed, base=base, eps=eps, dtype=dtype, device=device)
        for block in self.blocks:
            block.attention = EfficientGQACausalAttention(
                block.attention, backend=backend, block_size=block_size,
            )

    @property
    def backend(self) -> str:
        """The requested path, not the name of the kernel PyTorch chose."""
        return self.blocks[0].attention.backend

    def set_attention_backend(self, backend: str, *, block_size: int | None = None) -> None:
        """An explicit switch for all the layers; the parameters and their state do not change."""
        _check_backend(backend)
        if block_size is not None:
            _check_block_size(block_size)
        for block in self.blocks:
            block.attention.backend = backend
            if block_size is not None:
                block.attention.block_size = block_size
