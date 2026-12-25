"""CH16: implementing the modern transformer architecture from the CH04 configuration."""
from __future__ import annotations

import torch
from torch import nn

from .attention import _LOW_DTYPES, _require_finite, _require_mask, _require_tensor, _without_autocast
from .classical_decoder import (
    ClassicalDecoderLM, _check_dtype_device, _check_seed, _derive_seed,
    _mask_positions, _normal_weight,
)
from .embedding import TokenEmbedding
from .gqa_attention import GQACausalAttention
from .model_budget import parameter_counts
from .model_config import ModelConfig
from .rmsnorm import RMSNorm
from .swiglu import SwiGLUFeedForward
from .tokenizer import ByteBPETokenizer


class ModernDecoderBlock(nn.Module):
    """Pre-RMSNorm + RoPE/GQA + SwiGLU without biases, [B,T,d] -> [B,T,d]."""

    def __init__(
        self, config: ModelConfig, *, seed: int = 2026,
        base: float = 10000.0, eps: float = 1e-5,
        dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig")
        _check_seed(seed)
        target = _check_dtype_device(dtype, device)
        self.config = config
        d = config.d_model
        self.embedding_dim = d
        self.norm1 = RMSNorm(d, eps=eps, dtype=dtype, device=target)
        self.attention = GQACausalAttention(
            d, config.n_q_heads, config.n_kv_heads, config.context_length,
            base=base, seed=seed, dtype=dtype, device=target,
        )
        self.norm2 = RMSNorm(d, eps=eps, dtype=dtype, device=target)
        self.ffn = SwiGLUFeedForward(
            d, config.ffn_hidden_dim, bias=False, seed=_derive_seed(seed, 1),
            dtype=dtype, device=target,
        )

    def forward(self, x: torch.Tensor, *, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        _require_tensor(x, "x")
        b, t, d = x.shape
        if d != self.embedding_dim:
            raise ValueError("x last dimension must equal d_model")
        if t > self.config.context_length:
            raise ValueError("sequence length exceeds context_length")
        _require_mask(valid_mask, (b, t), x.device, "valid_mask")
        x = _mask_positions(x, valid_mask)
        with _without_autocast(x.device):
            # the first path: normalization, then causal attention, then adding the residual.
            a, _ = self.attention(self.norm1(x), valid_mask=valid_mask)
            x = x + a
            _require_finite(x, "attention residual")
            x = _mask_positions(x, valid_mask)
            # the second path: a position-wise feed-forward network without biases.
            x = x + self.ffn(self.norm2(x), valid_mask=valid_mask)
            _require_finite(x, "FFN residual")
        return _mask_positions(x, valid_mask)


class ModernDecoderLM(nn.Module):
    """Modern decoder assembled directly, without creating the classical model.

    Tied mode registers only the embedding parameter, used for both paths.
    PAD inputs are masked but the row can receive output-path gradients.
    For frozen configs, the caller checks tokenizer bytes with load_model_config.
    Design-only configs permit synthetic-ID shape tests.
    """

    def __init__(
        self, config: ModelConfig, *, seed: int = 2026,
        base: float = 10000.0, eps: float = 1e-5,
        dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if not isinstance(config, ModelConfig):
            raise TypeError("config must be a ModelConfig")
        _check_seed(seed)
        target = _check_dtype_device(dtype, device)
        self.config = config
        self.pad_id = ByteBPETokenizer.PAD_ID
        d, v = config.d_model, config.vocab_size
        self.token_embedding = TokenEmbedding(
            v, d, pad_id=self.pad_id, seed=seed, dtype=dtype, device=target,
        )
        if config.tie_embeddings:
            # registering the embedding is enough, and we do not repeat the weight key in state_dict.
            self.register_parameter("output_weight", None)
        else:
            self.output_weight = _normal_weight(
                (v, d), seed=_derive_seed(seed, 2), dtype=dtype, device=target,
            )
        self.blocks = nn.ModuleList([
            ModernDecoderBlock(
                config, seed=_derive_seed(seed, 3 + 2*i), base=base, eps=eps,
                dtype=dtype, device=target,
            )
            for i in range(config.n_layers)
        ])
        self.final_norm = RMSNorm(d, eps=eps, dtype=dtype, device=target)
        self.base = self.blocks[0].attention.rope.base
        self.eps = self.final_norm.eps

    @property
    def lm_head_weight(self) -> nn.Parameter:
        """Returns the parameter itself when tied, not a copy of it."""
        if self.config.tie_embeddings:
            return self.token_embedding.weight
        return self.output_weight

    @property
    def expected_parameter_count(self) -> int:
        return parameter_counts(self.config)["total"]

    def forward(
        self, input_ids: torch.Tensor, *, valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integer tokens [B,T] -> logits:[B,T,V], without a final softmax."""
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long")
        if input_ids.layout != torch.strided or input_ids.device.type == "meta":
            raise ValueError("input_ids must be a materialized dense strided tensor")
        if input_ids.ndim != 2 or input_ids.numel() == 0:
            raise ValueError("input_ids must have a nonempty shape [B,T]")
        b, t = input_ids.shape
        if t > self.config.context_length:
            raise ValueError("sequence length exceeds context_length")
        if input_ids.device != self.token_embedding.weight.device:
            raise ValueError("input_ids and model must be on the same device")
        _require_mask(valid_mask, (b, t), input_ids.device, "valid_mask")
        inferred = input_ids.ne(self.pad_id)
        if valid_mask is None:
            valid_mask = inferred
        elif not torch.equal(valid_mask, inferred):
            raise ValueError("valid_mask must equal input_ids != pad_id")

        with _without_autocast(input_ids.device):
            # we mask the PAD position, not the PAD class in the language head for valid positions.
            _require_finite(self.token_embedding.weight, "token embedding weight")
            x = self.token_embedding(input_ids)
            for block in self.blocks:
                x = block(x, valid_mask=valid_mask)
            x = _mask_positions(self.final_norm(x), valid_mask)
            weight = self.lm_head_weight
            ClassicalDecoderLM._check_weight(
                weight, (self.config.vocab_size, self.config.d_model), x, "lm head weight",
            )
            work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
            logits = x.to(work_dtype) @ weight.to(work_dtype).T
            _require_finite(logits, "LM head output")
            logits = logits.to(x.dtype)
            _require_finite(logits, "returned logits")
        return _mask_positions(logits, valid_mask)
