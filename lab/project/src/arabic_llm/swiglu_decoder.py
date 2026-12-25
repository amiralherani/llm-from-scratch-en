"""CH15: RMSNorm + RoPE + GQA + SwiGLU with a close FFN budget."""
from __future__ import annotations

import torch

from .classical_decoder import ClassicalConfig, _check_positive_int, _derive_seed
from .gqa_decoder import GQADecoderLM
from .swiglu import SwiGLUFeedForward, matched_swiglu_hidden_dim


class SwiGLUDecoderLM(GQADecoderLM):
    """Replaces the FFN only; it does not change the reference CH10 configuration or load its old weights.

    The default is the SwiGLU width closest to the earlier FFN's parameter count (the biases stay).
    """
    def __init__(
        self, config: ClassicalConfig, *, swiglu_hidden_dim: int | None = None,
        num_kv_heads: int = 2, base: float = 10000.0, seed: int = 2026,
        dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu",
    ) -> None:
        if not isinstance(config, ClassicalConfig):
            raise TypeError("config must be a ClassicalConfig")
        if swiglu_hidden_dim is None:
            swiglu_hidden_dim = matched_swiglu_hidden_dim(config.embedding_dim, config.hidden_dim)
        else:
            _check_positive_int(swiglu_hidden_dim, "swiglu_hidden_dim")
        super().__init__(
            config, num_kv_heads=num_kv_heads, base=base, seed=seed,
            dtype=dtype, device=device,
        )
        self.swiglu_hidden_dim = swiglu_hidden_dim
        for i, block in enumerate(self.blocks):
            # the same earlier seed for the FFN; independent, successive up, gate and down draws.
            block.ffn = SwiGLUFeedForward(
                config.embedding_dim, swiglu_hidden_dim, bias=True,
                seed=_derive_seed(seed, 4 + 2 * i), dtype=dtype, device=device,
            )

    @property
    def expected_parameter_count(self) -> int:
        cfg = self.config
        d, f, h = cfg.embedding_dim, cfg.hidden_dim, self.swiglu_hidden_dim
        old = 2 * d * f + f + d
        new = 3 * d * h + 2 * h + d
        return super().expected_parameter_count + cfg.num_layers * (new - old)
