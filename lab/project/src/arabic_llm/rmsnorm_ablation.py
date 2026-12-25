"""CH12: a model for an exclusive comparison of normalization; not the final modern model."""
from __future__ import annotations

import torch

from .classical_decoder import ClassicalConfig, ClassicalDecoderLM
from .rmsnorm import RMSNorm


class RMSNormAblation(ClassicalDecoderLM):
    """Changes every LayerNorm place to RMSNorm and leaves the initialization of the other parameters as it is.

    The same ClassicalConfig, the same seeds and the same eps=1e-5; the absolute positions,
    causal attention, GELU, the other biases and the independent head are all as they were.
    The Chapter 11 checkpoint is not saved with this model: the old weight format
    and its contract are specific to LayerNorm, and the parameter names here differ.
    """

    def __init__(
        self, config: ClassicalConfig, *, seed: int = 2026,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(config, seed=seed, dtype=dtype, device=device)
        d = config.embedding_dim
        for block in self.blocks:
            block.norm1 = RMSNorm(d, eps=1e-5, dtype=dtype, device=device)
            block.norm2 = RMSNorm(d, eps=1e-5, dtype=dtype, device=device)
        self.final_norm = RMSNorm(d, eps=1e-5, dtype=dtype, device=device)

    @property
    def expected_parameter_count(self) -> int:
        """This model's budget, not the classical budget stored in config."""
        cfg = self.config
        return cfg.expected_parameter_count - (2 * cfg.num_layers + 1) * cfg.embedding_dim
