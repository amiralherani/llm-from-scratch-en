"""CH13: replacing the absolute position table with RoPE in the CH12 branch."""
from __future__ import annotations

import torch

from .attention import _LOW_DTYPES, _require_finite, _require_mask, _without_autocast
from .classical_decoder import ClassicalConfig, _derive_seed, _mask_positions
from .rmsnorm_ablation import RMSNormAblation
from .rope_attention import RoPECausalMultiHeadAttention


class RoPEDecoderLM(RMSNormAblation):
    """RMSNorm + RoPE + MHA; GELU and an independent head as in CH12.

    No absolute position table and no KV-cache. The positions start from zero in each pass.
    It does not use the classical CH11 weight-saving contract.
    """
    def __init__(
        self, config: ClassicalConfig, *, base: float = 10000.0, seed: int = 2026,
        dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(config, seed=seed, dtype=dtype, device=device)
        del self.position_weight
        for i, block in enumerate(self.blocks):
            # the same seed used in CH10 for each block: the shared weights are identical.
            block.attention = RoPECausalMultiHeadAttention(
                config.embedding_dim, config.num_heads, config.max_context,
                base=base, seed=_derive_seed(seed, 3 + 2*i), dtype=dtype, device=device,
            )

    @property
    def expected_parameter_count(self) -> int:
        return super().expected_parameter_count - self.config.max_context*self.config.embedding_dim

    def forward(
        self, input_ids: torch.Tensor, *, valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # the same checks as CH10; the only architectural difference is dropping the addition of the position table.
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("input_ids must be a torch.Tensor")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids must have dtype torch.long")
        if input_ids.layout != torch.strided or input_ids.device.type == "meta":
            raise ValueError("input_ids must be a materialized dense strided tensor")
        if input_ids.ndim != 2 or input_ids.numel() == 0:
            raise ValueError("input_ids must be nonempty with shape [B,T]")
        b, t = input_ids.shape
        if t > self.config.max_context:
            raise ValueError("sequence length exceeds max_context")
        if input_ids.device != self.token_embedding.weight.device:
            raise ValueError("input_ids and model must be on the same device")
        _require_mask(valid_mask, (b, t), input_ids.device, "valid_mask")
        inferred_mask = input_ids.ne(self.config.pad_id)
        if valid_mask is None:
            valid_mask = inferred_mask
        elif not torch.equal(valid_mask, inferred_mask):
            raise ValueError("valid_mask must equal input_ids != pad_id")

        with _without_autocast(input_ids.device):
            x = _mask_positions(self.token_embedding(input_ids), valid_mask)
            for block in self.blocks:
                x = block(x, valid_mask=valid_mask)
            x = _mask_positions(self.final_norm(x), valid_mask)
            self._check_weight(
                self.lm_head_weight, (self.config.vocab_size, self.config.embedding_dim),
                x, "lm_head_weight",
            )
            work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
            logits = x.to(work_dtype) @ self.lm_head_weight.to(work_dtype).T
            _require_finite(logits, "LM head output")
            logits = logits.to(x.dtype)
            _require_finite(logits, "returned logits")
            return _mask_positions(logits, valid_mask)
