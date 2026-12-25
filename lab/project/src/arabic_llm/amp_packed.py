"""CH20: a selective AMP path for the existing packed model, with no new parameters.

CH18 disables autocast inside forward on purpose. So here we declare the places of the
low-precision projections; we return the output to FP32 before RoPE, attention, normalization, the gated product
and the residual sums. The original FP32 weights stay the only source of the gradient and the update.
This is a functional teaching path; it does not call the whole block's forward and claims no speed-up.
"""
from __future__ import annotations

import torch

from .attention import QKVProjection, _without_autocast
from .classical_decoder import _mask_positions
from .classical_training import masked_next_token_nll
from .packed_data import PackedBatch, validate_packed_batch
from .packed_decoder import (
    PackedDecoderLM, _validate_layout, _logical_keep, _safe_keep, _context,
    rotate_packed_positions,
)
from .precision import PrecisionPolicy


def _finite(x: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.isfinite(x).all().item():
        raise FloatingPointError(f"{name} contains nonfinite values")
    return x


def _project(x: torch.Tensor, weight: torch.Tensor, out_features: int,
             policy: PrecisionPolicy, name: str) -> torch.Tensor:
    """[B,T,I] @ [O,I].T -> [B,T,O] in the given low-precision type."""
    QKVProjection._check_parameter(weight, (out_features, x.shape[-1]), x, name)
    # autocast only lowers the temporary multiplication operands; no model.half() and no detach.
    with policy.autocast(x.device):
        y = x @ weight.T
    if y.dtype != policy.autocast_dtype:
        raise RuntimeError(f"{name}: requested autocast dtype was not used")
    return _finite(y, name)


def mixed_packed_logits(model: PackedDecoderLM, batch: PackedBatch,
                        policy: PrecisionPolicy) -> torch.Tensor:
    """A real AMP output [B,T,V] from the same model; FP32/FP64 go back to CH18."""
    if not isinstance(model, PackedDecoderLM) or not isinstance(policy, PrecisionPolicy):
        raise TypeError("expected PackedDecoderLM and PrecisionPolicy")
    device = policy.validate_parameters(tuple(model.parameters()))
    if torch.is_autocast_enabled(device.type):
        raise RuntimeError("use the explicit CH20 precision policy, no ambient autocast")
    validate_packed_batch(batch, max_context=model.config.context_length)
    if batch.vocab_size != model.config.vocab_size or batch.input_ids.device != device:
        raise ValueError("batch vocabulary/device does not match model")
    if policy.autocast_dtype is None:
        return model.forward_batch(batch)

    valid, positions = _validate_layout(batch.segment_ids, batch.valid_mask, batch.position_ids)
    if not torch.equal(valid, batch.input_ids.ne(model.pad_id)):
        raise ValueError("padding of segment and token IDs disagrees")
    keep = _safe_keep(_logical_keep(batch.segment_ids, valid), valid)
    b, t = batch.input_ids.shape
    d = model.config.d_model

    # we keep every non-linear and sensitive operation in FP32, and we do not hide a projection overflow.
    with _without_autocast(device):
        x = _finite(model.token_embedding(batch.input_ids), "embedding")
        for block in model.blocks:
            x = _mask_positions(x, valid)
            n = block.norm1(x)                             # [B,T,d], FP32
            attn = block.attention
            kv_width = attn.num_kv_heads * attn.head_dim
            q = _project(n, attn.qkv.q_weight, d, policy, "query").float()
            k = _project(n, attn.qkv.k_weight, kv_width, policy, "key").float()
            v = _project(n, attn.qkv.v_weight, kv_width, policy, "value").float()

            def split(z, heads):
                return z.reshape(b, t, heads, attn.head_dim).transpose(1, 2)

            q = rotate_packed_positions(attn.rope, split(q, attn.num_heads), positions)
            k = rotate_packed_positions(attn.rope, split(k, attn.num_kv_heads), positions)
            # the same isolation as CH18; FP32 in SDPA, including softmax.
            ctx = _context(q, k, split(v, attn.num_kv_heads), safe_keep=keep,
                           valid=valid, backend=attn.backend)
            merged = ctx.transpose(1, 2).reshape(b, t, d)
            a = _project(merged, attn.out_weight, d, policy, "attention output").float()
            x = _mask_positions(_finite(x + a, "attention residual"), valid)

            n = block.norm2(x)
            ffn = block.ffn
            if ffn.has_bias:
                raise ValueError("CH20 AMP expects CH16/18 bias-free SwiGLU")
            h = ffn.hidden_dim
            u = _project(n, ffn.up_weight, h, policy, "SwiGLU up").float()
            g = _project(n, ffn.gate_weight, h, policy, "SwiGLU gate").float()
            z = _finite((g * torch.sigmoid(g)) * u, "SwiGLU gated product")
            f = _project(z, ffn.down_weight, d, policy, "SwiGLU down").float()
            x = _mask_positions(_finite(x + f, "FFN residual"), valid)

        x = _mask_positions(model.final_norm(x), valid)
        logits = _project(x, model.lm_head_weight, model.config.vocab_size,
                          policy, "LM head")
    # we keep proving the last projection's type possible, and convert it to FP32 in the loss function only.
    return _mask_positions(logits, valid)


def mixed_packed_batch_nll(model: PackedDecoderLM, batch: PackedBatch,
                           policy: PrecisionPolicy) -> tuple[torch.Tensor, int]:
    logits = mixed_packed_logits(model, batch, policy)
    work = logits.float() if policy.autocast_dtype is not None else logits
    with _without_autocast(work.device):
        total, count = masked_next_token_nll(work, batch.labels)
    if count != batch.target_count or count <= 0:
        raise RuntimeError("inconsistent positive target count")
    return total, count
