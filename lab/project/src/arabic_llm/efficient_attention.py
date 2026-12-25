"""CH17: the SDPA paths and the teaching block attention with the GQA contract from CH14."""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .attention import _LOW_DTYPES, _require_finite, _require_mask, _without_autocast
from .causal_attention import _require_head_tensor
from .gqa_attention import grouped_causal_scaled_dot_product_attention

BACKENDS = ("reference", "sdpa_auto", "sdpa_math", "online")


def _check_backend(backend: str) -> None:
    if type(backend) is not str or backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")


def _check_block_size(block_size: int) -> None:
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive integer")


def _validate_inputs(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> None:
    for x, name in ((q, "q"), (k, "k"), (v, "v")):
        _require_head_tensor(x, name)
    b, hq, t, dh = q.shape
    bk, hkv, tk, dk = k.shape
    if (bk, tk, dk) != (b, t, dh) or v.shape[:3] != (b, hkv, t):
        raise ValueError("incompatible q, k, v shapes: expected [B,Hq,T,Dh], [B,Hkv,T,Dh], [B,Hkv,T,Dv]")
    if hq % hkv:
        raise ValueError("query heads must be divisible by key/value heads")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise TypeError("q, k and v must have the same dtype")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k and v must be on the same device")
    _require_mask(valid_mask, (b, t), q.device, "valid_mask")


def sdpa_grouped_causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    valid_mask: torch.Tensor | None = None, backend: str = "auto",
) -> torch.Tensor:
    """SDPA returns the context only; auto leaves the kernel choice to PyTorch, math forces the mathematical path.

    q:[B,Hq,T,Dh], k:[B,Hkv,T,Dh], v:[B,Hkv,T,Dv].
    We repeat K/V temporarily (we do not use enable_gqa), and promote FP16/BF16 to FP32.
    Without padding we pass causality directly. With padding we use an explicit [B,1,T,T] mask.
    False in valid_mask means masking the position as a key and a query; a masked query
    takes a formal key to avoid an empty softmax row, then its output and gradient are zeroed.
    No dropout, no KV cache, and no guarantee of choosing FlashAttention in this release.
    """
    if type(backend) is not str or backend not in ("auto", "math"):
        raise ValueError("SDPA backend must be 'auto' or 'math'")
    _validate_inputs(q, k, v, valid_mask)
    _, hq, t, _ = q.shape
    g = hq // k.size(1)
    dtype = q.dtype
    work_dtype = torch.float32 if dtype in _LOW_DTYPES else dtype
    with _without_autocast(q.device):
        qw = q.to(work_dtype)
        kw, vw = k.to(work_dtype), v.to(work_dtype)
        if g != 1:
            # query head h follows KV head number floor(h/g), in the same order as CH14.
            kw = kw.repeat_interleave(g, dim=1)
            vw = vw.repeat_interleave(g, dim=1)

        keep = None
        is_causal = valid_mask is None or valid_mask.all().item()
        if not is_causal:
            pos = torch.arange(t, device=q.device)
            keep = (pos[:, None] >= pos[None, :])[None, None, :, :]
            keep = keep & valid_mask[:, None, :, None] & valid_mask[:, None, None, :]
            # each valid query sees itself; the empty rows are only the masked ones.
            dummy = (~valid_mask[:, None, :, None]) & (pos == 0)[None, None, None, :]
            keep = keep | dummy

        def calculate() -> torch.Tensor:
            # True in the mask means allowed. We do not combine is_causal=True with an explicit mask.
            return F.scaled_dot_product_attention(
                qw, kw, vw, attn_mask=keep, dropout_p=0.0, is_causal=is_causal,
            )

        if backend == "math":
            with sdpa_kernel(SDPBackend.MATH):
                context = calculate()
        else:
            context = calculate()

        if valid_mask is not None:
            context = context.masked_fill(~valid_mask[:, None, :, None], 0.0)
        _require_finite(context, "SDPA context")
        result = context.to(dtype)
        _require_finite(result, "returned SDPA context")
    return result


def blockwise_grouped_causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    valid_mask: torch.Tensor | None = None, block_size: int = 64,
) -> torch.Tensor:
    """A teaching block-wise online softmax, without a score matrix the length of the full context.

    We split the query and the key into blocks; for each row we keep the largest score m, the sum
    of the exponentials l, and the weighted sum of values a. We merge the group's heads inside the product
    instead of repeating K/V. We skip key blocks that lie entirely in the future.

    It uses ordinary autograd, which may save a quadratic total of intermediates
    for training; this implementation is not a FlashAttention kernel and does not promise linear memory for the
    backward pass. The largest score tile, if block_size<T, is [B,Hq,C,C].
    We handle rows that saw no key using a seen flag and finite numbers.
    """
    _check_block_size(block_size)
    _validate_inputs(q, k, v, valid_mask)
    b, hq, t, dh = q.shape
    hkv, dv = k.size(1), v.size(-1)
    g = hq // hkv
    dtype = q.dtype
    work_dtype = torch.float32 if dtype in _LOW_DTYPES else dtype
    scale = math.sqrt(dh)
    with _without_autocast(q.device):
        qw, kw, vw = (x.to(work_dtype) for x in (q, k, v))
        pos = torch.arange(t, device=q.device)
        outputs = []
        # one block's queries. We run the recurrence over the prefix keys only.
        for qs in range(0, t, block_size):
            qe = min(qs + block_size, t)
            nq = qe - qs
            q_tile = qw[:, :, qs:qe, :].reshape(b, hkv, g*nq, dh)
            shape = (b, hkv, g, nq, 1)
            m = torch.zeros(shape, dtype=work_dtype, device=q.device)
            l = torch.zeros_like(m)
            a = torch.zeros((*shape[:-1], dv), dtype=work_dtype, device=q.device)
            seen = torch.zeros((b, 1, 1, nq, 1), dtype=torch.bool, device=q.device)

            for ks in range(0, qe, block_size):
                # since the blocks are aligned, ke <= qe removes the whole future.
                ke = min(ks + block_size, qe)
                nk = ke - ks
                dots = q_tile @ kw[:, :, ks:ke, :].transpose(-2, -1)
                _require_finite(dots, "tile dot products")
                scores = dots.reshape(b, hkv, g, nq, nk) / scale
                _require_finite(scores, "tile scores")
                keep = (pos[qs:qe, None] >= pos[None, ks:ke])[None, None, None, :, :]
                if valid_mask is not None:
                    keep = (keep & valid_mask[:, None, None, qs:qe, None]
                            & valid_mask[:, None, None, None, ks:ke])
                has = keep.any(dim=-1, keepdim=True)
                masked = scores.masked_fill(~keep, float("-inf"))
                tile_max = torch.where(has, masked.amax(dim=-1, keepdim=True), 0.0)

                # when there is no earlier key, m=0 must not dominate negative scores.
                # we choose a finite m even when the row sees no valid key.
                m_new = torch.where(
                    seen, torch.where(has, torch.maximum(m, tile_max), m), tile_max,
                )
                old_delta = torch.where(seen, m, m_new) - m_new
                _require_finite(old_delta, "online rescaling exponent")
                alpha = torch.where(seen, old_delta.exp(), 0.0)
                shifted = masked - m_new
                _require_finite(shifted.masked_fill(~keep, 0.0), "shifted tile scores")
                p = shifted.exp()
                # l'=alpha*l + sum(p); a'=alpha*a+p@V.
                l = alpha*l + p.sum(dim=-1, keepdim=True)
                weighted = p.reshape(b, hkv, g*nq, nk) @ vw[:, :, ks:ke, :]
                a = alpha*a + weighted.reshape(b, hkv, g, nq, dv)
                m, seen = m_new, seen | has
                _require_finite(l, "online denominator")
                _require_finite(a, "online numerator")

            # if seen=False the numerator is zero; we divide by 1 instead of 0.
            context = a / torch.where(seen, l, 1.0)
            outputs.append(context.reshape(b, hq, nq, dv))

        result = torch.cat(outputs, dim=2).to(dtype)
        _require_finite(result, "returned online context")
    return result


def efficient_grouped_causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    valid_mask: torch.Tensor | None = None, backend: str = "sdpa_auto",
    block_size: int = 64,
) -> torch.Tensor:
    """An explicit choice of path without changing the weights or the masking contract."""
    _check_backend(backend)
    _check_block_size(block_size)
    if backend == "reference":
        return grouped_causal_scaled_dot_product_attention(
            q, k, v, valid_mask=valid_mask,
        )[0]
    if backend == "online":
        return blockwise_grouped_causal_attention(
            q, k, v, valid_mask=valid_mask, block_size=block_size,
        )
    return sdpa_grouped_causal_attention(
        q, k, v, valid_mask=valid_mask,
        backend="math" if backend == "sdpa_math" else "auto",
    )
