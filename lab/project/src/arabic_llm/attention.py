"""Single-head (non-causal) attention and the Q/K/V projections from scratch."""
from __future__ import annotations

from contextlib import nullcontext
import math

import torch
from torch import nn


_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_LOW_DTYPES = (torch.float16, torch.bfloat16)


def _require_finite(tensor: torch.Tensor, name: str) -> None:
    # the strict teaching checks may synchronize the device; this is not a fast production path.
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f"{name} contains nonfinite values")


def _require_tensor(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"{name} must use float16, bfloat16, float32 or float64")
    if tensor.layout != torch.strided or tensor.device.type == "meta":
        raise ValueError(f"{name} must be a materialized dense strided tensor")
    if tensor.ndim != 3 or tensor.numel() == 0:
        raise ValueError(f"{name} must have a nonempty rank-3 shape [B,T,D]")
    _require_finite(tensor, name)


def _require_mask(
    mask: torch.Tensor | None,
    shape: tuple[int, int],
    device: torch.device,
    name: str,
) -> None:
    if mask is None:
        return
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise TypeError(f"{name} must be a torch.bool tensor")
    if mask.shape != shape or mask.layout != torch.strided:
        raise ValueError(f"{name} must have dense shape {shape}")
    if mask.device != device:
        raise ValueError(f"{name} must be on the same device as the inputs")


def _without_autocast(device: torch.device):
    # prevent an outer autocast on CPU/CUDA from lowering the type of our explicit computation.
    if device.type in ("cpu", "cuda"):
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    key_valid_mask: torch.Tensor | None = None,
    query_valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-causal, single-head attention that supports different query and key lengths.

    q: [B,Tq,Dk], k: [B,Tk,Dk], v: [B,Tk,Dv].
    We return (context [B,Tq,Dv], weights [B,Tq,Tk]) in the input's type and on its device.

    The masks are optional: True is a valid position, and False a masked one.
    key_valid_mask: [B,Tk] removes keys before softmax.
    query_valid_mask: [B,Tq] zeroes the weights row and the context for a masked query.
    We reject any batch with no valid key, even if all its queries are masked.

    FP16/BF16 are computed internally in FP32, then the original type is restored. A row's
    weights may sum to slightly off 1 after rounding to the original type.
    The context comes from the internal weights before the returned weights are rounded.

    This attention is bidirectional; it is not suitable for causal training of a GPT model
    without an extra causal mask. It does not prevent looking at future tokens.
    """
    for tensor, name in ((q, "q"), (k, "k"), (v, "v")):
        _require_tensor(tensor, name)
    b, tq, dk = q.shape
    bk, tk, dkk = k.shape
    bv, tv, _ = v.shape
    if b != bk or b != bv or dk != dkk or tk != tv:
        raise ValueError("incompatible q, k, v shapes: expected [B,Tq,Dk], [B,Tk,Dk], [B,Tk,Dv]")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise TypeError("q, k and v must have the same dtype")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k and v must be on the same device")

    _require_mask(key_valid_mask, (b, tk), q.device, "key_valid_mask")
    _require_mask(query_valid_mask, (b, tq), q.device, "query_valid_mask")
    if key_valid_mask is not None and not key_valid_mask.any(dim=1).all().item():
        raise ValueError("each batch item must contain at least one valid key")

    original_dtype = q.dtype
    work_dtype = torch.float32 if original_dtype in _LOW_DTYPES else original_dtype
    with _without_autocast(q.device):
        q_work, k_work, v_work = (tensor.to(work_dtype) for tensor in (q, k, v))

        # [B,Tq,Dk] @ [B,Dk,Tk] -> [B,Tq,Tk]
        dot_products = q_work @ k_work.transpose(-2, -1)
        _require_finite(dot_products, "dot products")
        scores = dot_products / math.sqrt(dk)
        _require_finite(scores, "attention scores")

        # we mask the key before computing the largest score or the exponential.
        # -inf is intended here; exp(-inf)=0, and that is not a numeric overflow.
        if key_valid_mask is not None:
            keep_keys = key_valid_mask[:, None, :]
            scores = scores.masked_fill(~keep_keys, float("-inf"))

        # a stable softmax along the key axis: subtract the largest score in each row.
        shifted = scores - scores.amax(dim=-1, keepdim=True)
        # we allow -inf for masked places only, and detect an overflow when subtracting valid scores.
        finite_part = shifted if key_valid_mask is None else shifted.masked_fill(~keep_keys, 0.0)
        _require_finite(finite_part, "shifted valid attention scores")
        numerators = torch.exp(shifted)
        _require_finite(numerators, "softmax numerators")
        denominator = numerators.sum(dim=-1, keepdim=True)
        _require_finite(denominator, "softmax denominator")
        weights = numerators / denominator
        _require_finite(weights, "attention weights")

        # zeroing a query row prevents it from contributing to the gradient, and does not mask an independent key.
        if query_valid_mask is not None:
            weights = weights.masked_fill(~query_valid_mask[:, :, None], 0.0)

        # [B,Tq,Tk] @ [B,Tk,Dv] -> [B,Tq,Dv]
        context = weights @ v_work
        _require_finite(context, "attention context")
        context = context.to(original_dtype)
        weights = weights.to(original_dtype)
        _require_finite(context, "returned attention context")
        _require_finite(weights, "returned attention weights")
    return context, weights


class QKVProjection(nn.Module):
    """Three independent linear projections of a representation X, without nn.Linear.

    X: [B,T,d]; Q,K weights: [Dk,d]; V weights: [Dv,d].
    Q=X @ Wq.T, K=X @ Wk.T, V=X @ Wv.T; the biases are optional.
    Each weight starts from N(0,1/d), with a local CPU generator so that it is independent of
    the global random state. For low-precision types, the computation is internally FP32.
    """

    def __init__(
        self,
        embedding_dim: int,
        key_dim: int,
        value_dim: int | None = None,
        *,
        bias: bool = False,
        seed: int = 2026,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if value_dim is None:
            value_dim = key_dim
        for size, name in (
            (embedding_dim, "embedding_dim"), (key_dim, "key_dim"), (value_dim, "value_dim")
        ):
            if type(size) is not int or size <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(bias) is not bool:
            raise ValueError("bias must be a bool")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if dtype not in _FLOAT_DTYPES:
            raise ValueError("dtype must be float16, bfloat16, float32 or float64")
        device = torch.device(device)
        if device.type == "meta":
            raise ValueError("meta device is not supported by this educational module")

        self.embedding_dim = embedding_dim
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.has_bias = bias
        rng = torch.Generator(device="cpu").manual_seed(seed)
        init_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        std = 1.0 / math.sqrt(embedding_dim)

        # we share no matrix between Q, K and V; each projection is an independent parameter.
        for name, out_dim in (("q", key_dim), ("k", key_dim), ("v", value_dim)):
            initial = torch.randn(
                (out_dim, embedding_dim), dtype=init_dtype, generator=rng, device="cpu"
            ).mul_(std).to(dtype=dtype, device=device)
            _require_finite(initial, f"{name}_weight initialization")
            self.register_parameter(f"{name}_weight", nn.Parameter(initial))
            if bias:
                intercept = nn.Parameter(torch.zeros(out_dim, dtype=dtype, device=device))
                self.register_parameter(f"{name}_bias", intercept)
            else:
                self.register_parameter(f"{name}_bias", None)

    @staticmethod
    def _check_parameter(
        parameter: torch.Tensor, shape: tuple[int, ...], x: torch.Tensor, name: str,
    ) -> None:
        if parameter.shape != shape or parameter.layout != torch.strided:
            raise ValueError(f"{name} must have dense shape {shape}")
        if parameter.dtype != x.dtype:
            raise TypeError(f"{name} and x must have the same dtype")
        if parameter.device != x.device:
            raise ValueError(f"{name} and x must be on the same device")
        _require_finite(parameter, name)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """[B,T,d] -> ([B,T,Dk], [B,T,Dk], [B,T,Dv])."""
        _require_tensor(x, "x")
        if x.size(-1) != self.embedding_dim:
            raise ValueError(f"x last dimension must equal embedding_dim={self.embedding_dim}")
        work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
        outputs = []
        with _without_autocast(x.device):
            x_work = x.to(work_dtype)
            for name, out_dim in (("q", self.key_dim), ("k", self.key_dim), ("v", self.value_dim)):
                weight = getattr(self, f"{name}_weight")
                bias = getattr(self, f"{name}_bias")
                self._check_parameter(weight, (out_dim, self.embedding_dim), x, f"{name}_weight")

                # [B,T,d] @ [d,D] -> [B,T,D]
                y = x_work @ weight.to(work_dtype).T
                _require_finite(y, f"{name} projection matmul")
                if self.has_bias:
                    if bias is None:
                        raise ValueError(f"{name}_bias is missing")
                    self._check_parameter(bias, (out_dim,), x, f"{name}_bias")
                    y = y + bias.to(work_dtype)
                    _require_finite(y, f"{name} projection affine output")
                elif bias is not None:
                    raise ValueError(f"unexpected {name}_bias")
                y = y.to(x.dtype)
                _require_finite(y, f"{name} projection output")
                outputs.append(y)

        return outputs[0], outputs[1], outputs[2]
