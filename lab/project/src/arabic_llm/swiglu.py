"""CH15: SiLU and SwiGLU directly from the equations, without ready-made FFN functions."""
from __future__ import annotations

import math

import torch
from torch import nn

from .attention import (
    _FLOAT_DTYPES, _LOW_DTYPES, _require_finite, _require_mask,
    _require_tensor, _without_autocast,
)
from .classical_decoder import _check_dtype_device, _check_positive_int, _check_seed
from .feedforward import FeedForward


def matched_swiglu_hidden_dim(
    embedding_dim: int, gelu_hidden_dim: int, *, bias: bool = True,
) -> int:
    """The nearest positive width that keeps the FFN budget; on a tie we choose the smaller.

    GELU: (2*d+b)*f+b*d, SwiGLU: (3*d+2*b)*h+b*d, b∈{0,1}.
    The computation is in integers to avoid rounding errors in large dimensions.
    """
    _check_positive_int(embedding_dim, "embedding_dim")
    _check_positive_int(gelu_hidden_dim, "gelu_hidden_dim")
    if type(bias) is not bool:
        raise ValueError("bias must be a bool")
    b = int(bias)
    numerator = (2 * embedding_dim + b) * gelu_hidden_dim
    denominator = 3 * embedding_dim + 2 * b
    q, r = divmod(numerator, denominator)
    return max(1, q + int(2 * r > denominator))


def _silu_work(x: torch.Tensor) -> torch.Tensor:
    # PyTorch's stable sigmoid; we do not compute the raw exp(-x) at large negative values.
    gate = torch.sigmoid(x)
    _require_finite(gate, "SiLU sigmoid")
    y = x * gate
    _require_finite(y, "SiLU output")
    return y


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU(x)=x*sigmoid(x). The computation is FP32 for an FP16/BF16 input, then its type is restored."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.dtype not in _FLOAT_DTYPES:
        raise TypeError("x must use float16, bfloat16, float32 or float64")
    if x.layout != torch.strided or x.device.type == "meta":
        raise ValueError("x must be a materialized dense strided tensor")
    if x.numel() == 0:
        raise ValueError("x must be nonempty")
    _require_finite(x, "x")
    work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
    with _without_autocast(x.device):
        y = _silu_work(x.to(work_dtype)).to(x.dtype)
        _require_finite(y, "returned SiLU output")
        return y


class SwiGLUFeedForward(nn.Module):
    """W_down(SiLU(W_gate(x)) ⊙ W_up(x)) with optional biases.

    x:[B,T,d], up and gate:[B,T,h], y:[B,T,d]. No residual inside this unit.
    The draws are up, then gate, then down, from a local generator; the weight scale is 1/sqrt(fan-in).
    """
    def __init__(
        self, embedding_dim: int, hidden_dim: int, *,
        bias: bool = True, seed: int = 2026, dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        _check_positive_int(embedding_dim, "embedding_dim")
        _check_positive_int(hidden_dim, "hidden_dim")
        if type(bias) is not bool:
            raise ValueError("bias must be a bool")
        _check_seed(seed)
        target = _check_dtype_device(dtype, device)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.has_bias = bias
        rng = torch.Generator(device="cpu").manual_seed(seed)
        init_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        for name, out_features, in_features in (
            ("up", hidden_dim, embedding_dim),
            ("gate", hidden_dim, embedding_dim),
            ("down", embedding_dim, hidden_dim),
        ):
            w = torch.randn(
                (out_features, in_features), generator=rng,
                dtype=init_dtype, device="cpu",
            ).mul_(1.0 / math.sqrt(in_features)).to(dtype=dtype, device=target)
            _require_finite(w, f"{name}_weight initialization")
            self.register_parameter(f"{name}_weight", nn.Parameter(w))
            if bias:
                b = torch.zeros(out_features, dtype=dtype, device=target)
                self.register_parameter(f"{name}_bias", nn.Parameter(b))
            else:
                self.register_parameter(f"{name}_bias", None)

    @property
    def expected_parameter_count(self) -> int:
        d, h, b = self.embedding_dim, self.hidden_dim, int(self.has_bias)
        return 3 * d * h + b * (2 * h + d)

    def forward(
        self, x: torch.Tensor, *, valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _require_tensor(x, "x")
        b, t, d = x.shape
        h = self.hidden_dim
        if d != self.embedding_dim:
            raise ValueError(f"x last dimension must equal embedding_dim={self.embedding_dim}")
        _require_mask(valid_mask, (b, t), x.device, "valid_mask")

        for name, out_features, in_features in (
            ("up", h, d), ("gate", h, d), ("down", d, h),
        ):
            weight = getattr(self, f"{name}_weight")
            bias = getattr(self, f"{name}_bias")
            FeedForward._check_parameter(weight, (out_features, in_features), x, f"{name}_weight")
            if self.has_bias:
                if bias is None:
                    raise ValueError(f"{name}_bias is missing")
                FeedForward._check_parameter(bias, (out_features,), x, f"{name}_bias")
            elif bias is not None:
                raise ValueError(f"unexpected {name}_bias")

        work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
        with _without_autocast(x.device):
            def project(value: torch.Tensor, name: str) -> torch.Tensor:
                weight = getattr(self, f"{name}_weight").to(work_dtype)
                bias = getattr(self, f"{name}_bias")
                y = value @ weight.T
                _require_finite(y, f"FFN {name} projection")
                if bias is not None:
                    y = y + bias.to(work_dtype)
                    _require_finite(y, f"FFN biased {name} projection")
                return y

            x_work = x.to(work_dtype)
            u = project(x_work, "up")
            g = project(x_work, "gate")
            z = _silu_work(g) * u
            _require_finite(z, "SwiGLU gated product")
            y = project(z, "down")
            if valid_mask is not None:
                y = y.masked_fill(~valid_mask[:, :, None], 0.0)
            y = y.to(x.dtype)
            _require_finite(y, "returned SwiGLU output")
        return y
