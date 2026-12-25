"""CH09: GELU and the position-wise feed-forward network, directly from the equations."""
from __future__ import annotations

import math

import torch
from torch import nn

from .attention import (
    _FLOAT_DTYPES, _LOW_DTYPES, _require_finite, _require_mask,
    _require_tensor, _without_autocast,
)


def _require_approximation(approximate: str) -> None:
    if not isinstance(approximate, str) or approximate not in ("none", "tanh"):
        raise ValueError("approximate must be 'none' or 'tanh'")


def _gelu_work(x: torch.Tensor, approximate: str) -> torch.Tensor:
    """Internal computation in FP32 or FP64 after checking the input."""
    if approximate == "none":
        # Phi(x) = erfc(-x/sqrt(2))/2; we avoid subtracting two close numbers
        # at the negative end. There is no ready-made GELU function here.
        gate = 0.5 * torch.erfc(-x / math.sqrt(2.0))
    else:
        # tanh(sqrt(2/pi)*(x + 0.044715*x^3)) saturates at ±10
        # in both computation precisions; we limit only the cube's argument to avoid its overflow,
        # keeping the original x as a factor multiplied by the gate.
        bounded = x.clamp(-10.0, 10.0)
        argument = math.sqrt(2.0 / math.pi) * (
            bounded + 0.044715 * bounded.pow(3)
        )
        gate = 0.5 * (1.0 + torch.tanh(argument))
    _require_finite(gate, "GELU gate")
    y = x * gate
    _require_finite(y, "GELU output")
    return y


def gelu(x: torch.Tensor, *, approximate: str = "none") -> torch.Tensor:
    """The GELU function element by element; it supports non-empty tensors of any rank.

    exact: x*Phi(x), or the tanh approximation. FP16/BF16 types are computed
    internally in FP32 and then returned to the original type. It rejects non-finite
    values; the precision of the infinitesimal end is limited by the type's precision.
    """
    _require_approximation(approximate)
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
        y = _gelu_work(x.to(work_dtype), approximate).to(x.dtype)
        _require_finite(y, "returned GELU output")
    return y


class FeedForward(nn.Module):
    """A position-wise feed-forward network: [B,T,d] -> [B,T,f] -> [B,T,d].

    W_up:[f,d], W_down:[d,f], the biases are optional. Each position
    is independent of the other positions. valid_mask:[B,T], True is valid;
    it zeroes the output of masked positions after the second projection. No residual,
    no dropout and no normalization inside this block.
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        *,
        bias: bool = True,
        approximate: str = "none",
        seed: int = 2026,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        for size, name in (
            (embedding_dim, "embedding_dim"), (hidden_dim, "hidden_dim")
        ):
            if type(size) is not int or size <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(bias) is not bool:
            raise ValueError("bias must be a bool")
        _require_approximation(approximate)
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if dtype not in _FLOAT_DTYPES:
            raise ValueError("dtype must be float16, bfloat16, float32 or float64")
        device = torch.device(device)
        if device.type == "meta":
            raise ValueError("meta device is not supported by this educational module")

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.has_bias = bias
        self.approximate = approximate
        # two independent draws from a local generator; we do not change the global random state.
        rng = torch.Generator(device="cpu").manual_seed(seed)
        init_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        for name, out_features, in_features in (
            ("up", hidden_dim, embedding_dim),
            ("down", embedding_dim, hidden_dim),
        ):
            w = torch.randn(
                (out_features, in_features), generator=rng, dtype=init_dtype,
                device="cpu",
            ).mul_(1.0 / math.sqrt(in_features)).to(dtype=dtype, device=device)
            _require_finite(w, f"{name}_weight initialization")
            self.register_parameter(f"{name}_weight", nn.Parameter(w))
            if bias:
                b = torch.zeros(out_features, dtype=dtype, device=device)
                self.register_parameter(f"{name}_bias", nn.Parameter(b))
            else:
                self.register_parameter(f"{name}_bias", None)

    @staticmethod
    def _check_parameter(
        parameter: torch.Tensor, shape: tuple[int, ...], x: torch.Tensor,
        name: str,
    ) -> None:
        if parameter.shape != shape or parameter.layout != torch.strided:
            raise ValueError(f"{name} must have dense shape {shape}")
        if parameter.dtype != x.dtype:
            raise TypeError(f"{name} and x must have the same dtype")
        if parameter.device != x.device:
            raise ValueError(f"{name} and x must be on the same device")
        _require_finite(parameter, name)

    def forward(
        self, x: torch.Tensor, *, valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _require_tensor(x, "x")
        b, t, d = x.shape
        f = self.hidden_dim
        if d != self.embedding_dim:
            raise ValueError(f"x last dimension must equal embedding_dim={self.embedding_dim}")
        _require_mask(valid_mask, (b, t), x.device, "valid_mask")
        _require_approximation(self.approximate)

        for name, out_features, in_features in (
            ("up", f, d), ("down", d, f)
        ):
            weight = getattr(self, f"{name}_weight")
            bias = getattr(self, f"{name}_bias")
            self._check_parameter(weight, (out_features, in_features), x, f"{name}_weight")
            if self.has_bias:
                if bias is None:
                    raise ValueError(f"{name}_bias is missing")
                self._check_parameter(bias, (out_features,), x, f"{name}_bias")
            elif bias is not None:
                raise ValueError(f"unexpected {name}_bias")

        work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
        # we keep the widened computation precision until the output, with no intermediate rounding.
        with _without_autocast(x.device):
            # [B,T,d] @ [d,f] = [B,T,f]
            u = x.to(work_dtype) @ self.up_weight.to(work_dtype).T
            _require_finite(u, "FFN up projection")
            if self.up_bias is not None:
                u = u + self.up_bias.to(work_dtype)
                _require_finite(u, "FFN biased up projection")
            a = _gelu_work(u, self.approximate)
            # [B,T,f] @ [f,d] = [B,T,d]
            y = a @ self.down_weight.to(work_dtype).T
            _require_finite(y, "FFN down projection")
            if self.down_bias is not None:
                y = y + self.down_bias.to(work_dtype)
                _require_finite(y, "FFN biased down projection")
            # even if the bias becomes non-zero after training, it does not revive the padding.
            if valid_mask is not None:
                y = y.masked_fill(~valid_mask[:, :, None], 0.0)
            y = y.to(x.dtype)
            _require_finite(y, "returned FFN output")
        return y
