"""Layer normalization (LayerNorm) from scratch, on the last dimension only."""
from __future__ import annotations

import math

import torch
from torch import nn


_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_LOW_DTYPES = (torch.float16, torch.bfloat16)


def _require_finite(value: torch.Tensor, name: str) -> None:
    # a deliberate teaching check; item() may synchronize the device and does not suit a fast production path.
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} contains nonfinite values")


class LayerNorm(nn.Module):
    """Normalize each vector of width d independently of the vectors in the earlier dimensions.

    x_hat = (x - mean(x)) * rsqrt(mean((x - mean(x))**2) + eps)
    y = weight * x_hat + bias when affine=True.

    The variance correction is zero (population variance). The statistics for FP16 and BF16
    and the affine transform are computed in FP32, then the output is returned in the input's type. We do not call
    the built-in LayerNorm operations, and we follow strict checks meant for teaching, not speed.
    This path does not claim to cover the whole finite range of floating-point types:
    we explicitly reject a computation overflow or an invalid epsilon instead of hiding the fault.
    """

    def __init__(
        self,
        embedding_dim: int,
        eps: float = 1e-5,
        *,
        affine: bool = True,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if type(embedding_dim) is not int or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if type(eps) not in (int, float):
            raise ValueError("eps must be a finite positive number")
        try:
            eps_value = float(eps)
        except (OverflowError, ValueError) as exc:
            raise ValueError("eps must be a finite positive number") from exc
        if not math.isfinite(eps_value) or eps_value <= 0:
            raise ValueError("eps must be a finite positive number")
        if type(affine) is not bool:
            raise ValueError("affine must be a bool")
        if dtype not in _FLOAT_DTYPES:
            raise ValueError("dtype must be float16, bfloat16, float32 or float64")
        target = torch.device(device)
        if target.type == "meta":
            raise ValueError("meta device is not supported by this educational module")

        self.embedding_dim = embedding_dim
        self.eps = eps_value
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(embedding_dim, dtype=dtype, device=target))
            self.bias = nn.Parameter(torch.zeros(embedding_dim, dtype=dtype, device=target))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def _check_parameter(self, parameter: torch.Tensor, x: torch.Tensor, name: str) -> None:
        if parameter.shape != (self.embedding_dim,) or parameter.layout != torch.strided:
            raise ValueError(f"{name} must have dense shape [{self.embedding_dim}]")
        if parameter.device != x.device:
            raise ValueError(f"{name} and input must be on the same device")
        if parameter.dtype != x.dtype and not (
            x.dtype in _LOW_DTYPES and parameter.dtype == torch.float32
        ):
            raise TypeError(f"{name} dtype is incompatible with input dtype")
        _require_finite(parameter, name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[... , d] -> [... , d]; an independent normalization for each last dimension."""
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.dtype not in _FLOAT_DTYPES:
            raise TypeError("x must use float16, bfloat16, float32 or float64")
        if x.layout != torch.strided or x.device.type == "meta":
            raise ValueError("x must be a materialized dense strided tensor")
        if x.ndim == 0 or x.numel() == 0 or x.shape[-1] != self.embedding_dim:
            raise ValueError(f"x must have a nonempty shape [..., {self.embedding_dim}]")
        _require_finite(x, "x")

        # the conversion keeps autograd; we do not use detach or move the data to CPU.
        work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
        work = x.to(work_dtype)
        # we check after the conversion; eps may be positive in Python but zero/inf in FP32.
        eps_tensor = torch.tensor(self.eps, dtype=work_dtype, device=x.device)
        _require_finite(eps_tensor, "eps in statistics dtype")
        if eps_tensor.item() <= 0:
            raise ValueError("eps underflow in statistics dtype")

        mean = work.mean(dim=-1, keepdim=True)
        _require_finite(mean, "mean")
        centered = work - mean
        _require_finite(centered, "centered input")
        variance = centered.square().mean(dim=-1, keepdim=True)
        # this check is needed because rsqrt(inf)=0 and may hide a variance overflow.
        _require_finite(variance, "variance")
        denominator = variance + eps_tensor
        _require_finite(denominator, "variance + eps")
        inv_std = torch.rsqrt(denominator)
        _require_finite(inv_std, "inverse standard deviation")
        normalized = centered * inv_std
        _require_finite(normalized, "normalized input")

        if self.affine:
            self._check_parameter(self.weight, x, "weight")
            self._check_parameter(self.bias, x, "bias")
            normalized = normalized * self.weight.to(work_dtype) + self.bias.to(work_dtype)
            _require_finite(normalized, "affine output")

        result = normalized.to(x.dtype)
        # the output may be valid in FP32 and become inf after going back to FP16.
        _require_finite(result, "output")
        return result
