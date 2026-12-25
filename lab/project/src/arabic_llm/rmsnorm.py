"""CH12: root mean square normalization (RMSNorm) from the equation, on the last dimension."""
from __future__ import annotations

import math

import torch
from torch import nn

from .attention import _without_autocast
from .normalization import _FLOAT_DTYPES, _LOW_DTYPES, _require_finite


class RMSNorm(nn.Module):
    """y = x * rsqrt(mean(x**2) + eps) * weight.

    A scale parameter for each element in the last dimension (optional), without a bias or subtracting the mean.
    FP16/BF16: the computation and the statistics in FP32, then back to the input's type;
    and an outer autocast on CPU/CUDA is disabled in the explicit computations.
    FP32 and FP64: the input's own type is used. We reject an overflow of the squares instead of hiding it;
    this is a teaching reference implementation, not a fused production kernel or one guaranteed for the type's whole range.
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
        else:
            self.register_parameter("weight", None)

    def _check_weight(self, x: torch.Tensor) -> None:
        if self.weight.shape != (self.embedding_dim,) or self.weight.layout != torch.strided:
            raise ValueError(f"weight must have dense shape [{self.embedding_dim}]")
        if self.weight.device != x.device:
            raise ValueError("weight and input must be on the same device")
        if self.weight.dtype != x.dtype and not (
            x.dtype in _LOW_DTYPES and self.weight.dtype == torch.float32
        ):
            raise TypeError("weight dtype is incompatible with input dtype")
        _require_finite(self.weight, "weight")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[..., d] -> [..., d]; independent statistics for each position in the earlier dimensions."""
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.dtype not in _FLOAT_DTYPES:
            raise TypeError("x must use float16, bfloat16, float32 or float64")
        if x.layout != torch.strided or x.device.type == "meta":
            raise ValueError("x must be a materialized dense strided tensor")
        if x.ndim == 0 or x.numel() == 0 or x.shape[-1] != self.embedding_dim:
            raise ValueError(f"x must have a nonempty shape [..., {self.embedding_dim}]")
        _require_finite(x, "x")
        if self.affine:
            self._check_weight(x)

        work_dtype = torch.float32 if x.dtype in _LOW_DTYPES else x.dtype
        with _without_autocast(x.device):
            work = x.to(work_dtype)
            eps_tensor = torch.tensor(self.eps, dtype=work_dtype, device=x.device)
            _require_finite(eps_tensor, "eps in statistics dtype")
            if eps_tensor.item() <= 0:
                raise ValueError("eps underflow in statistics dtype")

            # no subtracting of the mean; we compute the raw second moment on the last axis only.
            mean_square = work.square().mean(dim=-1, keepdim=True)
            # rsqrt(inf)=0 may hide an overflow of the squares, so we check before rsqrt.
            _require_finite(mean_square, "mean square")
            denominator = mean_square + eps_tensor
            _require_finite(denominator, "mean square + eps")
            inverse_rms = torch.rsqrt(denominator)
            _require_finite(inverse_rms, "inverse rms")
            normalized = work * inverse_rms
            _require_finite(normalized, "normalized input")
            if self.affine:
                normalized = normalized * self.weight.to(work_dtype)
                _require_finite(normalized, "scaled output")
            result = normalized.to(x.dtype)
            _require_finite(result, "output")
        return result
