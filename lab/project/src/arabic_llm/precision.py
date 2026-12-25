"""CH20: the precision policy and explicit dynamic loss scaling.

autocast does not convert the master copy of the parameters: AMP here keeps it in FP32,
and scaling/unscaling and gradient clipping go back to the training engine outside the autocast context.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

from .gradients import _positive_real, _unique_parameters, validate_gradients


@dataclass(frozen=True)
class PrecisionPolicy:
    """Full FP32/FP64, BF16 on CPU or CUDA, FP16 on CUDA only.

    CPU BF16 needs autocast support in PyTorch; it does not require hardware acceleration.
    CUDA BF16 needs native BF16 support, and we do not accept emulation here.
    """
    mode: str = "fp32"

    def __post_init__(self):
        if type(self.mode) is not str or self.mode not in ("fp32", "fp64", "bf16", "fp16"):
            raise ValueError("mode must be fp32, fp64, bf16 or fp16")

    @property
    def parameter_dtype(self) -> torch.dtype:
        return torch.float64 if self.mode == "fp64" else torch.float32

    @property
    def autocast_dtype(self) -> torch.dtype | None:
        return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.mode)

    @property
    def requires_scaling(self) -> bool:
        # BF16 has the wider exponent range and usually needs no loss scaling.
        return self.mode == "fp16"

    def validate_device(self, device: torch.device | str) -> torch.device:
        device = torch.device(device)
        if device.type == "cpu":
            if device.index not in (None, 0):
                raise ValueError("invalid CPU device index")
            if self.mode == "fp16":
                raise ValueError("FP16 autocast policy requires CUDA")
            device = torch.device("cpu")
        elif device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA device unavailable")
            index = device.index if device.index is not None else torch.cuda.current_device()
            if not 0 <= index < torch.cuda.device_count():
                raise ValueError("invalid CUDA device index")
            device = torch.device("cuda", index)
            if self.mode == "bf16":
                # we check the chosen device, not necessarily the default device.
                with torch.cuda.device(device):
                    if not torch.cuda.is_bf16_supported(including_emulation=False):
                        raise ValueError("CUDA device lacks native BF16 support")
            if self.mode == "fp16" and torch.cuda.get_device_capability(device) < (5, 3):
                raise ValueError("CUDA device lacks native FP16 support")
        else:
            raise ValueError("CH20 precision supports CPU and CUDA only")
        if (self.autocast_dtype is not None
                and not torch.amp.autocast_mode.is_autocast_available(device.type)):
            raise ValueError("autocast unavailable for selected device")
        return device

    def validate_parameters(self, parameters: Iterable[Tensor]) -> torch.device:
        params = _unique_parameters(parameters)
        device = self.validate_device(params[0].device)
        for p in params:
            if p.device != device or p.dtype != self.parameter_dtype:
                raise ValueError("parameters must share the selected device and master dtype")
        return device

    def autocast(self, device: torch.device | str):
        """A forward context only; even the full mode disables autocast explicitly."""
        device = self.validate_device(device)
        dtype = self.autocast_dtype
        return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None)


class LossScaler:
    """Manual scaling independent of the optimizer; there is no optimizer step counter here.

    Over the whole window: scale_loss for every microbatch, then unscale_ once,
    then clip and update if it returned True. Call update(False) only when the update succeeds,
    or update(True) when an overflow is detected and the optimizer update is skipped.
    """
    def __init__(self, init_scale: float = 65536., growth_factor: float = 2.,
                 backoff_factor: float = .5, growth_interval: int = 2000,
                 min_scale: float = 1., max_scale: float = 2**24):
        scale = _positive_real(init_scale, "init_scale")
        growth_factor = _positive_real(growth_factor, "growth_factor")
        backoff_factor = _positive_real(backoff_factor, "backoff_factor")
        lower = _positive_real(min_scale, "min_scale")
        upper = _positive_real(max_scale, "max_scale")
        if not 1 <= lower <= scale <= upper <= torch.finfo(torch.float32).max:
            raise ValueError("require 1 <= min_scale <= init_scale <= max_scale <= FP32 max")
        if growth_factor <= 1 or backoff_factor >= 1:
            raise ValueError("require growth_factor > 1 and 0 < backoff_factor < 1")
        if type(growth_interval) is not int or growth_interval < 1:
            raise ValueError("growth_interval must be a positive integer")
        self._scale = scale
        self._growth_tracker = 0
        self._growth_factor, self._backoff_factor = growth_factor, backoff_factor
        self._growth_interval = growth_interval
        self._min_scale, self._max_scale = lower, upper

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def growth_tracker(self) -> int:
        return self._growth_tracker

    def scale_loss(self, loss: Tensor) -> Tensor:
        """Returns s*loss while keeping autograd; it does not assume the output is finite."""
        if (not isinstance(loss, Tensor) or loss.ndim != 0
                or loss.dtype not in (torch.float32, torch.float64)
                or loss.device.type not in ("cpu", "cuda") or loss.layout != torch.strided):
            raise ValueError("loss must be a scalar dense FP32/FP64 CPU/CUDA tensor")
        if not torch.isfinite(loss).item():
            raise FloatingPointError("nonfinite unscaled loss")
        return loss * self.scale

    @torch.no_grad()
    def unscale_(self, parameters: Iterable[Tensor], *, require_all: bool = True) -> bool:
        """First check all the gradients. False means overflow; no change in that case.

        True means all the gradients were divided by s. The function does not track the window
        or the optimizer's state; the caller must not repeat unscaling for the same window.
        """
        grads = validate_gradients(parameters, require_all=require_all, check_finite=False)
        if any(not torch.isfinite(g).all().item() for g in grads):
            return False
        if self.scale != 1.0:
            # s>=1, so the inverse scaling cannot increase the size of a gradient.
            candidates = [(g.detach().to(torch.float64) / self.scale).to(g.dtype)
                          for g in grads]
            if any(not torch.isfinite(c).all().item() for c in candidates):
                return False
            for g, candidate in zip(grads, candidates):
                g.copy_(candidate)
        return True

    def update(self, found_inf: bool) -> None:
        """Lower s on overflow, and raise it after a set number of successful updates."""
        if type(found_inf) is not bool:
            raise ValueError("found_inf must be a boolean")
        if found_inf:
            self._scale = max(self._min_scale, self.scale * self._backoff_factor)
            self._growth_tracker = 0
        else:
            self._growth_tracker += 1
            if self._growth_tracker == self._growth_interval:
                self._scale = min(self._max_scale, self.scale * self._growth_factor)
                self._growth_tracker = 0


# a clear alias for the same component, without a second implementation.
DynamicLossScaler = LossScaler
