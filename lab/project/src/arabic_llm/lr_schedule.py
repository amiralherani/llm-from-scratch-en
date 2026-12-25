"""CH19: a schedule of linear warmup, then cosine decay, in optimizer steps."""
from __future__ import annotations

from dataclasses import dataclass
import math


def _lr(value, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite nonnegative real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


@dataclass(frozen=True)
class WarmupCosineSchedule:
    """A deterministic function with no internal counter state: lr_at(k), where 1 <= k <= N.

    W>0: update W reaches peak_lr; update N reaches min_lr.
    W=0: update 1 starts at peak_lr, and N ends at min_lr if N>1.
    N=1 (W=0): the single update at peak_lr; no room for decay.
    """

    total_steps: int
    warmup_steps: int
    peak_lr: float
    min_lr: float = 0.0

    def __post_init__(self) -> None:
        n, w = self.total_steps, self.warmup_steps
        if type(n) is not int or n < 1:
            raise ValueError("total_steps must be a positive integer")
        if type(w) is not int or not 0 <= w < n:
            raise ValueError("warmup_steps must satisfy 0 <= W < total_steps")
        peak = _lr(self.peak_lr, "peak_lr")
        floor = _lr(self.min_lr, "min_lr")
        if peak <= 0 or floor > peak:
            raise ValueError("require 0 <= min_lr <= peak_lr and peak_lr > 0")
        object.__setattr__(self, "peak_lr", peak)
        object.__setattr__(self, "min_lr", floor)

    def lr_at(self, update: int) -> float:
        """The rate used before the parameter update number update (not after it)."""
        if type(update) is not int or not 1 <= update <= self.total_steps:
            raise ValueError("update must be an integer in [1,total_steps]")
        n, w = self.total_steps, self.warmup_steps
        if w and update < w:
            return self.peak_lr * (update / w)
        start = max(1, w)
        if update == start:
            return self.peak_lr
        if update == n:
            return self.min_lr
        phase = (update - start) / (n - start)
        return self.min_lr + (self.peak_lr - self.min_lr) * (0.5 * (1 + math.cos(math.pi * phase)))
