"""CH19: an explicit teaching AdamW for dense FP32/FP64 parameters.

We keep the two moments and the step for each active parameter, and decouple weight decay from the gradient.
We do not rely on torch.optim.AdamW to compute the update. We check all candidates before
fixing them; the extra memory cost is on purpose, for clarity, and is not a production optimization.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer


def _real(value: Any, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f"invalid {name}")
    return result


def _options(group: dict) -> tuple[float, float, float, float, float]:
    # we reject AMSGrad, fused or maximize modes instead of silently ignoring them.
    if set(group) - {"params", "lr", "betas", "eps", "weight_decay", "initial_lr"}:
        raise ValueError("unsupported ReferenceAdamW parameter-group option")
    lr = _real(group["lr"], "lr")
    eps = _real(group["eps"], "eps", positive=True)
    wd = _real(group["weight_decay"], "weight_decay")
    betas = group["betas"]
    if not isinstance(betas, (tuple, list)) or len(betas) != 2:
        raise ValueError("betas must contain exactly two numbers")
    b1 = _real(betas[0], "beta1")
    b2 = _real(betas[1], "beta2")
    if b1 >= 1 or b2 >= 1:
        raise ValueError("betas must satisfy 0 <= beta < 1")
    if not math.isfinite(lr * wd):
        raise ValueError("lr * weight_decay is nonfinite")
    return lr, b1, b2, eps, wd


def _storage_key(p: Tensor) -> tuple[str, int]:
    return str(p.device), p.untyped_storage().data_ptr()


def _parameter(p: Any) -> None:
    if not isinstance(p, Tensor) or p.layout != torch.strided or p.dtype not in (torch.float32, torch.float64):
        raise TypeError("parameters must be dense FP32 or FP64 Tensor objects")
    if p.device.type == "meta" or not p.is_leaf or not p.is_contiguous() or p.numel() == 0:
        raise ValueError("parameters must be nonempty, materialized, contiguous leaf tensors")


def _unique_parameters(params: list[Tensor]) -> None:
    identities: set[int] = set()
    storages: set[tuple[str, int]] = set()
    for p in params:
        _parameter(p)
        key = _storage_key(p)
        if id(p) in identities or key in storages:
            # a tied parameter is registered once, not two updates to the same memory.
            raise ValueError("duplicate parameter or shared parameter storage")
        identities.add(id(p))
        storages.add(key)


def _finite(value: Tensor, name: str) -> None:
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} contains NaN or Inf")


def _compatible(value: Any, p: Tensor, name: str) -> None:
    if (not isinstance(value, Tensor) or value.layout != torch.strided
            or value.shape != p.shape or value.dtype != p.dtype or value.device != p.device):
        raise ValueError(f"{name} does not match parameter shape, dtype, device or dense layout")
    _finite(value, name)


class ReferenceAdamW(Optimizer):
    """An AdamW learner from the equations, with an independent step across each shared parameter.

    It supports the usual parameter groups and Optimizer interface. It does not support
    AMP, sparse, fused or differentiable updates. A parameter with no gradient
    skips the whole step (including weight decay), unlike an explicit zero gradient.
    State: step (int), and exp_avg and exp_avg_sq in the parameter's precision and on its device.
    """

    def __init__(self, params, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01):
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        _options(defaults)
        super().__init__(params, defaults)

    def add_param_group(self, param_group: dict) -> None:
        """Check for repeated parameters and the group options before registering them."""
        if not isinstance(param_group, dict) or "params" not in param_group:
            raise TypeError("parameter group must be a dict containing params")
        group = dict(param_group)
        supplied = group["params"]
        if isinstance(supplied, Tensor):
            supplied = [supplied]
        elif isinstance(supplied, (set, frozenset)):
            raise TypeError("parameter group cannot be an unordered set")
        else:
            supplied = list(supplied)
        if not supplied:
            raise ValueError("parameter group cannot be empty")
        group["params"] = supplied
        for name, value in self.defaults.items():
            group.setdefault(name, value)
        _options(group)
        existing = [p for old in self.param_groups for p in old["params"]]
        _unique_parameters(existing + supplied)
        super().add_param_group(group)

    @staticmethod
    def _old_state(p: Tensor, state: dict | None) -> tuple[int, Tensor, Tensor]:
        if state is None or (isinstance(state, dict) and not state):
            return 0, torch.zeros_like(p), torch.zeros_like(p)
        if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("invalid AdamW state fields")
        step = state["step"]
        if type(step) is not int or step <= 0:
            raise ValueError("state step must be a positive integer")
        m, v = state["exp_avg"], state["exp_avg_sq"]
        _compatible(m, p, "exp_avg")
        _compatible(v, p, "exp_avg_sq")
        if (v < 0).any().item():
            raise ValueError("exp_avg_sq must be nonnegative")
        return step, m, v

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None):
        """Compute the candidates, then fix them only after the whole step's check succeeds.

        We promise no recovery on a hardware fault or a closure error; the check prevents
        a partial update caused by an invalid gradient/state/candidate in the normal path.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if not self.param_groups or any(not g["params"] for g in self.param_groups):
            raise ValueError("optimizer must have nonempty parameter groups")
        _unique_parameters([p for group in self.param_groups for p in group["params"]])
        candidates = []
        # no change to any weight or moment, or even lazy state creation, before the candidates succeed.
        for group in self.param_groups:
            lr, b1, b2, eps, wd = _options(group)
            for p in group["params"]:
                _finite(p, "parameter")
                grad = p.grad
                state = self.state.get(p)
                if grad is None:
                    if state is not None:
                        self._old_state(p, state)
                    continue
                _compatible(grad, p, "gradient")
                old_step, old_m, old_v = self._old_state(p, state)
                k = old_step + 1
                # the first and second moment equations (lerp = β1*m + (1-β1)*g).
                m = old_m.clone().lerp_(grad, 1 - b1)
                v = old_v.clone().mul_(b2).addcmul_(grad, grad, value=1 - b2)
                _finite(m, "first moment candidate")
                _finite(v, "second moment candidate")
                if (v < 0).any().item():
                    raise ValueError("second moment candidate must be nonnegative")
                # bias correction of the two moments; eps outside the root.
                bias1 = 1 - b1**k
                bias2 = 1 - b2**k
                step_size = lr / bias1
                if not math.isfinite(step_size):
                    raise ValueError("AdamW step size is nonfinite")
                denom = (v.sqrt() / math.sqrt(bias2)).add_(eps)
                _finite(denom, "AdamW denominator")
                if (denom <= 0).any().item():
                    raise ValueError("AdamW denominator must be positive")
                # decay independent of g, then we subtract the adaptive update.
                candidate = p.clone().mul_(1 - lr * wd).addcdiv_(m, denom, value=-step_size)
                _finite(candidate, "parameter candidate")
                candidates.append((p, candidate, {"step": k, "exp_avg": m, "exp_avg_sq": v}))

        for p, candidate, state in candidates:
            p.copy_(candidate)
            self.state[p] = state
        return loss
