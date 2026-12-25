"""CH20: target-weighted accumulation, with optional clipping and scaling."""
from __future__ import annotations
from collections.abc import Iterable, Sized
from dataclasses import dataclass
from itertools import islice
import math
import torch
from torch.utils.data import DataLoader
from .adamw import ReferenceAdamW
from .amp_packed import mixed_packed_batch_nll
from .gradients import global_grad_norm, clip_grad_norm_
from .lr_schedule import WarmupCosineSchedule
from .packed_data import PackedBatch, PackedDataset
from .packed_decoder import PackedDecoderLM
from .precision import PrecisionPolicy, LossScaler
from .pretrain_steps import (
    _ownership, _batch, _finite_params, _temporary_mode, _loss,
    _preflight_batches, _row_budget, _consume_rows,
)


@dataclass(frozen=True)
class WindowMetrics:
    attempt: int
    update: int | None                 # None = a skipped window
    lr: float                          # a candidate rate; not fixed if we skip
    micro_batches: int
    processed_micro_batches: int       # batches we got an NLL for
    target_count: int                  # the planned window's targets
    sum_nll: float | None              # None when forward did not complete
    mean_nll: float | None
    grad_norm: float | None            # after unscale and before clipping
    clipped_grad_norm: float | None
    scale_before: float
    scale_after: float
    skipped: bool
    skip_reason: str | None


@dataclass(frozen=True)
class AccumulationEpochMetrics:
    windows: tuple[WindowMetrics, ...]
    attempted_windows: int
    successful_updates: int
    skipped_windows: int
    target_count: int
    updated_target_count: int
    skipped_target_count: int
    sum_nll: float                     # successful windows only
    mean_nll: float | None              # its denominator is updated_target_count
    first_update: int | None
    last_update: int | None


def _positive_norm(value) -> float:
    if type(value) not in (int, float):
        raise ValueError("max_grad_norm must be finite and positive")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("max_grad_norm must be finite and positive") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("max_grad_norm must be finite and positive")
    return value


def _is_numeric_error(exc: BaseException) -> bool:
    if isinstance(exc, (FloatingPointError, OverflowError)):
        return True
    # CH18/19 reject non-finite values with ValueError; we do not hide shape errors.
    if isinstance(exc, ValueError):
        message = str(exc).lower()
        return any(part in message for part in ("nonfinite", "nan or inf", "must be finite"))
    return False


class AccumulationEngine:
    """The train window engine with ReferenceAdamW, which checks the candidates before fixing them.

    AMP keeps the weights in FP32. FP16 uses LossScaler; passing a scaler is allowed
    with fp32/fp64 to test the scaling path on CPU, not to simulate the FP16 range.
    BF16 without a scaler. We promise no rollback for hardware faults while copying parameters.
    The counters alone are not enough to resume the optimizer/loader state.
    """

    def __init__(self, model: PackedDecoderLM, optimizer: ReferenceAdamW,
                 schedule: WarmupCosineSchedule, *, accumulation_steps: int = 1,
                 max_grad_norm: float | None = None,
                 precision: PrecisionPolicy | str = "fp32",
                 scaler: LossScaler | None = None, completed_updates: int = 0,
                 attempted_windows: int = 0):
        if type(optimizer) is not ReferenceAdamW:
            raise TypeError("CH20 requires ReferenceAdamW with checked candidate commits")
        _ownership(model, optimizer)
        if not isinstance(schedule, WarmupCosineSchedule):
            raise TypeError("expected WarmupCosineSchedule")
        if type(accumulation_steps) is not int or accumulation_steps <= 0:
            raise ValueError("accumulation_steps must be a positive integer")
        if type(completed_updates) is not int or not 0 <= completed_updates <= schedule.total_steps:
            raise ValueError("completed_updates outside schedule")
        if type(attempted_windows) is not int or attempted_windows < completed_updates:
            raise ValueError("attempted_windows must be >= completed_updates")
        if isinstance(precision, str):
            precision = PrecisionPolicy(precision)
        if not isinstance(precision, PrecisionPolicy):
            raise TypeError("expected PrecisionPolicy or named mode")
        precision.validate_parameters(tuple(model.parameters()))
        if scaler is not None and type(scaler) is not LossScaler:
            raise TypeError("expected LossScaler")
        if precision.mode == "bf16" and scaler is not None:
            raise ValueError("BF16 path does not use loss scaling")
        if precision.requires_scaling and scaler is None:
            scaler = LossScaler()
        self.model, self.optimizer, self.schedule = model, optimizer, schedule
        self.precision, self.scaler = precision, scaler
        self.accumulation_steps = accumulation_steps
        self.max_grad_norm = None if max_grad_norm is None else _positive_norm(max_grad_norm)
        self._completed_updates, self._attempted_windows = completed_updates, attempted_windows

    @property
    def completed_updates(self) -> int:
        return self._completed_updates

    @property
    def attempted_windows(self) -> int:
        return self._attempted_windows

    @property
    def loss_scale(self) -> float:
        return 1.0 if self.scaler is None else self.scaler.scale

    def train_window(self, batches: Iterable[PackedBatch]) -> WindowMetrics:
        """The window loss sum_i NLL_i / sum_i n_i, then one update or one skip.

        The input is a bounded iterable; we check each batch before clearing the gradients.
        """
        # we do not load an unbounded iterable in full by mistake.
        window = tuple(islice(batches, self.accumulation_steps + 1))
        if not 1 <= len(window) <= self.accumulation_steps:
            raise ValueError("window must contain 1..accumulation_steps microbatches")
        next_update = self.completed_updates + 1
        lr = self.schedule.lr_at(next_update)
        params = _ownership(self.model, self.optimizer)
        self.precision.validate_parameters(tuple(self.model.parameters()))
        if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            raise RuntimeError("train_window requires autograd enabled")
        for batch in window:
            _batch(batch, self.model, "train")
        _finite_params(self.model.parameters())
        target_count = sum(batch.target_count for batch in window)
        if target_count <= 0:
            raise ValueError("window requires valid targets")

        attempt = self.attempted_windows + 1
        scale_before = self.loss_scale
        sums: list[float] = []
        grad_norm, clipped_norm = None, None
        stage = "forward/backward"
        old_lrs = tuple(group["lr"] for group in self.optimizer.param_groups)
        self.optimizer.zero_grad(set_to_none=True)
        try:
            with _temporary_mode(self.model, training=True):
                for batch in window:
                    if self.precision.autocast_dtype is None:
                        total, count, nll = _loss(self.model, batch)
                    else:
                        total, count = mixed_packed_batch_nll(self.model, batch, self.precision)
                        nll = float(total.detach().item())
                        if count != batch.target_count or count <= 0:
                            raise RuntimeError("inconsistent target count")
                        if total.ndim != 0 or not math.isfinite(nll) or nll < 0:
                            raise FloatingPointError("nonfinite or invalid NLL")
                    sums.append(nll)
                    # each microbatch contributes with weight n_i/N. We do not divide by the number of batches.
                    contribution = total / target_count
                    if self.scaler is not None:
                        contribution = self.scaler.scale_loss(contribution)
                        if not torch.isfinite(contribution).item():
                            raise FloatingPointError("nonfinite scaled loss")
                    contribution.backward()

                stage = "unscale/gradient validation"
                if self.scaler is not None and not self.scaler.unscale_(params, require_all=True):
                    raise FloatingPointError("nonfinite scaled or unscaled gradient")
                stage = "gradient norm/clipping"
                # unscale once before computing the norm and clipping it.
                if self.max_grad_norm is None:
                    grad_norm = global_grad_norm(params, require_all=True)
                    clipped_norm = grad_norm
                else:
                    grad_norm = clip_grad_norm_(params, self.max_grad_norm, require_all=True)
                    clipped_norm = global_grad_norm(params, require_all=True)
                stage = "optimizer candidate"
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                self.optimizer.step()
                # all candidates are checked before they are fixed in ReferenceAdamW.
        except BaseException as exc:
            for group, previous in zip(self.optimizer.param_groups, old_lrs):
                group["lr"] = previous
            self.optimizer.zero_grad(set_to_none=True)
            if not _is_numeric_error(exc):
                raise
            if self.scaler is not None:
                self.scaler.update(found_inf=True)
            self._attempted_windows = attempt
            complete = len(sums) == len(window)
            nll = math.fsum(sums) if complete else None
            return WindowMetrics(attempt, None, lr, len(window), len(sums), target_count,
                                 nll, None if nll is None else nll / target_count,
                                 grad_norm, clipped_norm, scale_before, self.loss_scale,
                                 True, f"{stage}: {exc}")

        if self.scaler is not None:
            self.scaler.update(found_inf=False)
        self._completed_updates = next_update
        self._attempted_windows = attempt
        nll = math.fsum(sums)
        return WindowMetrics(attempt, next_update, lr, len(window), len(sums), target_count,
                             nll, nll / target_count, grad_norm, clipped_norm,
                             scale_before, self.loss_scale, False, None)

    def train_epoch(self, loader: Iterable[PackedBatch]) -> AccumulationEpochMetrics:
        """A Sized epoch, a real tail, and each window counted once even if we skip it.

        The budget assumes every window succeeds before starting. If we skip a window
        we do not redo it automatically; an LR step stays unused. Iterable errors after
        successful updates are not rolled back, but they are not reported as a complete epoch.
        """
        if not isinstance(loader, Sized):
            raise TypeError("train_epoch requires sized iterable")
        expected = len(loader)
        if expected <= 0:
            raise ValueError("empty training epoch")
        windows_needed = (expected + self.accumulation_steps - 1) // self.accumulation_steps
        if self.completed_updates + windows_needed > self.schedule.total_steps:
            raise ValueError("remaining schedule cannot fit every possible window update")
        _preflight_batches(loader, "train", self.model)
        remaining = _row_budget(loader)
        results = []
        window = []
        seen = 0
        for batch in loader:
            if seen == expected:
                raise RuntimeError("loader yielded more than len(loader)")
            _consume_rows(remaining, batch)
            window.append(batch)
            seen += 1
            if len(window) == self.accumulation_steps:
                results.append(self.train_window(window))
                window.clear()
        if seen != expected:
            raise RuntimeError("loader yielded fewer than len(loader)")
        if remaining:
            raise RuntimeError("loader omitted dataset rows")
        if window:
            results.append(self.train_window(window))
        successes = [result for result in results if not result.skipped]
        updated_targets = sum(result.target_count for result in successes)
        target_count = sum(result.target_count for result in results)
        if isinstance(loader, DataLoader) and isinstance(loader.dataset, PackedDataset):
            if target_count != loader.dataset.target_count:
                raise RuntimeError("epoch target count disagrees with dataset")
        nll = math.fsum(result.sum_nll for result in successes)
        return AccumulationEpochMetrics(
            tuple(results), len(results), len(successes), len(results) - len(successes),
            target_count, updated_targets, target_count - updated_targets,
            nll, nll / updated_targets if updated_targets else None,
            successes[0].update if successes else None, successes[-1].update if successes else None,
        )
