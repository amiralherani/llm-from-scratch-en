"""CH23: counting the training positions and the logical tensor sizes (not the RSS peak)."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class WindowCost:
    """The valid targets are part of the B*T positions; padding does not enter the training loss."""

    micro_batches: int
    target_tokens: int
    padded_slots: int

    def __post_init__(self) -> None:
        if any(type(x) is not int or x <= 0 for x in
               (self.micro_batches, self.target_tokens, self.padded_slots)):
            raise ValueError("window cost requires positive integer counts")
        if not self.micro_batches <= self.target_tokens <= self.padded_slots:
            raise ValueError("invalid target/slot counts")

    @property
    def padding_slots(self) -> int:
        return self.padded_slots - self.target_tokens


def window_cost(batches) -> WindowCost:
    """Check the real train batches, then count the targets and positions before the timing."""
    from .packed_data import PackedBatch, validate_packed_batch

    n, targets, slots = 0, 0, 0
    for batch in batches:
        if not isinstance(batch, PackedBatch) or batch.split != "train":
            raise ValueError("profiling requires actual train batches only")
        validate_packed_batch(batch)
        n += 1
        count = int(batch.valid_mask.sum().item())
        if count != batch.target_count:
            raise ValueError("target count disagrees with valid mask")
        targets += count
        slots += batch.input_ids.numel()
    return WindowCost(n, targets, slots)


def measured_rates(costs, records, seconds: float):
    """Compute rates for complete windows only; do not attribute unprocessed positions to throughput."""
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("elapsed seconds must be finite and positive")
    costs, records = tuple(costs), tuple(records)
    if not costs or len(costs) != len(records):
        raise ValueError("cost and metric records must match")
    updates, targets, slots, micro_batches = 0, 0, 0, 0
    prev_attempt, prev_update = None, None
    for cost, result in zip(costs, records):
        if not isinstance(cost, WindowCost):
            raise TypeError("expected WindowCost")
        if (result.skipped or type(result.update) is not int or result.update <= 0 or
                type(result.attempt) is not int or result.attempt <= 0 or
                result.update > result.attempt):
            raise ValueError("throughput probe requires complete successful windows")
        if prev_attempt is not None and (result.attempt != prev_attempt + 1 or
                                         result.update != prev_update + 1):
            raise ValueError("profile windows must have contiguous clocks")
        if (result.target_count != cost.target_tokens or
                result.micro_batches != cost.micro_batches or
                result.processed_micro_batches != cost.micro_batches):
            raise ValueError("window throughput accounting mismatch")
        prev_attempt, prev_update = result.attempt, result.update
        updates += 1
        targets += cost.target_tokens
        slots += cost.padded_slots
        micro_batches += cost.micro_batches
    return {
        "successful_updates": updates,
        "target_tokens": targets,
        "padded_slots": slots,
        "padding_slots": slots - targets,
        "micro_batches": micro_batches,
        "target_fraction_of_slots": targets / slots,
        "target_tokens_per_second": targets / seconds,
        "padded_slots_per_second": slots / seconds,
        "updates_per_second": updates / seconds,
    }


def logical_training_tensor_bytes(model, optimizer):
    """Count the payload of the live components after a window; ignore the cache and Python."""
    import torch
    from .adamw import ReferenceAdamW

    if type(optimizer) is not ReferenceAdamW:
        raise TypeError("expected ReferenceAdamW")
    params = tuple(model.parameters())  # PyTorch does not repeat the same tied parameter.
    if not params:
        raise ValueError("model lacks parameters")
    owned = [p for group in optimizer.param_groups for p in group["params"]]
    if len(owned) != len(params) or {id(p) for p in owned} != {id(p) for p in params}:
        raise ValueError("optimizer/model parameter ownership mismatch")
    seen: set[tuple[str, int]] = set()

    def nbytes(tensor):
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
            raise ValueError("expected dense materialized tensor")
        if tensor.device.type == "meta" or not tensor.is_contiguous():
            raise ValueError("expected contiguous materialized tensor")
        # we claim no allocator size; we prevent counting shared memory twice.
        size = tensor.numel() * tensor.element_size()
        if size:
            key = str(tensor.device), tensor.untyped_storage().data_ptr()
            if key in seen:
                raise ValueError("tensor storage is shared between counted categories")
            seen.add(key)
        return size

    weights = gradients = m_bytes = v_bytes = state_steps = 0
    for p in params:
        weights += nbytes(p)
        if p.grad is not None:
            gradients += nbytes(p.grad)
        state = optimizer.state.get(p)
        if state:
            if (set(state) != {"step", "exp_avg", "exp_avg_sq"} or
                    type(state["step"]) is not int or state["step"] <= 0):
                raise ValueError("invalid AdamW state during memory accounting")
            for name in ("exp_avg", "exp_avg_sq"):
                if (state[name].shape != p.shape or state[name].dtype != p.dtype or
                        state[name].device != p.device):
                    raise ValueError("AdamW state tensor mismatch")
            m_bytes += nbytes(state["exp_avg"])
            v_bytes += nbytes(state["exp_avg_sq"])
            state_steps += 1
    buffers = sum(nbytes(b) for b in model.buffers())
    return {
        "parameter_elements": sum(p.numel() for p in params),
        "parameter_tensors": len(params),
        "weights_bytes": weights,
        "gradients_bytes": gradients,
        "adam_first_moment_bytes": m_bytes,
        "adam_second_moment_bytes": v_bytes,
        "adam_state_parameter_count": state_steps,
        "weight_gradient_adam_total_bytes": weights + gradients + m_bytes + v_bytes,
        "model_buffer_logical_bytes": buffers,
        "all_counted_tensor_bytes": weights + gradients + m_bytes + v_bytes + buffers,
    }
