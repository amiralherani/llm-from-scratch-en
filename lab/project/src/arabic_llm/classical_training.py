"""CH11: training and evaluating the classical model; reusable units."""
from __future__ import annotations

from collections.abc import Iterable
import math

import torch

from .bigram import next_token_nll
from .classical_decoder import ClassicalDecoderLM
from .tensor_batch import NextTokenBatch, validate_batch
from .tokenizer import ByteBPETokenizer


def masked_next_token_nll(
    logits: torch.Tensor, labels: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """The NLL sum over the targets that are not -100, and their count; reusing the CH05 function.

    We apply no separate Softmax and do not remove PAD/BOS from the distribution's denominator.
    Checking the content of a CH04 batch (including forbidding PAD/BOS as targets) happens before the call.
    """
    return next_token_nll(logits, labels)


def _check_model(model: ClassicalDecoderLM) -> None:
    if not isinstance(model, ClassicalDecoderLM):
        raise TypeError("expected ClassicalDecoderLM")
    if model.config.pad_id != ByteBPETokenizer.PAD_ID:
        raise ValueError("model pad_id must match CH04 reserved PAD ID")


def _checked_targets(model: ClassicalDecoderLM, batch: NextTokenBatch) -> torch.Tensor:
    validate_batch(batch, max_context=model.config.max_context)
    if batch.vocab_size != model.config.vocab_size:
        raise ValueError("batch vocabulary size does not match model")
    if batch.input_ids.device != model.token_embedding.weight.device:
        raise ValueError("model and batch must be on the same device")
    return batch.labels[batch.valid_mask]


def _checked_nll(
    model: ClassicalDecoderLM, batch: NextTokenBatch, targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    logits = model(batch.input_ids, valid_mask=batch.valid_mask)
    nll_sum, count = masked_next_token_nll(logits, batch.labels)
    if count != targets.numel() or count <= 0:
        raise RuntimeError("loss and batch disagree on valid target count")
    return logits, nll_sum, count


def _training_modes(model: ClassicalDecoderLM) -> list[tuple[torch.nn.Module, bool]]:
    # keep even sub-units with different modes at the caller.
    return [(module, module.training) for module in model.modules()]


def _restore_modes(modes: list[tuple[torch.nn.Module, bool]]) -> None:
    for module, training in modes:
        module.training = training


def _mean_nll(losses: list[float], count: int) -> tuple[float, float]:
    if count <= 0:
        raise ValueError("at least one valid target is required")
    nll_sum = math.fsum(losses)
    mean_nll = nll_sum / count
    if not math.isfinite(nll_sum) or not math.isfinite(mean_nll):
        raise ValueError("nonfinite NLL")
    return nll_sum, mean_nll


@torch.no_grad()
def evaluate_classical(
    model: ClassicalDecoderLM, batches: Iterable[NextTokenBatch],
) -> dict[str, float | int]:
    """A fixed measurement of the weights: the sum of the target losses divided by the sum of their count.

    No update or zeroing of the gradients, and no lasting change to the units' modes.
    """
    _check_model(model)
    modes = _training_modes(model)
    losses: list[float] = []
    targets_seen = correct = 0
    model.eval()
    try:
        for batch in batches:
            targets = _checked_targets(model, batch)
            logits, nll_sum, count = _checked_nll(model, batch, targets)
            predicted = logits.argmax(dim=-1)[batch.valid_mask]
            correct += int((predicted == targets).sum().item())
            targets_seen += count
            losses.append(float(nll_sum.item()))
        total, mean = _mean_nll(losses, targets_seen)
        try:
            perplexity = math.exp(mean)
        except OverflowError as exc:
            raise ValueError("nonfinite perplexity") from exc
        if not math.isfinite(perplexity):
            raise ValueError("nonfinite perplexity")
        return {
            "nll_sum": total,
            "target_tokens": targets_seen,
            "mean_nll": mean,
            "perplexity": perplexity,
            "top1_accuracy": correct / targets_seen,
        }
    finally:
        _restore_modes(modes)


def _gradient_clip_value(gradient_clip: float | None) -> float | None:
    if gradient_clip is None:
        return None
    if (type(gradient_clip) not in (float, int)
            or not math.isfinite(gradient_clip) or gradient_clip <= 0):
        raise ValueError("gradient_clip must be None or a finite positive number")
    return float(gradient_clip)


def _trainable_params(
    model: ClassicalDecoderLM, optimizer: torch.optim.Optimizer,
) -> list[torch.nn.Parameter]:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("expected a torch optimizer")
    params = [p for p in model.parameters() if p.requires_grad]
    opt_params = [p for group in optimizer.param_groups for p in group["params"]]
    if (not params or len(params) != len(opt_params)
            or {id(p) for p in params} != {id(p) for p in opt_params}):
        raise ValueError("optimizer must cover exactly the model's trainable parameters")
    return params


def train_classical_epoch(
    model: ClassicalDecoderLM, batches: Iterable[NextTokenBatch],
    optimizer: torch.optim.Optimizer, *, gradient_clip: float | None = 1.0,
) -> dict[str, float | int]:
    """One training pass: one update per batch; it does not choose or split the batches.

    mean_nll is the mean over the prediction targets *before* each batch's update, not an evaluation of the end weights.
    gradient_norm_* are statistics of the overall L2 norm before clipping. No automatic restoring
    of the optimizer's state when an update fails; training stops with an explicit error.
    """
    _check_model(model)
    clip = _gradient_clip_value(gradient_clip)
    params = _trainable_params(model, optimizer)
    modes = _training_modes(model)
    losses: list[float] = []
    norms: list[float] = []
    targets_seen = steps = clipped_steps = 0
    model.train()
    try:
        for batch in batches:
            targets = _checked_targets(model, batch)
            optimizer.zero_grad(set_to_none=True)
            _, nll_sum, count = _checked_nll(model, batch, targets)
            loss = nll_sum / count
            if not torch.isfinite(loss).item():
                raise ValueError("nonfinite training loss")
            observed = float(nll_sum.detach().item())
            loss.backward()
            # check every parameter before touching the AdamW state.
            if any(p.grad is None or not torch.isfinite(p.grad).all().item()
                   for p in params):
                raise ValueError("missing or nonfinite gradient")
            if clip is not None:
                # PyTorch's function returns the norm before clipping.
                norm = torch.nn.utils.clip_grad_norm_(
                    params, max_norm=clip, error_if_nonfinite=True,
                )
                norm_value = float(norm.item())
                clipped_steps += int(norm_value > clip)
            else:
                # a reference computation without clipping; FP64 prevents a squaring overflow in FP32.
                norm_value = math.sqrt(math.fsum(
                    float(p.grad.detach().double().square().sum().item()) for p in params
                ))
            if not math.isfinite(norm_value):
                raise ValueError("nonfinite total gradient norm")
            if any(not torch.isfinite(p.grad).all().item() for p in params):
                raise ValueError("nonfinite gradient after clipping")
            optimizer.step()
            if any(not torch.isfinite(p).all().item() for p in params):
                raise ValueError("nonfinite parameter after optimizer step")
            losses.append(observed)
            norms.append(norm_value)
            targets_seen += count
            steps += 1
        total, mean = _mean_nll(losses, targets_seen)
        return {
            "nll_sum": total,
            "target_tokens": targets_seen,
            "mean_nll": mean,
            "optimizer_steps": steps,
            "gradient_norm_max": max(norms),
            "gradient_norm_mean": math.fsum(norms) / steps,
            "clipped_steps": clipped_steps,
        }
    except Exception:
        # do not let a partial or corrupt gradient be used by the caller after the error.
        optimizer.zero_grad(set_to_none=True)
        raise
    finally:
        _restore_modes(modes)
