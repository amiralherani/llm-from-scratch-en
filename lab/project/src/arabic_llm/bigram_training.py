"""Bigram training and evaluation with the CH04 targets, and an independent Unigram baseline."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch

from .bigram import BigramLM, next_token_nll
from .tensor_batch import NextTokenBatch, validate_batch


def _positive_real(value: float, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _checked_targets(batch: NextTokenBatch, vocab_size: int) -> torch.Tensor:
    validate_batch(batch)
    if batch.vocab_size != vocab_size:
        raise ValueError("batch vocabulary size does not match model")
    return batch.labels[batch.valid_mask]


def _evaluation_metrics(
    nll_sum: float, target_tokens: int, correct: int,
) -> dict[str, float | int]:
    if target_tokens <= 0:
        raise ValueError("evaluation requires at least one target token")
    mean_nll = nll_sum / target_tokens
    try:
        perplexity = math.exp(mean_nll)
    except OverflowError as exc:
        raise ValueError("nonfinite perplexity") from exc
    if not all(math.isfinite(v) for v in (nll_sum, mean_nll, perplexity)):
        raise ValueError("nonfinite evaluation metric")
    return {
        "nll_sum": nll_sum,
        "target_tokens": target_tokens,
        "mean_nll": mean_nll,
        "perplexity": perplexity,
        "top1_accuracy": correct / target_tokens,
    }


@torch.no_grad()
def evaluate_bigram(
    model: BigramLM, batches: Iterable[NextTokenBatch],
) -> dict[str, float | int]:
    """Measuring a whole set: the NLL sum divided by the number of real targets.

    It changes no weights or gradients, and restores the model's previous mode even on an error.
    """
    if not isinstance(model, BigramLM):
        raise TypeError("expected BigramLM")
    was_training = model.training
    losses: list[float] = []
    targets_seen = correct = 0
    model.eval()
    try:
        for batch in batches:
            targets = _checked_targets(batch, model.vocab_size)
            logits = model(batch.input_ids)
            nll_sum, count = next_token_nll(logits, batch.labels)
            if count != targets.numel():
                raise RuntimeError("loss and batch disagree on valid target count")
            loss = float(nll_sum.item())
            if not math.isfinite(loss):
                raise ValueError("nonfinite evaluation loss")
            losses.append(loss)
            targets_seen += count
            predicted = logits.argmax(dim=-1)[batch.valid_mask]
            correct += int((predicted == targets).sum().item())
        return _evaluation_metrics(math.fsum(losses), targets_seen, correct)
    finally:
        model.train(was_training)


def train_bigram_epoch(
    model: BigramLM,
    batches: Iterable[NextTokenBatch],
    optimizer: torch.optim.Optimizer,
    *,
    gradient_clip: float | None = None,
) -> dict[str, float | int]:
    """Update Bigram once per batch; the caller must supply training batches only.

    The mean loss of this epoch is computed from the predictions before each update, so it does not
    necessarily equal an evaluation of the weights at the end of the epoch. No tuning is done on validation data here.
    """
    if not isinstance(model, BigramLM):
        raise TypeError("expected BigramLM")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("expected a torch optimizer")
    if gradient_clip is not None:
        gradient_clip = _positive_real(gradient_clip, "gradient_clip")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer_params = [p for group in optimizer.param_groups for p in group["params"]]
    if not params or {id(p) for p in params} != {id(p) for p in optimizer_params} or (
        len(optimizer_params) != len(params)
    ):
        raise ValueError("optimizer must cover exactly the model's trainable parameters")
    was_training = model.training
    losses: list[float] = []
    targets_seen = steps = 0
    model.train()
    try:
        for batch in batches:
            targets = _checked_targets(batch, model.vocab_size)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch.input_ids)
            nll_sum, count = next_token_nll(logits, batch.labels)
            if count != targets.numel() or count <= 0:
                raise RuntimeError("loss and batch disagree on valid target count")
            # dividing by the number of valid targets, not B*T, which includes padding.
            loss = nll_sum / count
            scalar_nll_sum = float(nll_sum.detach().item())
            if not math.isfinite(scalar_nll_sum) or not torch.isfinite(loss).item():
                raise ValueError("nonfinite training loss")
            loss.backward()
            for param in params:
                if param.grad is None or not torch.isfinite(param.grad).all().item():
                    optimizer.zero_grad(set_to_none=True)
                    raise ValueError("missing or nonfinite gradient")
            if gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    params, max_norm=gradient_clip, error_if_nonfinite=True,
                )
            optimizer.step()
            if any(not torch.isfinite(p).all().item() for p in params):
                # we do not continue after an invalid update; we do not promise to restore the optimizer's state.
                raise ValueError("nonfinite parameter after optimizer step")
            targets_seen += count
            losses.append(scalar_nll_sum)
            steps += 1
        if targets_seen <= 0:
            raise ValueError("training requires at least one target token")
        nll_total = math.fsum(losses)
        return {
            "nll_sum": nll_total,
            "target_tokens": targets_seen,
            "mean_nll": nll_total / targets_seen,
            "optimizer_steps": steps,
        }
    finally:
        model.train(was_training)


@torch.no_grad()
def unigram_log_probs(
    train_batches: Iterable[NextTokenBatch], vocab_size: int, alpha: float = 1.0,
) -> torch.Tensor:
    """An unconditional distribution from counting the Train targets only, with additive smoothing over all of V.

    p(j) = (c_j + alpha) / (sum(c) + alpha * V).
    Even IDs that never appeared get a positive probability; we return log(p) in float64
    on CPU. We do not use the input ID x and do not learn from the Val set.
    """
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    alpha = _positive_real(alpha, "alpha")
    counts = torch.zeros(vocab_size, dtype=torch.int64)
    targets_seen = 0
    for batch in train_batches:
        targets = _checked_targets(batch, vocab_size).cpu()
        counts += torch.bincount(targets, minlength=vocab_size)
        targets_seen += targets.numel()
    if targets_seen <= 0:
        raise ValueError("unigram requires at least one training target")
    if int(counts.sum().item()) != targets_seen or (counts < 0).any().item():
        raise ValueError("integer count overflow")
    # we normalize in the log domain to avoid an overflow of the sum of the weights.
    log_weights = (counts.to(dtype=torch.float64) + alpha).log()
    return log_weights - torch.logsumexp(log_weights, dim=0)


@torch.no_grad()
def evaluate_unigram(
    log_probs: torch.Tensor, batches: Iterable[NextTokenBatch],
) -> dict[str, float | int]:
    """Evaluate the baseline with the same NLL, PPL and accuracy, without updating it."""
    if not isinstance(log_probs, torch.Tensor) or log_probs.ndim != 1 or (
        log_probs.numel() <= 0 or not log_probs.is_floating_point()
    ):
        raise ValueError("expected floating vector of log probabilities [V]")
    if not torch.isfinite(log_probs).all().item():
        raise ValueError("log probabilities must be finite")
    norm = float(torch.logsumexp(log_probs.to(dtype=torch.float64), dim=0).item())
    if not math.isclose(norm, 0.0, abs_tol=1e-6):
        raise ValueError("log probabilities must describe a normalized distribution")
    vocab_size = log_probs.numel()
    best = int(log_probs.argmax().item())
    losses: list[float] = []
    targets_seen = correct = 0
    for batch in batches:
        targets = _checked_targets(batch, vocab_size).to(device=log_probs.device)
        losses.append(float(-log_probs[targets].sum(dtype=torch.float64).item()))
        targets_seen += targets.numel()
        correct += int((targets == best).sum().item())
    return _evaluation_metrics(math.fsum(losses), targets_seen, correct)
