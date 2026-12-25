"""CH26: DPO on answer pairs, with a fixed reference and FP32 computation.

We sum the log-probability of the answer tokens (including EOS), without length normalization.
The mean loss is measured over the number of pairs, not the number of tokens or the means of microbatches.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
import math

import torch
from torch import Tensor
import torch.nn.functional as F

from .accumulation import _is_numeric_error, _positive_norm
from .adamw import ReferenceAdamW
from .chat_batch import ChatBatch, chat_forward, validate_chat_batch
from .gradients import clip_grad_norm_, global_grad_norm
from .lr_schedule import WarmupCosineSchedule
from .packed_decoder import PackedDecoderLM
from .preference_data import PreferenceBatch, validate_preference_batch
from .pretrain_steps import _finite_params, _ownership, _parameters, _temporary_mode


def _beta(beta: float) -> float:
    if type(beta) not in (float, int):
        raise ValueError("beta must be a finite positive real")
    try:
        value = float(beta)
    except OverflowError as exc:
        raise ValueError("beta must be a finite positive real") from exc
    if value <= 0 or not math.isfinite(value):
        raise ValueError("beta must be a finite positive real")
    return value


def sequence_logprobs(logits: Tensor, batch: ChatBatch) -> Tensor:
    """[B,T,V] -> [B]; the sum of log π(y_t | x,y_<t) over the assistant targets."""
    validate_chat_batch(batch)
    if not isinstance(logits, Tensor):
        raise TypeError("expected logits Tensor")
    if logits.shape != (*batch.target_ids.shape, batch.vocab_size):
        raise ValueError("expected logits [B,T,V] matching chat batch")
    if logits.dtype not in (torch.float32, torch.float64):
        raise TypeError("DPO expects FP32 or FP64 logits")
    if logits.device != batch.target_ids.device or logits.layout != torch.strided:
        raise ValueError("logits and targets must be dense on the same device")
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("nonfinite logits, including ignored positions")
    mask = batch.assistant_candidate_mask
    if (mask.sum(dim=1) <= 0).any().item():
        raise ValueError("each completion must have at least one assistant target")
    # we prevent a gather of the padding ID -100; we do not change the original target tensor.
    safe_targets = batch.target_ids.masked_fill(~mask, 0)
    selected = F.log_softmax(logits, dim=-1).gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    answer_logps = selected.masked_fill(~mask, 0).sum(dim=-1)
    if not torch.isfinite(answer_logps).all().item() or (answer_logps > 0).any().item():
        raise FloatingPointError("nonfinite or positive completion log-probability")
    return answer_logps


@dataclass(frozen=True)
class DPOTerms:
    policy_chosen: Tensor       # [B]
    policy_rejected: Tensor     # [B]
    reference_chosen: Tensor    # [B], detached
    reference_rejected: Tensor  # [B], detached
    policy_gap: Tensor          # [B]
    reference_gap: Tensor       # [B]
    margin: Tensor              # [B], beta * (policy_gap - reference_gap)
    losses: Tensor              # [B], [-log sigmoid(margin)]


def dpo_terms(policy_chosen: Tensor, policy_rejected: Tensor, reference_chosen: Tensor,
              reference_rejected: Tensor, *, beta: float) -> DPOTerms:
    """An independent, testable mathematical core from four log-probability vectors."""
    beta = _beta(beta)
    arrays = (policy_chosen, policy_rejected, reference_chosen, reference_rejected)
    if not all(isinstance(arr, Tensor) for arr in arrays):
        raise TypeError("DPO log-probabilities must be tensors")
    if policy_chosen.ndim != 1 or policy_chosen.numel() == 0:
        raise ValueError("expected nonempty log-probability vectors [B]")
    if any(arr.shape != policy_chosen.shape or arr.device != policy_chosen.device
           or arr.dtype != policy_chosen.dtype or arr.layout != torch.strided for arr in arrays):
        raise ValueError("DPO vectors must share [B], dtype and device")
    if policy_chosen.dtype not in (torch.float32, torch.float64):
        raise TypeError("DPO vectors must be FP32 or FP64")
    if any(not torch.isfinite(arr).all().item() or (arr > 0).any().item() for arr in arrays):
        raise FloatingPointError("nonfinite or positive log-probability")
    # the reference is not a trained parameter even if a caller passes a Tensor that tracks gradients.
    reference_chosen, reference_rejected = reference_chosen.detach(), reference_rejected.detach()
    policy_gap = policy_chosen - policy_rejected
    reference_gap = reference_chosen - reference_rejected
    margin = beta * (policy_gap - reference_gap)
    # a numerically stable form; we do not compute sigmoid and then log directly.
    losses = -F.logsigmoid(margin)
    if not all(torch.isfinite(t).all().item() for t in (policy_gap, reference_gap, margin, losses)):
        raise FloatingPointError("nonfinite DPO reward margin or loss")
    return DPOTerms(policy_chosen, policy_rejected, reference_chosen, reference_rejected,
                    policy_gap, reference_gap, margin, losses)


def _check_models(policy: PackedDecoderLM, reference: PackedDecoderLM) -> None:
    if not isinstance(reference, PackedDecoderLM) or policy is reference:
        raise ValueError("DPO requires a distinct reference model")
    trainable = _parameters(policy)
    pp, rp = tuple(policy.parameters()), tuple(reference.parameters())
    if policy.config != reference.config or policy.backend != reference.backend:
        raise ValueError("policy/reference configuration or backend mismatch")
    if any(p.dtype != torch.float32 for p in pp):
        raise ValueError("DPO model parameters must be FP32")
    if len(pp) != len(rp) or any(p.shape != r.shape or p.dtype != r.dtype
                               or p.device != r.device or r.layout != torch.strided
                               for p, r in zip(pp, rp)):
        raise ValueError("policy/reference parameter layout mismatch")
    if any(r.requires_grad or r.grad is not None for r in rp):
        raise ValueError("DPO reference must be fully frozen, with no gradients")
    if any(module.training for module in reference.modules()):
        raise ValueError("DPO reference must remain in eval mode")
    # the comparison is not satisfied by the Parameter's identity alone; reject shared storage too.
    def storages(model):
        return {(t.device, t.untyped_storage().data_ptr()) for t in
                (*model.parameters(), *model.buffers()) if t.numel()}
    if storages(policy) & storages(reference):
        raise ValueError("policy and reference must not share tensor storage")
    if torch.is_autocast_enabled(trainable[0].device.type):
        raise ValueError("DPO reference path does not support autocast")
    _finite_params(pp)
    _finite_params(rp)


def _check_batch(policy: PackedDecoderLM, batch: PreferenceBatch) -> None:
    validate_preference_batch(batch, max_context=policy.config.context_length)
    for branch in (batch.chosen, batch.rejected):
        if branch.vocab_size != policy.config.vocab_size:
            raise ValueError("preference vocabulary does not match model")
        if branch.input_ids.device != policy.token_embedding.weight.device:
            raise ValueError("model and preference batch must be on same device")


def _batch_terms(policy: PackedDecoderLM, reference: PackedDecoderLM,
                 batch: PreferenceBatch, *, beta: float) -> DPOTerms:
    # independent passes for the two branches: no leak between answers of different lengths.
    with torch.no_grad():
        rc = sequence_logprobs(chat_forward(reference, batch.chosen), batch.chosen)
        rr = sequence_logprobs(chat_forward(reference, batch.rejected), batch.rejected)
    pc = sequence_logprobs(chat_forward(policy, batch.chosen), batch.chosen)
    pr = sequence_logprobs(chat_forward(policy, batch.rejected), batch.rejected)
    return dpo_terms(pc, pr, rc, rr, beta=beta)


@dataclass(frozen=True)
class DPOMetrics:
    pair_count: int
    sum_loss: float
    mean_loss: float
    mean_margin: float
    accuracy: float                # P(margin>0) + 0.5 P(margin==0)
    chosen_win_count: int
    tie_count: int
    mean_policy_gap: float
    mean_reference_gap: float
    mean_policy_chosen_logp: float
    mean_policy_rejected_logp: float
    mean_reference_chosen_logp: float
    mean_reference_rejected_logp: float
    batches: int

    @property
    def reward_accuracy(self) -> float:
        return self.accuracy


def evaluate_dpo(policy: PackedDecoderLM, reference: PackedDecoderLM,
                 batches: Iterable[PreferenceBatch], *, beta: float) -> DPOMetrics:
    """Evaluation at fixed weights; the statistics are summed over the pairs, not the batches."""
    beta = _beta(beta)
    _check_models(policy, reference)
    fields = ("losses", "margin", "policy_gap", "reference_gap", "policy_chosen",
              "policy_rejected", "reference_chosen", "reference_rejected")
    values: dict[str, list[float]] = {name: [] for name in fields}
    pair_count = wins = ties = batch_count = 0
    with torch.no_grad(), _temporary_mode(policy, training=False):
        for batch in batches:
            _check_batch(policy, batch)
            terms = _batch_terms(policy, reference, batch, beta=beta)
            if terms.losses.numel() != batch.pair_count:
                raise RuntimeError("DPO pair count drift")
            pair_count += batch.pair_count
            batch_count += 1
            wins += int(terms.margin.gt(0).sum().item())
            ties += int(terms.margin.eq(0).sum().item())
            for name in fields:
                # the numeric sum for the report away from the gradient graph, in Python/FP64 precision.
                values[name].extend(getattr(terms, name).detach().cpu().tolist())
    if not pair_count:
        raise ValueError("empty DPO evaluation")
    sums = {name: math.fsum(vals) for name, vals in values.items()}
    mean = {name: total / pair_count for name, total in sums.items()}
    if not all(math.isfinite(v) for v in sums.values()):
        raise FloatingPointError("nonfinite DPO metric")
    return DPOMetrics(pair_count, sums["losses"], mean["losses"], mean["margin"],
                      (wins + 0.5 * ties) / pair_count, wins, ties,
                      mean["policy_gap"], mean["reference_gap"],
                      mean["policy_chosen"], mean["policy_rejected"],
                      mean["reference_chosen"], mean["reference_rejected"], batch_count)


@dataclass(frozen=True)
class DPOWindowMetrics:
    attempt: int
    update: int | None
    lr: float
    micro_batches: int
    processed_micro_batches: int
    pair_count: int
    sum_loss: float | None
    mean_loss: float | None
    grad_norm: float | None
    clipped_grad_norm: float | None
    skipped: bool
    skip_reason: str | None


class DPOTrainer:
    """One window: the gradient of the sum of the pair losses / their count, then AdamW.

    We do not use the SFT optimizer's state or gradient scaling. The optimizer rejects non-finite
    candidates before writing the parameters. No guarantee of rollback after a hardware fault while copying.
    """
    def __init__(self, policy: PackedDecoderLM, reference: PackedDecoderLM,
                 optimizer: ReferenceAdamW, schedule: WarmupCosineSchedule, *, beta: float,
                 accumulation_steps: int = 1, max_grad_norm: float | None = None):
        if type(optimizer) is not ReferenceAdamW:
            raise TypeError("DPO requires ReferenceAdamW")
        _check_models(policy, reference)
        _ownership(policy, optimizer)
        if optimizer.state:
            raise ValueError("DPO requires a fresh optimizer without SFT state")
        if not isinstance(schedule, WarmupCosineSchedule):
            raise TypeError("expected WarmupCosineSchedule")
        if type(accumulation_steps) is not int or accumulation_steps <= 0:
            raise ValueError("accumulation_steps must be a positive integer")
        self.policy, self.reference = policy, reference
        self.optimizer, self.schedule = optimizer, schedule
        self.beta = _beta(beta)
        self.accumulation_steps = accumulation_steps
        self.max_grad_norm = None if max_grad_norm is None else _positive_norm(max_grad_norm)
        self._completed_updates = self._attempted_windows = 0

    @property
    def completed_updates(self) -> int:
        return self._completed_updates

    @property
    def attempted_windows(self) -> int:
        return self._attempted_windows

    def train_window(self, batches: Iterable[PreferenceBatch]) -> DPOWindowMetrics:
        window = tuple(islice(batches, self.accumulation_steps + 1))
        if not 1 <= len(window) <= self.accumulation_steps:
            raise ValueError("window must contain 1..accumulation_steps microbatches")
        next_update = self.completed_updates + 1
        lr = self.schedule.lr_at(next_update)
        _check_models(self.policy, self.reference)
        params = _ownership(self.policy, self.optimizer)
        if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            raise RuntimeError("DPO training requires autograd")
        for batch in window:
            _check_batch(self.policy, batch)
        pair_count = sum(batch.pair_count for batch in window)
        if pair_count <= 0:
            raise ValueError("DPO window requires pairs")

        attempt = self.attempted_windows + 1
        values: list[float] = []
        processed = 0
        grad_norm = clipped_norm = None
        stage = "forward/backward"
        old_lrs = tuple(group["lr"] for group in self.optimizer.param_groups)
        self.optimizer.zero_grad(set_to_none=True)
        try:
            with _temporary_mode(self.policy, training=True):
                for batch in window:
                    terms = _batch_terms(self.policy, self.reference, batch, beta=self.beta)
                    if terms.losses.numel() != batch.pair_count:
                        raise RuntimeError("DPO pair count drift")
                    total = terms.losses.sum()
                    if not torch.isfinite(total).item():
                        raise FloatingPointError("nonfinite DPO loss sum")
                    values.extend(terms.losses.detach().cpu().tolist())
                    processed += 1
                    (total / pair_count).backward()
                stage = "gradient norm/clipping"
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
        except BaseException as exc:
            for group, previous in zip(self.optimizer.param_groups, old_lrs):
                group["lr"] = previous
            self.optimizer.zero_grad(set_to_none=True)
            if not _is_numeric_error(exc):
                raise
            self._attempted_windows = attempt
            summed = math.fsum(values) if processed == len(window) else None
            return DPOWindowMetrics(attempt, None, lr, len(window), processed, pair_count,
                                    summed, None if summed is None else summed / pair_count,
                                    grad_norm, clipped_norm, True, f"{stage}: {exc}")

        self._completed_updates, self._attempted_windows = next_update, attempt
        summed = math.fsum(values)
        return DPOWindowMetrics(attempt, next_update, lr, len(window), processed, pair_count,
                                summed, summed / pair_count, grad_norm, clipped_norm, False, None)
