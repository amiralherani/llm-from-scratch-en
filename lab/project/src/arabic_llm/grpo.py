"""CH28: the teaching GRPO core and one policy update from fixed samples.

We use per-token importance ratios, the mean over the tokens within each completion, then
the mean over the completions within each group, then the mean over the groups with different rewards.
Uniform groups are left out of both the loss term and the KL term (a teaching choice).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .accumulation import _is_numeric_error, _positive_norm
from .adamw import ReferenceAdamW
from .dpo import _check_models
from .gradients import clip_grad_norm_
from .lr_schedule import WarmupCosineSchedule
from .packed_decoder import PackedDecoderLM
from .pretrain_steps import _ownership, _temporary_mode
from .grpo_rollout import GRPOBatch, action_logprobs, validate_grpo_batch


def _real(value: float, name: str, *, strictly_positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result) or result < 0 or (strictly_positive and result == 0):
        raise ValueError(f"invalid {name}")
    return result


def _options(clip_epsilon: float, beta: float, adv_epsilon: float) -> tuple[float, float, float]:
    clip_epsilon = _real(clip_epsilon, "clip_epsilon", strictly_positive=True)
    if clip_epsilon >= 1:
        raise ValueError("clip_epsilon must be in (0,1)")
    return (clip_epsilon, _real(beta, "beta"),
            _real(adv_epsilon, "adv_epsilon", strictly_positive=True))


def _validate_inputs(new: Tensor, old: Tensor, ref: Tensor, mask: Tensor,
                     rewards: Tensor) -> None:
    tensors = (new, old, ref, mask, rewards)
    if not all(isinstance(t, Tensor) for t in tensors):
        raise TypeError("expected five tensors")
    if new.ndim != 3 or new.shape[0] < 1 or new.shape[1] < 2 or new.shape[2] < 1:
        raise ValueError("expected [B,G,L] with B,L >= 1 and G >= 2")
    if new.dtype not in (torch.float32, torch.float64):
        raise TypeError("log-probabilities must be FP32 or FP64")
    if any(t.device != new.device or t.layout != torch.strided for t in tensors):
        raise ValueError("tensors must be dense and share a device")
    if any(t.shape != new.shape or t.dtype != new.dtype for t in (old, ref)):
        raise ValueError("log-probabilities must share shape and dtype")
    if mask.shape != new.shape or mask.dtype != torch.bool:
        raise ValueError("mask must be bool [B,G,L]")
    if not mask.any(dim=-1).all().item():
        raise ValueError("each completion needs at least one sampled token")
    if rewards.shape != new.shape[:2] or rewards.is_complex() or rewards.is_quantized:
        raise ValueError("rewards must be real [B,G]")
    if not ((rewards == 0) | (rewards == 1)).all().item():
        raise ValueError("rewards must be binary 0 or 1")
    # we check the real tokens alone; padding is outside the sample space.
    for t in (new, old, ref):
        selected = t.detach()[mask]
        if not torch.isfinite(selected).all().item() or (selected > 0).any().item():
            raise FloatingPointError("nonfinite or positive action log-probability")


def _advantages(rewards: Tensor, dtype: torch.dtype, epsilon: float) -> tuple[Tensor, Tensor]:
    if epsilon > torch.finfo(dtype).max:
        raise ValueError("adv_epsilon exceeds computation dtype range")
    r = rewards.detach().to(dtype)
    active = (r == 0).any(dim=-1) & (r == 1).any(dim=-1)
    # we do not compute the division for a zero group even if epsilon is lowered below the dtype's precision.
    result = torch.zeros_like(r)
    if active.any().item():
        mixed = r[active]
        centered = mixed - mixed.mean(dim=-1, keepdim=True)
        std = centered.square().mean(dim=-1, keepdim=True).sqrt()  # population std
        result[active] = centered / (std + epsilon)
    if not torch.isfinite(result).all().item():
        raise FloatingPointError("nonfinite group advantage")
    return result, active


@dataclass(frozen=True)
class GRPOLoss:
    loss: Tensor | None
    policy_loss: Tensor | None
    kl: Tensor | None
    advantages: Tensor             # [B,G], detached from the gradient
    active_groups: int
    total_groups: int
    clip_fraction: float | None     # breaking the ratios outside the clipping range; the same loss weights


def grpo_objective(new_logprobs: Tensor, old_logprobs: Tensor, ref_logprobs: Tensor,
                   mask: Tensor, rewards: Tensor, *, clip_epsilon: float = .2,
                   beta: float = .01, adv_epsilon: float = 1e-6) -> GRPOLoss:
    """[B,G,L] -> a scalar loss (or None when there is no signal).

    old and ref are fixed even if they are passed with requires_grad=True. We do not compute exp
    for padding or for left-out groups. Reject numeric overflow instead of clipping the exponent
    in a way that changes the mathematical objective.
    """
    clip_epsilon, beta, adv_epsilon = _options(clip_epsilon, beta, adv_epsilon)
    _validate_inputs(new_logprobs, old_logprobs, ref_logprobs, mask, rewards)
    advantages, active = _advantages(rewards, new_logprobs.dtype, adv_epsilon)
    active_groups = int(active.sum().item())
    total_groups = new_logprobs.shape[0]
    if active_groups == 0:
        return GRPOLoss(None, None, None, advantages, 0, total_groups, None)

    m = mask[active]
    # [B_active,G,L]; isolating the padding before any subtraction or exp matters even for the gradients.
    new = new_logprobs[active].masked_fill(~m, 0)
    old = old_logprobs.detach()[active].masked_fill(~m, 0)
    ref = ref_logprobs.detach()[active].masked_fill(~m, 0)
    log_ratio = new - old
    log_ref_ratio = ref - new
    ratio = log_ratio.exp()
    # k3 = exp(x) - x - 1; expm1 keeps the precision when x is close to zero.
    kl_tokens = torch.expm1(log_ref_ratio) - log_ref_ratio
    if not torch.isfinite(ratio).all().item() or not torch.isfinite(kl_tokens).all().item():
        raise FloatingPointError("nonfinite GRPO ratio or sampled KL")

    adv = advantages[active].unsqueeze(-1)  # [B_active,G,1]
    lo, hi = 1 - clip_epsilon, 1 + clip_epsilon
    surrogate = torch.minimum(ratio * adv, ratio.clamp(lo, hi) * adv)
    if not torch.isfinite(surrogate).all().item():
        raise FloatingPointError("nonfinite GRPO surrogate")

    # the mean for each completion first; we do not give long answers a larger weight.
    lengths = m.sum(dim=-1)
    def reduce(tokens: Tensor) -> Tensor:
        means = tokens.masked_fill(~m, 0).sum(dim=-1) / lengths
        return means.mean(dim=-1).mean()

    policy_loss = -reduce(surrogate)
    kl = reduce(kl_tokens)
    loss = policy_loss + beta * kl
    if not all(torch.isfinite(t).item() for t in (policy_loss, kl, loss)):
        raise FloatingPointError("nonfinite GRPO loss")
    clip_fraction = float(reduce(((ratio < lo) | (ratio > hi)).to(ratio.dtype)).item())
    return GRPOLoss(loss, policy_loss, kl, advantages, active_groups,
                    total_groups, clip_fraction)


class GRPOTrainer:
    """One update on a fixed GRPOBatch, without running the generator again.

    The success counter alone sets lr_at(k). A missing signal skips the optimizer
    entirely, so there is no weight shrinking, no moving of the moments, and no advance of the success counter.
    The caller must build the cache from the intended old policy and reference;
    the engine does not derive their probabilities again. ReferenceAdamW checks the candidates
    before fixing them; no guarantee of rollback on a hardware fault while copying parameters.
    """
    def __init__(self, policy: PackedDecoderLM, reference: PackedDecoderLM,
                 optimizer: ReferenceAdamW, schedule: WarmupCosineSchedule, *,
                 clip_epsilon: float = .2, beta: float = .01, adv_epsilon: float = 1e-6,
                 max_grad_norm: float = .5):
        if type(optimizer) is not ReferenceAdamW:
            raise TypeError("GRPO requires ReferenceAdamW")
        # we reuse the DPO chapter's contract: an independent frozen reference, FP32, and a shared device and structure.
        _check_models(policy, reference)
        _ownership(policy, optimizer)
        if optimizer.state:
            raise ValueError("GRPO requires a fresh optimizer")
        if not isinstance(schedule, WarmupCosineSchedule):
            raise TypeError("expected WarmupCosineSchedule")
        self.clip_epsilon, self.beta, self.adv_epsilon = _options(clip_epsilon, beta, adv_epsilon)
        self.max_grad_norm = _positive_norm(max_grad_norm)
        self.policy, self.reference = policy, reference
        self.optimizer, self.schedule = optimizer, schedule
        self._attempted_steps = self._successful_steps = 0

    @property
    def attempted_steps(self) -> int:
        return self._attempted_steps

    @property
    def successful_steps(self) -> int:
        return self._successful_steps

    def step(self, batch: GRPOBatch) -> dict:
        if not isinstance(batch, GRPOBatch):
            raise TypeError("expected cached GRPOBatch")
        if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
            raise RuntimeError("GRPO training requires autograd")
        params = _ownership(self.policy, self.optimizer)
        self._attempted_steps += 1
        metrics = {
            "attempted_steps": self._attempted_steps, "successful_steps": self._successful_steps,
            "active_groups": None, "total_groups": None, "loss": None, "policy_loss": None,
            "kl": None, "clip_fraction": None, "grad_norm": None, "lr": None,
            "updated": False, "skip_reason": None,
        }
        previous_lrs = tuple(g["lr"] for g in self.optimizer.param_groups)
        self.optimizer.zero_grad(set_to_none=True)
        stage = "validation"
        try:
            _check_models(self.policy, self.reference)
            _validate_inputs(batch.old_logprobs, batch.old_logprobs,
                             batch.reference_logprobs, batch.action_mask, batch.rewards)
            validate_grpo_batch(batch)
            config = self.policy.config
            if (batch.input_ids.device != params[0].device
                    or batch.max_context != config.context_length
                    or batch.vocab_size != config.vocab_size
                    or batch.tokenizer_sha256 != config.tokenizer_sha256
                    or config.binding_mode != "frozen"):
                raise ValueError("batch and model device, context or tokenizer mismatch")
            _, active = _advantages(batch.rewards, batch.old_logprobs.dtype, self.adv_epsilon)
            metrics["active_groups"] = int(active.sum().item())
            metrics["total_groups"] = active.numel()
            if metrics["active_groups"] == 0:
                metrics["skip_reason"] = "no_signal"
                return metrics

            lr = self.schedule.lr_at(self._successful_steps + 1)
            stage = "forward/backward"
            # eval mode matches the probabilities of the sampling path and does not prevent autograd.
            with _temporary_mode(self.policy, training=False):
                new = action_logprobs(self.policy, batch)
                terms = grpo_objective(new, batch.old_logprobs, batch.reference_logprobs,
                                       batch.action_mask, batch.rewards,
                                       clip_epsilon=self.clip_epsilon, beta=self.beta,
                                       adv_epsilon=self.adv_epsilon)
                if terms.loss is None:
                    raise RuntimeError("GRPO active group count drift")
                metrics.update(loss=float(terms.loss.detach().item()),
                               policy_loss=float(terms.policy_loss.detach().item()),
                               kl=float(terms.kl.detach().item()), clip_fraction=terms.clip_fraction)
                terms.loss.backward()

            stage = "gradient norm/clipping"
            metrics["grad_norm"] = clip_grad_norm_(params, self.max_grad_norm, require_all=True)
            stage = "optimizer candidate"
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.step()
        except BaseException as exc:
            for group, previous in zip(self.optimizer.param_groups, previous_lrs):
                group["lr"] = previous
            self.optimizer.zero_grad(set_to_none=True)
            if not _is_numeric_error(exc):
                raise
            metrics["skip_reason"] = f"{stage}: {exc}"
            return metrics

        self._successful_steps += 1
        metrics.update(successful_steps=self._successful_steps, updated=True, lr=lr)
        self.optimizer.zero_grad(set_to_none=True)
        return metrics
