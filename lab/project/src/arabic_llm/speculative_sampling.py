"""CH33: the core of speculative sampling's acceptance and correction, on the FP64 action distribution."""
from __future__ import annotations

import torch

_NORMALIZATION_ATOL = 1e-12


def _validate_distribution(probs: torch.Tensor, name: str) -> None:
    if not isinstance(probs, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if (probs.ndim != 1 or probs.numel() == 0
            or probs.device.type != "cpu" or probs.layout != torch.strided
            or probs.dtype != torch.float64):
        raise ValueError(f"{name} must be a nonempty dense CPU FP64 vector")
    if not torch.isfinite(probs).all().item() or (probs < 0.0).any().item():
        raise ValueError(f"{name} must contain finite nonnegative probabilities")
    if abs(probs.sum().item() - 1.0) > _NORMALIZATION_ATOL:
        raise ValueError(f"{name} must sum to one")


def _validate_pair(p: torch.Tensor, q: torch.Tensor) -> None:
    _validate_distribution(p, "target probabilities")
    _validate_distribution(q, "draft probabilities")
    if p.shape != q.shape:
        raise ValueError("target and draft probabilities must share vocabulary")


@torch.inference_mode()
def acceptance_probability(p: torch.Tensor, q: torch.Tensor, token: int) -> float:
    """If x ~ q, accept with probability min(1,p[x]/q[x]).

    p and q are the distributions after all the sampling filters; no logits or
    softmax different from the sampling distribution may be used. The zero cases are covered:
    q[x]==0 means x could never have been proposed, which is an error.
    """
    _validate_pair(p, q)
    if type(token) is not int or not 0 <= token < p.numel():
        raise ValueError("proposal token must be a valid vocabulary ID")
    px, qx = float(p[token].item()), float(q[token].item())
    if qx <= 0.0:
        raise ValueError("proposed token has no draft probability mass")
    # comparing before dividing avoids an overflow when q is very small.
    if px >= qx:
        return 1.0
    return px / qx


@torch.inference_mode()
def correction_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """On a rejection, sample from [p-q]_+ divided by its sum.

    No correction from p directly or from argmax. If they are equal there is no chance of rejection;
    asking for this distribution when there is no positive mass is an error in the engine or its inputs.
    """
    _validate_pair(p, q)
    residual = (p.detach() - q.detach()).clamp_min(0.0)
    mass = residual.sum()
    if mass.item() <= 0.0:
        raise ValueError("correction distribution has no positive residual mass")
    # make the divisor a tensor (not a Python reciprocal, which may lose subnormal values).
    result = torch.div(residual, mass)
    _validate_distribution(result, "correction distribution")
    return result


@torch.inference_mode()
def draw_distribution(probs: torch.Tensor, generator: torch.Generator) -> int:
    """One draw from a checked distribution, using a local CPU generator."""
    _validate_distribution(probs, "sampling probabilities")
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("generator must be a local CPU torch.Generator")
    token = int(torch.multinomial(probs, 1, generator=generator).item())
    if probs[token].item() <= 0.0:
        raise RuntimeError("sampler returned token outside support")
    return token
