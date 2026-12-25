"""Autoregressive decoding on CPU from CH10, without a KV cache."""
from __future__ import annotations

from collections.abc import Iterable
import math

import torch

from .classical_decoder import ClassicalDecoderLM


@torch.no_grad()
def generate_ids(
    model: ClassicalDecoderLM, prompt_ids: Iterable[int], *,
    max_new_tokens: int, seed: int = 2026, temperature: float = 1.0,
    top_k: int | None = None, greedy: bool = False,
    bos_id: int = 257, eos_id: int = 258,
) -> list[int]:
    """Returns the prompt itself followed by the outputs, including EOS if chosen.

    PAD is forbidden; BOS is optional at the start only; EOS stops generation.
    No silent shift of the context: we stop when the length reaches max_context.
    top_k is an integer between 1 and the number of allowed tokens; on tied scores
    the smaller ID is preferred, and with greedy a positive temperature has no effect.
    """
    if not isinstance(model, ClassicalDecoderLM):
        raise TypeError("expected ClassicalDecoderLM")
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("CH11 reference generation requires a CPU model")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if type(temperature) not in (float, int):
        raise TypeError("temperature must be numeric")
    try:
        temperature = float(temperature)
    except OverflowError as exc:
        raise ValueError("temperature must be finite and positive") from exc
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if type(greedy) is not bool:
        raise TypeError("greedy must be a bool")
    cfg = model.config
    v = cfg.vocab_size
    if any(type(i) is not int or not 0 <= i < v for i in (bos_id, eos_id)):
        raise ValueError("BOS and EOS must be valid token IDs")
    if len({cfg.pad_id, bos_id, eos_id}) != 3:
        raise ValueError("PAD, BOS and EOS must be distinct")
    if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= v - 2):
        raise ValueError("top_k must be within [1,V-2]")
    # we check while copying, to prevent reading a prompt longer than the architectural limit.
    result = []
    for token in prompt_ids:
        if len(result) >= cfg.max_context:
            raise ValueError("prompt length exceeds max_context")
        if type(token) is not int or not 0 <= token < v:
            raise ValueError("prompt token ID outside vocabulary")
        if token == cfg.pad_id or (token == bos_id and result):
            raise ValueError("prompt contains PAD or a noninitial BOS")
        if result and result[-1] == eos_id:
            raise ValueError("EOS must terminate the prompt")
        result.append(token)
    if not result:
        raise ValueError("prompt_ids must not be empty")
    if result[-1] == eos_id or max_new_tokens == 0:
        return result
    rng = torch.Generator(device="cpu").manual_seed(seed)
    training_flags = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        limit = min(max_new_tokens, cfg.max_context - len(result))
        for _ in range(limit):
            # without a cache we recompute the whole prefix, and use the last row.
            ids = torch.tensor([result], dtype=torch.long)
            row = model(ids)[0, -1].to(torch.float64).clone()
            if row.shape != (v,) or not torch.isfinite(row).all().item():
                raise ValueError("generation logits must be finite with shape [V]")
            row[[cfg.pad_id, bos_id]] = -torch.inf
            if greedy:
                token = int(row.argmax().item())
            else:
                if top_k is not None:
                    # a stable order: on tied scores we keep the smaller first.
                    ranked = torch.argsort(row, descending=True, stable=True)
                    row[ranked[top_k:]] = -torch.inf
                # subtracting the largest before dividing by the temperature, to avoid a positive overflow.
                scaled = (row - row.max()) / temperature
                probs = torch.softmax(scaled, dim=-1)
                if not torch.isfinite(probs).all().item() or probs.sum().item() <= 0:
                    raise ValueError("invalid generation probabilities")
                token = int(torch.multinomial(probs, 1, generator=rng).item())
            result.append(token)
            if token == eos_id:
                break
        return result
    finally:
        for module, training in training_flags:
            module.training = training
