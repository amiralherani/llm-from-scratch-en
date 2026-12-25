"""CH33: speculative decoding with the right distribution, with two local caches that can be rolled back."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch

from .chat_template import Message, encode_prompt
from .inference_engine import InferenceEngine, InferenceResult
from .packed_decoder import PackedDecoderLM
from .packed_generation import StopReason, _decode, _validate_model_tokenizer
from .sampling import SamplingConfig, token_distribution
from .speculative_cache import RollbackKVCache
from .speculative_sampling import acceptance_probability, correction_distribution, draw_distribution
from .tokenizer import ByteBPETokenizer


@dataclass(frozen=True, slots=True)
class SpeculativeRound:
    """The transition record: the prefix before the round, the proposals, and what was actually committed."""

    prefix_length: int
    candidates: tuple[int, ...]
    accepted_count: int
    correction_token: int | None
    bonus_token: int | None
    target_input_positions: int
    draft_input_positions: int
    target_rollback_positions: int
    draft_rollback_positions: int
    acceptance_probabilities: tuple[float, ...]
    acceptance_uniforms: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SpeculativeInferenceResult(InferenceResult):
    """The total count includes both models; it does not mean time or FLOPs.

    discarded_tokens includes the rejected candidate and everything after it in the batch; while
    rejections counts only the first rejection in each round. peak_*_cache_bytes count
    the logically live K/V tensors, not the allocator, the temporaries or RSS.
    """

    target_forward_calls: int
    target_forward_token_positions: int
    draft_forward_calls: int
    draft_forward_token_positions: int
    rounds: int
    proposed_tokens: int
    accepted_tokens: int
    discarded_tokens: int
    rejections: int
    correction_tokens: int
    bonus_tokens: int
    target_rollback_positions: int
    draft_rollback_positions: int
    peak_target_cache_bytes: int
    peak_draft_cache_bytes: int
    peak_combined_cache_bytes: int
    events: tuple[SpeculativeRound, ...]


def _local_generator(seed: int, domain: str) -> torch.Generator:
    # separating the randomness for the draft, the acceptance and the correction/bonus, without changing the global RNG.
    seed64 = int.from_bytes(sha256(f"CH33/{seed}/{domain}".encode("ascii")).digest()[:8], "big")
    return torch.Generator(device="cpu").manual_seed(seed64)


class SpeculativeInferenceEngine(InferenceEngine):
    """target and draft are independent, CPU FP32, with a frozen tokenizer and a shared context.

    We use the same SamplingConfig in both models and compute p and q after the filters.
    greedy is exact in real computation; sampling keeps the target's law in
    ideal computation, not the same RNG paths as the single reference. We do not assume that
    the draft is faster even if its container is INT4 (loading restores FP32).
    """

    def __init__(
        self, target: PackedDecoderLM, draft: PackedDecoderLM,
        tokenizer: ByteBPETokenizer, *, tokenizer_path: str | Path | None = None,
    ) -> None:
        self.draft = draft
        super().__init__(target, tokenizer, tokenizer_path=tokenizer_path)

    @property
    def target(self) -> PackedDecoderLM:
        return self.model

    def _validate_binding(self) -> torch.dtype:
        dtype = super()._validate_binding()
        draft_dtype = _validate_model_tokenizer(self.draft, self.tokenizer, self.tokenizer_path)
        if dtype != torch.float32 or draft_dtype != torch.float32:
            raise ValueError("speculative generation requires CPU float32 models")
        if self.draft.config.binding_mode != "frozen" or (
            self.draft.config.tokenizer_sha256 != self.target.config.tokenizer_sha256
            or self.draft.config.context_length != self.target.config.context_length
        ):
            raise ValueError("draft and target must bind the same tokenizer and context length")
        for model in (self.target, self.draft):
            if any(block.attention.backend != "sdpa_math" for block in model.blocks):
                raise ValueError("speculative generation requires sdpa_math backend")
        # reject the same object, or even shared storage, between the two models.
        if {id(m) for m in self.target.modules()} & {id(m) for m in self.draft.modules()}:
            raise ValueError("draft and target modules must be independent")
        target_stores = {p.untyped_storage().data_ptr() for p in self.target.parameters()}
        draft_stores = {p.untyped_storage().data_ptr() for p in self.draft.parameters()}
        if target_stores & draft_stores:
            raise ValueError("draft and target parameter storage must be independent")
        return dtype

    @torch.inference_mode()
    def generate_ids(
        self, prompt_ids: Sequence[int], *, sampling: SamplingConfig = SamplingConfig(),
        max_new_tokens: int = 32, seed: int = 2026, gamma: int = 4,
    ) -> SpeculativeInferenceResult:
        self._validate_binding()
        if type(sampling) is not SamplingConfig:
            raise TypeError("sampling must be SamplingConfig")
        v = self.target.config.vocab_size
        if sampling.top_k is not None and sampling.top_k > v - 2:
            raise ValueError("top_k must be within [1,V-2]")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0,2**63)")
        if type(gamma) is not int or gamma < 1:
            raise ValueError("gamma must be a positive integer")

        prompt = self._validated_prompt(prompt_ids)
        ids = list(prompt)
        context = self.target.config.context_length
        eos, pad, bos = self.tokenizer.EOS_ID, self.tokenizer.PAD_ID, self.tokenizer.BOS_ID
        max_total = len(prompt) + min(max_new_tokens, context - len(prompt))
        greedy = sampling.temperature == 0.0
        draft_rng = _local_generator(seed, "draft")
        accept_rng = _local_generator(seed, "accept")
        target_rng = _local_generator(seed, "target")
        events: list[SpeculativeRound] = []
        target_calls = target_positions = draft_calls = draft_positions = 0
        peak_target = peak_draft = peak_combined = 0
        flags = [
            (module, module.training)
            for model in (self.target, self.draft)
            for module in model.modules()
        ]
        target_cache = draft_cache = None

        def forward(cache: RollbackKVCache, chunk: Sequence[int], is_target: bool) -> torch.Tensor:
            nonlocal target_calls, target_positions, draft_calls, draft_positions
            nonlocal peak_target, peak_draft, peak_combined
            if not chunk:
                raise RuntimeError("cannot request logits for empty cache chunk")
            before = cache.length
            logits = cache.forward(torch.tensor([chunk], dtype=torch.long, device="cpu"))
            if (
                not isinstance(logits, torch.Tensor) or logits.shape != (1, len(chunk), v)
                or logits.dtype != torch.float32 or logits.device.type != "cpu"
                or logits.layout != torch.strided or not torch.isfinite(logits).all().item()
                or cache.length != before + len(chunk)
            ):
                raise RuntimeError("cache output violates speculative contract")
            if is_target:
                target_calls += 1
                target_positions += len(chunk)
            else:
                draft_calls += 1
                draft_positions += len(chunk)
            peak_target = max(peak_target, target_cache.nbytes)
            peak_draft = max(peak_draft, draft_cache.nbytes)
            peak_combined = max(peak_combined, target_cache.nbytes + draft_cache.nbytes)
            return logits[0]

        def distribution(row: torch.Tensor) -> torch.Tensor:
            return token_distribution(row, sampling, pad_id=pad, bos_id=bos)

        def draw(probs: torch.Tensor, rng: torch.Generator) -> int:
            token = int(probs.argmax().item()) if greedy else draw_distribution(probs, rng)
            if type(token) is not int or not 0 <= token < v or token in (pad, bos):
                raise RuntimeError("sampler violated token contract")
            return token

        try:
            self.target.eval()
            self.draft.eval()
            if max_total > len(prompt):
                target_cache = RollbackKVCache(self.target)
                draft_cache = RollbackKVCache(self.draft)
            while len(ids) < max_total:
                prefix_length = len(ids)
                t_before, d_before = target_positions, draft_positions
                # in the first round we compute the whole prompt; later, the committed token
                # that has not been computed yet (a correction or bonus).
                start = target_cache.length
                if not (start == draft_cache.length < prefix_length):
                    raise RuntimeError("draft and target caches are not aligned with pending prefix")
                suffix = ids[start:]
                draft_row = forward(draft_cache, suffix, False)[-1]
                candidates: list[int] = []
                q_rows: list[torch.Tensor] = []
                for _ in range(min(gamma, max_total - prefix_length)):
                    q = distribution(draft_row)
                    candidate = draw(q, draft_rng)
                    candidates.append(candidate)
                    q_rows.append(q)
                    # we store even the last candidate to unify the rollback logic, which is
                    # possible extra work at EOS or when the budget runs out.
                    draft_row = forward(draft_cache, [candidate], False)[-1]
                    if candidate == eos:
                        break

                # one pass of the target computes the logits after each prompt/proposed token.
                # p_i belongs to the token before candidate i, not after it; the last row is the bonus.
                target_rows = forward(target_cache, suffix + candidates, True)
                if target_cache.length != draft_cache.length:
                    raise RuntimeError("verification caches differ in length")
                target_first = len(suffix) - 1
                accepted = 0
                correction = bonus = None
                alphas: list[float] = []
                uniforms: list[float] = []
                for i, candidate in enumerate(candidates):
                    p = distribution(target_rows[target_first + i])
                    if greedy:
                        ok = candidate == int(p.argmax().item())
                    else:
                        alpha = acceptance_probability(p, q_rows[i], candidate)
                        u = float(torch.rand((), dtype=torch.float64, generator=accept_rng).item())
                        alphas.append(alpha)
                        uniforms.append(u)
                        ok = u < alpha
                    if ok:
                        ids.append(candidate)
                        accepted += 1
                    else:
                        # we do not sample from p directly on a rejection: only the positive remainder.
                        correction = draw(p if greedy else correction_distribution(p, q_rows[i]), target_rng)
                        break
                    if candidate == eos:
                        break

                discarded = len(candidates) - accepted
                if correction is not None:
                    # we keep only the prompt + the accepted candidates.
                    new_length = prefix_length + accepted
                    target_cache.truncate(new_length)
                    draft_cache.truncate(new_length)
                    ids.append(correction)  # pending: computed in the next round if needed.
                elif discarded:
                    raise RuntimeError("unverified candidates without rejection")
                elif ids[-1] != eos and len(ids) < max_total:
                    bonus = draw(distribution(target_rows[-1]), target_rng)
                    ids.append(bonus)  # pending: passed only if we need another round.

                events.append(SpeculativeRound(
                    prefix_length, tuple(candidates), accepted, correction, bonus,
                    target_positions - t_before, draft_positions - d_before,
                    discarded, discarded, tuple(alphas), tuple(uniforms),
                ))
                if ids[-1] == eos:
                    break
        finally:
            try:
                try:
                    if target_cache is not None:
                        target_cache.reset()
                finally:
                    if draft_cache is not None:
                        draft_cache.reset()
            finally:
                for module, training in flags:
                    module.training = training

        generated = tuple(ids[len(prompt):])
        if generated and generated[-1] == eos:
            reason: StopReason = "eos"
        elif len(ids) == context:
            reason = "context_limit"
        else:
            reason = "max_new_tokens"
        text, utf8_valid = _decode(self.tokenizer, generated)
        proposed = sum(len(event.candidates) for event in events)
        accepted_total = sum(event.accepted_count for event in events)
        rejected = sum(event.correction_token is not None for event in events)
        bonuses = sum(event.bonus_token is not None for event in events)
        return SpeculativeInferenceResult(
            prompt_ids=prompt, generated_ids=generated, ids=tuple(ids),
            text=text, utf8_valid=utf8_valid, stop_reason=reason,
            forward_calls=target_calls + draft_calls,
            forward_token_positions=target_positions + draft_positions,
            target_forward_calls=target_calls, target_forward_token_positions=target_positions,
            draft_forward_calls=draft_calls, draft_forward_token_positions=draft_positions,
            rounds=len(events), proposed_tokens=proposed, accepted_tokens=accepted_total,
            discarded_tokens=proposed-accepted_total, rejections=rejected,
            correction_tokens=rejected, bonus_tokens=bonuses,
            target_rollback_positions=sum(e.target_rollback_positions for e in events),
            draft_rollback_positions=sum(e.draft_rollback_positions for e in events),
            peak_target_cache_bytes=peak_target, peak_draft_cache_bytes=peak_draft,
            peak_combined_cache_bytes=peak_combined, events=tuple(events),
        )

    def generate_chat(
        self, messages: Sequence[Message], *,
        sampling: SamplingConfig = SamplingConfig(),
        max_new_tokens: int = 32, seed: int = 2026, gamma: int = 4,
    ) -> SpeculativeInferenceResult:
        self._validate_binding()
        encoded = encode_prompt(
            self.tokenizer, messages, max_tokens=self.target.config.context_length,
        )
        return self.generate_ids(
            encoded.ids, sampling=sampling, max_new_tokens=max_new_tokens, seed=seed, gamma=gamma,
        )
