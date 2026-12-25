"""CH31: single-request generation with a KV Cache, keeping the CH30 reference."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .inference_engine import InferenceEngine, InferenceResult
from .kv_cache import KVCache
from .packed_generation import StopReason, _decode
from .sampling import SamplingConfig, sample_token


@dataclass(frozen=True, slots=True)
class CachedInferenceResult(InferenceResult):
    """Real input counters; peak_cache_bytes is the size of the stored K/V only.

    The size does not include the memory of the weights or temporaries (including torch.cat copies) or
    the memory reserved in PyTorch's allocator. Counting positions does not mean counting FLOPs.
    """

    prefill_token_positions: int
    decode_token_positions: int
    peak_cache_bytes: int
    prefill_calls: int
    decode_calls: int


class CachedInferenceEngine(InferenceEngine):
    """A CPU/FP32 engine for one unpadded prompt, with the same sampling settings as CH30.

    Each generate_ids builds a new local cache; we share no history between requests.
    The shared model does not support simultaneous requests (it changes the training flag temporarily).
    The inherited next_logits stays a full-pass reference; generate_* use the cache.
    The inherited generate_chat sends the request to the new generate_ids.
    """

    def _validate_binding(self) -> torch.dtype:
        dtype = super()._validate_binding()
        if dtype != torch.float32:
            raise ValueError("cached generation requires CPU float32 parameters")
        if any(block.attention.backend != "sdpa_math" for block in self.model.blocks):
            raise ValueError("cached generation requires the sdpa_math backend")
        return dtype

    @torch.inference_mode()
    def generate_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        sampling: SamplingConfig = SamplingConfig(),
        max_new_tokens: int = 32,
        seed: int = 2026,
    ) -> CachedInferenceResult:
        dtype = self._validate_binding()
        # the same conditions as CH30, even when no new token is requested.
        if type(sampling) is not SamplingConfig:
            raise TypeError("sampling must be SamplingConfig")
        if (
            sampling.top_k is not None
            and sampling.top_k > self.model.config.vocab_size - 2
        ):
            raise ValueError("top_k must be within [1,V-2]")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0,2**63)")
        prompt = self._validated_prompt(prompt_ids)
        ids = list(prompt)
        context, v = self.model.config.context_length, self.model.config.vocab_size
        bos, pad, eos = self.tokenizer.BOS_ID, self.tokenizer.PAD_ID, self.tokenizer.EOS_ID

        rng = torch.Generator(device="cpu").manual_seed(seed)
        prefill_positions = decode_positions = peak_cache_bytes = 0
        prefill_calls = decode_calls = 0
        limit = min(max_new_tokens, context - len(prompt))
        flags = [(module, module.training) for module in self.model.modules()]
        cache = None
        try:
            self.model.eval()
            # we do not pay the prefill cost if the output limit is zero or the context is used up.
            if limit:
                cache = KVCache(self.model)
            for step in range(limit):
                # prefill: the whole prompt; decode: the last new token only.
                chunk = prompt if step == 0 else (ids[-1],)
                x = torch.tensor([chunk], dtype=torch.long, device="cpu")
                logits = cache.forward(x)
                if (
                    not isinstance(logits, torch.Tensor)
                    or logits.shape != (1, x.shape[1], v)
                    or logits.dtype != dtype
                    or logits.device.type != "cpu"
                    or logits.layout != torch.strided
                ):
                    raise ValueError("cached logits must match CPU [1,Q,V] and model dtype")
                # the cache stands for the history actually used to predict the next token.
                if cache.length != len(ids):
                    raise RuntimeError("cache length does not match consumed prefix")
                if step == 0:
                    prefill_calls += 1
                    prefill_positions += x.numel()
                else:
                    decode_calls += 1
                    decode_positions += x.numel()
                peak_cache_bytes = max(peak_cache_bytes, cache.nbytes)

                token = sample_token(
                    logits[0, -1, :], sampling, generator=rng, pad_id=pad, bos_id=bos
                )
                if type(token) is not int or not 0 <= token < v or token in (pad, bos):
                    raise ValueError("sampler violated token contract")
                ids.append(token)
                if token == eos:
                    break
        finally:
            # dropping the request's cache; we do not pass the stop token/the last token needlessly.
            try:
                if cache is not None:
                    cache.reset()
            finally:
                # we keep even the mixed modes of the blocks, as in CH30.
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
        return CachedInferenceResult(
            prompt, generated, tuple(ids), text, utf8_valid, reason,
            prefill_calls + decode_calls, prefill_positions + decode_positions,
            prefill_positions, decode_positions, peak_cache_bytes, prefill_calls, decode_calls,
        )
