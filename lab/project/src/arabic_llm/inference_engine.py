"""CH30: a reusable reference inference path; no cache until CH31."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from .chat_generation import ChatGenerationResult
from .chat_template import Message, encode_prompt
from .packed_decoder import PackedDecoderLM
from .packed_generation import StopReason, _decode, _validate_model_tokenizer
from .sampling import SamplingConfig, sample_token
from .tokenizer import ByteBPETokenizer


@dataclass(frozen=True, slots=True)
class InferenceResult(ChatGenerationResult):
    """The two full-pass counters, not a measure of time performance or FLOPs."""

    forward_calls: int
    forward_token_positions: int


class InferenceEngine:
    """Single-sequence generation from a model and a tokenizer linked by a frozen fingerprint.

    It does not change the model's weights, and keeps no KV Cache. We do not mix simultaneous requests
    on the single model object: we save its units' modes and restore them after the request,
    and the reference path assumes sequential execution.
    """

    def __init__(
        self,
        model: PackedDecoderLM,
        tokenizer: ByteBPETokenizer,
        *,
        tokenizer_path: str | Path | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.tokenizer_path = tokenizer_path
        self._validate_binding()

    def _validate_binding(self) -> torch.dtype:
        # we check again at request time too: the tokenizer file or dtype may change later.
        dtype = _validate_model_tokenizer(
            self.model, self.tokenizer, self.tokenizer_path
        )
        if self.model.config.binding_mode != "frozen":
            raise ValueError("inference requires a frozen tokenizer")
        return dtype

    def _validated_prompt(self, prompt_ids: Sequence[int]) -> tuple[int, ...]:
        if not isinstance(prompt_ids, Sequence) or isinstance(
            prompt_ids, (str, bytes, bytearray)
        ):
            raise TypeError("prompt_ids must be a sequence of integer token IDs")
        prompt = tuple(prompt_ids)
        v = self.model.config.vocab_size
        bos, pad = self.tokenizer.BOS_ID, self.tokenizer.PAD_ID
        if len(prompt) > self.model.config.context_length:
            raise ValueError("prompt exceeds context_length; no truncation")
        if (
            not prompt
            or type(prompt[0]) is not int
            or prompt[0] != bos
            or any(
                type(i) is not int or not 0 <= i < v or i in (bos, pad)
                for i in prompt[1:]
            )
        ):
            raise ValueError("prompt violates token contract")
        return prompt

    @torch.inference_mode()
    def next_logits(self, ids: Sequence[int]) -> torch.Tensor:
        """The CH30 path: [1,T] <- the IDs, then [1,T,V] <- logits, then [V].

        It is called during the request's eval window. We will not throw away BOS or EOS from the history;
        all the real IDs are in one segment. This is where CH31 replaces the full-pass
        path, with independent management of each request's memory.
        """
        prompt = self._validated_prompt(ids)
        if any(m.training for m in self.model.modules()):
            raise ValueError("next_logits requires eval mode")
        x = torch.tensor([prompt], dtype=torch.long, device="cpu")
        logits = self.model(
            x,
            segment_ids=torch.zeros_like(x),
            position_ids=torch.arange(x.shape[1], dtype=torch.long, device="cpu").unsqueeze(0),
            valid_mask=torch.ones_like(x, dtype=torch.bool),
        )
        if (
            not isinstance(logits, torch.Tensor)
            or logits.shape != (1, len(prompt), self.model.config.vocab_size)
            or logits.dtype != self.model.token_embedding.weight.dtype
            or logits.device.type != "cpu"
            or logits.layout != torch.strided
        ):
            raise ValueError("generation logits must match CPU [1,T,V] and model dtype")
        return logits[0, -1, :]

    @torch.inference_mode()
    def generate_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        sampling: SamplingConfig = SamplingConfig(),
        max_new_tokens: int = 32,
        seed: int = 2026,
    ) -> InferenceResult:
        dtype = self._validate_binding()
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

        # a generator for the request; no reset of the global randomness.
        rng = torch.Generator(device="cpu").manual_seed(seed)
        calls = positions = 0
        flags = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            for _ in range(min(max_new_tokens, context - len(ids))):
                row = self.next_logits(tuple(ids))
                if (
                    not isinstance(row, torch.Tensor)
                    or row.shape != (v,)
                    or row.dtype != dtype
                    or row.device.type != "cpu"
                    or row.layout != torch.strided
                ):
                    raise ValueError("next_logits must return CPU [V] and model dtype")
                # in this engine every logits request recomputes the whole prefix.
                calls += 1
                positions += len(ids)
                token = sample_token(
                    row, sampling, generator=rng, pad_id=pad, bos_id=bos
                )
                if type(token) is not int or not 0 <= token < v or token in (pad, bos):
                    raise ValueError("sampler violated token contract")
                ids.append(token)
                if token == eos:
                    break
        finally:
            # we do not use model.train(old_flag), because it wipes out the children's mixed modes.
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
        return InferenceResult(
            prompt, generated, tuple(ids), text, utf8_valid, reason, calls, positions
        )

    def generate_chat(
        self,
        messages: Sequence[Message],
        *,
        sampling: SamplingConfig = SamplingConfig(),
        max_new_tokens: int = 32,
        seed: int = 2026,
    ) -> InferenceResult:
        """Use the CH24 template without inventing an ID or separating a historical EOS."""
        self._validate_binding()
        encoded = encode_prompt(
            self.tokenizer, messages, max_tokens=self.model.config.context_length
        )
        return self.generate_ids(
            encoded.ids, sampling=sampling, max_new_tokens=max_new_tokens, seed=seed
        )
