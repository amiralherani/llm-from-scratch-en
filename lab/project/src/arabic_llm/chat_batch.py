"""CH24: the bridge from conversations to next-token prediction tensors, without computing the SFT loss."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum

import torch

from .chat_template import ChatSpan, EncodedChat, decode_chat, encode_chat
from .tensor_batch import IGNORE_INDEX, load_frozen_tokenizer
from .tokenizer import ByteBPETokenizer

PAD = ByteBPETokenizer.PAD_ID
BOS = ByteBPETokenizer.BOS_ID
EOS = ByteBPETokenizer.EOS_ID
PAD_METADATA = -1


class TargetRole(IntEnum):
    PAD = PAD_METADATA
    SYSTEM = 0
    USER = 1
    ASSISTANT = 2


class TargetKind(IntEnum):
    PAD = PAD_METADATA
    HEADER = 0
    CONTENT = 1
    EOT = 2


@dataclass(frozen=True)
class ChatBatch:
    """X/Y shifted by one token; the valid targets are not masked yet.

    target_role_ids and target_kind_ids describe Y, not X.
    assistant_candidate_mask defines the CH25 candidates (assistant content and EOT) only;
    it applies no loss and does not swap target_ids. Each row is an independent conversation, without packing.
    """

    input_ids: torch.Tensor
    target_ids: torch.Tensor
    valid_mask: torch.Tensor
    target_role_ids: torch.Tensor
    target_kind_ids: torch.Tensor
    assistant_candidate_mask: torch.Tensor
    segment_ids: torch.Tensor
    position_ids: torch.Tensor
    lengths: torch.Tensor
    vocab_size: int
    max_context: int
    encodings: tuple[EncodedChat, ...]
    tokenizer: ByteBPETokenizer
    tokenizer_merges: tuple[tuple[int, int], ...]

    @property
    def target_count(self) -> int:
        return int(self.valid_mask.sum().item())

    @property
    def assistant_candidate_count(self) -> int:
        return int(self.assistant_candidate_mask.sum().item())

    def to(self, device: str | torch.device) -> ChatBatch:
        """A move that keeps the original conversation contract and checks it again."""
        validate_chat_batch(self)
        values = [getattr(self, name).to(device=device) for name, _ in _TENSOR_FIELDS]
        result = ChatBatch(*values, self.vocab_size, self.max_context, self.encodings,
                           self.tokenizer, self.tokenizer_merges)
        validate_chat_batch(result)
        return result


_TENSOR_FIELDS = (
    ("input_ids", torch.long),
    ("target_ids", torch.long),
    ("valid_mask", torch.bool),
    ("target_role_ids", torch.long),
    ("target_kind_ids", torch.long),
    ("assistant_candidate_mask", torch.bool),
    ("segment_ids", torch.long),
    ("position_ids", torch.long),
    ("lengths", torch.long),
)


def _check_context(max_context: int) -> None:
    # a conservative limit on the whole sequence, including BOS and the last EOT.
    if type(max_context) is not int or max_context < 2:
        raise ValueError("max_context must be an integer >= 2")


def _check_vocab_size(vocab_size: int) -> None:
    if type(vocab_size) is not int or not (
        ByteBPETokenizer.BASE_VOCAB_SIZE <= vocab_size <= torch.iinfo(torch.long).max
    ):
        raise ValueError("invalid vocab_size")


_ROLE_IDS = {
    "system": int(TargetRole.SYSTEM),
    "user": int(TargetRole.USER),
    "assistant": int(TargetRole.ASSISTANT),
}
_KIND_IDS = {
    "header": int(TargetKind.HEADER),
    "content": int(TargetKind.CONTENT),
    "eos": int(TargetKind.EOT),
}


def _target_fields(encoded: EncodedChat, *, tokenizer: ByteBPETokenizer,
                   max_context: int) -> tuple[list[int], list[int]]:
    """Recover the ownership from the canonical template after checking the sent record."""
    if type(encoded) is not EncodedChat:
        raise TypeError("expected EncodedChat provenance")
    if type(encoded.mode) is not str or encoded.mode != "complete":
        raise ValueError("only complete conversations are valid training candidates")
    if type(encoded.ids) is not tuple or not 2 <= len(encoded.ids) <= max_context:
        raise ValueError("complete sequence outside max_context; no truncation")
    if type(encoded.spans) is not tuple or not encoded.spans:
        raise ValueError("encoded spans must be a nonempty immutable tuple")
    # dataclass equality alone does not reject a bool equal to 0 or 1.
    for span in encoded.spans:
        if (type(span) is not ChatSpan or type(span.start) is not int
                or type(span.end) is not int or type(span.kind) is not str
                or (span.role is not None and type(span.role) is not str)
                or (span.message_index is not None and type(span.message_index) is not int)):
            raise ValueError("noncanonical span field types")
    # the template itself checks the headers, UTF-8, the real EOS, BOS and PAD,
    # and the alternation, then we re-encode to compare the ownership and the limits as well.
    messages = decode_chat(tokenizer, encoded.ids, max_tokens=max_context)
    canonical = encode_chat(tokenizer, messages, max_tokens=max_context)
    if canonical != encoded:
        raise ValueError("encoding provenance differs from canonical chat template")
    roles = [_ROLE_IDS[r] for r in canonical.token_roles[1:]]
    kinds = [_KIND_IDS[k] for k in canonical.token_kinds[1:]]
    if len(roles) != len(encoded.ids) - 1 or len(kinds) != len(roles):
        raise RuntimeError("canonical token ownership inconsistent")
    return roles, kinds


def _derive(encodings: tuple[EncodedChat, ...], *, vocab_size: int,
            max_context: int, tokenizer: ByteBPETokenizer) -> dict[str, list]:
    _check_vocab_size(vocab_size)
    _check_context(max_context)
    if not isinstance(tokenizer, ByteBPETokenizer) or tokenizer.vocab_size != vocab_size:
        raise ValueError("tokenizer and batch vocabulary must match")
    if type(encodings) is not tuple or not encodings:
        raise ValueError("batch requires a nonempty immutable tuple of encodings")
    metadata = [_target_fields(x, tokenizer=tokenizer, max_context=max_context)
                for x in encodings]
    lengths = [len(x.ids) - 1 for x in encodings]
    t = max(lengths)
    reference: dict[str, list] = {name: [] for name, _ in _TENSOR_FIELDS}
    reference["lengths"] = lengths
    for encoded, (role_ids, kind_ids), length in zip(encodings, metadata, lengths):
        n_pad = t - length
        candidate = [
            role == TargetRole.ASSISTANT and kind in (TargetKind.CONTENT, TargetKind.EOT)
            for role, kind in zip(role_ids, kind_ids)
        ]
        # position i predicts the token ids[i+1]; the ownership belongs to this target.
        reference["input_ids"].append(list(encoded.ids[:-1]) + [PAD] * n_pad)
        reference["target_ids"].append(list(encoded.ids[1:]) + [IGNORE_INDEX] * n_pad)
        reference["valid_mask"].append([True] * length + [False] * n_pad)
        reference["target_role_ids"].append(role_ids + [PAD_METADATA] * n_pad)
        reference["target_kind_ids"].append(kind_ids + [PAD_METADATA] * n_pad)
        reference["assistant_candidate_mask"].append(candidate + [False] * n_pad)
        # one row per conversation; we do not reset the position at a middle EOT.
        reference["segment_ids"].append([0] * length + [PAD_METADATA] * n_pad)
        reference["position_ids"].append(list(range(length)) + [PAD_METADATA] * n_pad)
    return reference


def collate_chat_encodings(encodings: Iterable[EncodedChat], *, vocab_size: int,
                           max_context: int, device: str | torch.device = "cpu",
                           tokenizer: ByteBPETokenizer | None = None) -> ChatBatch:
    """A shift and right padding without truncation; the canonical form is checked again for each row.

    If no tokenizer is passed we use the frozen CH02 tokenizer and check its fingerprint.
    max_context includes BOS and the last EOS before the shift (a conservative limit).
    """
    if isinstance(encodings, (str, bytes, bytearray)):
        raise TypeError("encodings must contain complete EncodedChat records")
    if tokenizer is None:
        tokenizer = load_frozen_tokenizer()
    rows = tuple(encodings)
    reference = _derive(rows, vocab_size=vocab_size, max_context=max_context, tokenizer=tokenizer)
    values = [torch.tensor(reference[name], dtype=dtype, device=device)
              for name, dtype in _TENSOR_FIELDS]
    result = ChatBatch(*values, vocab_size, max_context, rows, tokenizer, tokenizer.merges)
    validate_chat_batch(result)
    return result


def validate_chat_batch(batch: ChatBatch, *, max_context: int | None = None) -> None:
    """Derive every tensor again from the original records after the template check."""
    if not isinstance(batch, ChatBatch):
        raise TypeError("expected ChatBatch")
    _check_context(batch.max_context)
    if max_context is not None:
        _check_context(max_context)
    if (not isinstance(batch.tokenizer, ByteBPETokenizer)
            or type(batch.tokenizer_merges) is not tuple
            or batch.tokenizer.merges != batch.tokenizer_merges):
        raise ValueError("tokenizer changed after collation")
    cap = batch.max_context if max_context is None else min(max_context, batch.max_context)
    reference = _derive(batch.encodings, vocab_size=batch.vocab_size,
                        max_context=cap, tokenizer=batch.tokenizer)
    if not isinstance(batch.input_ids, torch.Tensor):
        raise TypeError("input_ids must be tensor")
    device = batch.input_ids.device
    for name, dtype in _TENSOR_FIELDS:
        z = getattr(batch, name)
        if not isinstance(z, torch.Tensor):
            raise TypeError(f"{name} must be tensor")
        if z.dtype != dtype:
            raise TypeError(f"{name} dtype mismatch")
        if z.device != device or z.device.type == "meta" or z.layout != torch.strided:
            raise ValueError("all batch tensors must be materialized dense tensors on the same device")
        expected = torch.tensor(reference[name], dtype=dtype, device=device)
        if z.shape != expected.shape or not torch.equal(z, expected):
            raise ValueError(f"{name} contradicts complete-chat provenance")


def chat_forward(model, batch: ChatBatch) -> torch.Tensor:
    """Forward only: a bridge to PackedDecoderLM without a loss or a weight update."""
    from hashlib import sha256
    import json
    from .packed_decoder import PackedDecoderLM

    if not isinstance(model, PackedDecoderLM):
        raise TypeError("expected PackedDecoderLM")
    validate_chat_batch(batch, max_context=model.config.context_length)
    if batch.vocab_size != model.config.vocab_size:
        raise ValueError("chat vocabulary size does not match model")
    if model.config.binding_mode == "frozen":
        tok = batch.tokenizer
        payload = {
            "format": tok.FORMAT, "version": tok.VERSION,
            "special_tokens": {"pad": tok.PAD_ID, "bos": tok.BOS_ID, "eos": tok.EOS_ID},
            "vocab_size": tok.vocab_size, "merges": tok.merges,
        }
        canonical = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if sha256(canonical).hexdigest() != model.config.tokenizer_sha256:
            raise ValueError("frozen model/tokenizer SHA-256 mismatch")
    # forward_batch in CH18 needs a single EOS at the end of the document;
    # we pass an independent Layout for each conversation, which keeps the EOS between turns.
    return model(batch.input_ids, segment_ids=batch.segment_ids,
                 position_ids=batch.position_ids, valid_mask=batch.valid_mask)
