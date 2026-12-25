"""A chat template framed by token IDs, with the vocabulary left unchanged.

BOS once, EOS at the end of each complete message, and the header and the content encoded
independently. Decoding is strict for reference data, not for free generation outputs.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Literal

from .tokenizer import ByteBPETokenizer

Role = Literal["system", "user", "assistant"]
Kind = Literal["bos", "header", "content", "eos"]
Mode = Literal["complete", "prompt"]

TEMPLATE_FORMAT = "arabic_llm.chat_template"
TEMPLATE_VERSION = 1
ROLE_HEADERS = (
    ("system", "[system]\n"),
    ("user", "[user]\n"),
    ("assistant", "[assistant]\n"),
)
_ROLES = tuple(role for role, _ in ROLE_HEADERS)


@dataclass(frozen=True)
class Message:
    role: Role
    content: str

    def __post_init__(self) -> None:
        if type(self.role) is not str or self.role not in _ROLES:
            raise ValueError("unknown conversation role")
        if type(self.content) is not str or not self.content:
            raise ValueError("message content must be a nonempty string")
        # check for valid Unicode, without normalizing or removing spaces.
        self.content.encode("utf-8", errors="strict")


@dataclass(frozen=True)
class ChatSpan:
    """Absolute half-open positions [start,end) in the ID sequence."""
    start: int
    end: int
    role: Role | None
    kind: Kind
    message_index: int | None


@dataclass(frozen=True)
class EncodedChat:
    ids: tuple[int, ...]
    spans: tuple[ChatSpan, ...]
    mode: Mode

    @property
    def token_roles(self) -> tuple[Role | None, ...]:
        """The role of each position, and None for the single BOS."""
        return tuple(
            span.role for span in self.spans for _ in range(span.start, span.end)
        )

    @property
    def token_kinds(self) -> tuple[Kind, ...]:
        return tuple(
            span.kind for span in self.spans for _ in range(span.start, span.end)
        )


def _check_mode(mode: Mode) -> None:
    if type(mode) is not str or mode not in ("complete", "prompt"):
        raise ValueError("mode must be complete or prompt")


def _check_max_tokens(max_tokens: int) -> None:
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")


def validate_messages(messages: Sequence[Message], *,
                      mode: Mode = "complete") -> tuple[Message, ...]:
    """system optional first, then user/assistant alternating without exception."""
    _check_mode(mode)
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)):
        raise TypeError("messages must be a sequence of Message objects")
    result = tuple(messages)
    if not result or any(type(item) is not Message for item in result):
        raise ValueError("a nonempty sequence of Message objects is required")
    offset = int(result[0].role == "system")
    if len(result) == offset:
        raise ValueError("a conversation requires a user message")
    for i, item in enumerate(result[offset:]):
        expected = "user" if i % 2 == 0 else "assistant"
        if item.role != expected:
            raise ValueError(f"unexpected role at message {i + offset}: expected {expected}")
    last = "assistant" if mode == "complete" else "user"
    if result[-1].role != last:
        raise ValueError(f"{mode} history must end with {last}")
    return result


def _ordinary(tokenizer: ByteBPETokenizer, text: str) -> tuple[int, ...]:
    ids = tuple(tokenizer.encode(text, add_bos=False, add_eos=False))
    if not ids or any(type(i) is not int or i < 0 or i >= tokenizer.vocab_size
                      or i in tokenizer.SPECIAL_IDS for i in ids):
        raise ValueError("ordinary text must encode to nonempty, nonspecial IDs")
    return ids


def _headers(tokenizer: ByteBPETokenizer) -> dict[str, tuple[int, ...]]:
    if not isinstance(tokenizer, ByteBPETokenizer):
        raise TypeError("expected ByteBPETokenizer")
    if (tokenizer.PAD_ID, tokenizer.BOS_ID, tokenizer.EOS_ID) != (256, 257, 258):
        raise ValueError("incompatible pretraining special-token IDs")
    result = {role: _ordinary(tokenizer, text) for role, text in ROLE_HEADERS}
    # an approved header cannot be an approved prefix of another header.
    for role, ids in result.items():
        for other, prefix in result.items():
            if role != other and ids[:len(prefix)] == prefix:
                raise ValueError("role headers are not prefix-free")
    return result


def template_manifest(tokenizer: ByteBPETokenizer) -> dict:
    """The independent contract's description; the tokenizer file's hash is added to it in the release manifest."""
    headers = _headers(tokenizer)
    merges = json.dumps(tokenizer.merges, ensure_ascii=False, separators=(",", ":"))
    return {
        "format": TEMPLATE_FORMAT,
        "version": TEMPLATE_VERSION,
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_merges_sha256": sha256(merges.encode("utf-8")).hexdigest(),
        "special_ids": {"pad": tokenizer.PAD_ID, "bos": tokenizer.BOS_ID, "eos": tokenizer.EOS_ID},
        "headers": {role: {"text": text, "ids": list(headers[role])}
                    for role, text in ROLE_HEADERS},
        "framing": "bos_once; independent_bpe_header; independent_bpe_content; eos_per_completed_message; no_pad",
        "complete": "system? (user assistant)+",
        "prompt": "system? (user assistant)* user; append assistant header only",
        "canonical_decode": "strict_utf8_and_reencode_each_payload; exact_header_ids",
        "span_order": "absolute half-open [start,end); bos, header, content, eos",
        "max_tokens_includes_all_framing": True,
    }


def _encode(tokenizer: ByteBPETokenizer, messages: Sequence[Message], *,
            max_tokens: int, mode: Mode) -> EncodedChat:
    _check_max_tokens(max_tokens)
    history = validate_messages(messages, mode=mode)
    headers = _headers(tokenizer)
    ids: list[int] = []
    spans: list[ChatSpan] = []

    def append(part: tuple[int, ...], role: Role | None, kind: Kind,
               index: int | None) -> None:
        # the limit includes all the structural tokens, and we do not cut inside a message.
        start = len(ids)
        if start + len(part) > max_tokens:
            raise ValueError("chat exceeds max_tokens; silent truncation is forbidden")
        ids.extend(part)
        spans.append(ChatSpan(start, len(ids), role, kind, index))

    append((tokenizer.BOS_ID,), None, "bos", None)
    for i, message in enumerate(history):
        append(headers[message.role], message.role, "header", i)
        append(_ordinary(tokenizer, message.content), message.role, "content", i)
        append((tokenizer.EOS_ID,), message.role, "eos", i)
    if mode == "prompt":
        # an open assistant header: no payload and no EOS before generation.
        append(headers["assistant"], "assistant", "header", len(history))
    return EncodedChat(tuple(ids), tuple(spans), mode)


def encode_chat(tokenizer: ByteBPETokenizer, messages: Sequence[Message], *,
                max_tokens: int) -> EncodedChat:
    return _encode(tokenizer, messages, max_tokens=max_tokens, mode="complete")


def encode_prompt(tokenizer: ByteBPETokenizer, messages: Sequence[Message], *,
                  max_tokens: int) -> EncodedChat:
    return _encode(tokenizer, messages, max_tokens=max_tokens, mode="prompt")


def _bounded_ids(tokenizer: ByteBPETokenizer, ids: Iterable[int],
                 max_tokens: int) -> tuple[int, ...]:
    _check_max_tokens(max_tokens)
    if isinstance(ids, (str, bytes, bytearray)):
        raise TypeError("expected an iterable of integer token IDs")
    result: list[int] = []
    for token in ids:
        if len(result) >= max_tokens:
            raise ValueError("chat exceeds max_tokens; silent truncation is forbidden")
        if type(token) is not int or token < 0 or token >= tokenizer.vocab_size:
            raise ValueError("token ID outside vocabulary or not an integer")
        result.append(token)
    if not result or result[0] != tokenizer.BOS_ID:
        raise ValueError("chat must start with BOS")
    if any(i in (tokenizer.BOS_ID, tokenizer.PAD_ID) for i in result[1:]):
        raise ValueError("BOS may appear only first; PAD is forbidden")
    return tuple(result)


def _decode_frame(tokenizer: ByteBPETokenizer, frame: tuple[int, ...],
                  headers: dict[str, tuple[int, ...]]) -> Message:
    matches = [(role, head) for role, head in headers.items()
               if frame[:len(head)] == head]
    if len(matches) != 1:
        raise ValueError("unknown or noncanonical role header")
    role, head = matches[0]
    payload = frame[len(head):]
    if not payload:
        raise ValueError("empty message content")
    content = tokenizer.decode(payload, skip_special_tokens=False, errors="strict")
    if _ordinary(tokenizer, content) != payload:
        raise ValueError("noncanonical message content tokenization")
    return Message(role, content)


def _decode(tokenizer: ByteBPETokenizer, ids: Iterable[int], *,
            max_tokens: int, mode: Mode) -> tuple[Message, ...]:
    headers = _headers(tokenizer)
    sequence = _bounded_ids(tokenizer, ids, max_tokens)
    history: list[Message] = []
    start = 1
    for i in range(1, len(sequence)):
        if sequence[i] == tokenizer.EOS_ID:
            history.append(_decode_frame(tokenizer, sequence[start:i], headers))
            start = i + 1
    suffix = sequence[start:]
    if mode == "complete" and suffix:
        raise ValueError("completed chat requires EOS after every message")
    if mode == "prompt" and suffix != headers["assistant"]:
        raise ValueError("prompt requires exactly one unfinished assistant header")
    result = validate_messages(history, mode=mode)
    # an extra check of the exact match of the structural IDs and the content.
    reencoded = _encode(tokenizer, result, max_tokens=max_tokens, mode=mode)
    if reencoded.ids != sequence:
        raise ValueError("noncanonical chat token framing")
    return result


def decode_chat(tokenizer: ByteBPETokenizer, ids: Iterable[int], *,
                max_tokens: int) -> tuple[Message, ...]:
    return _decode(tokenizer, ids, max_tokens=max_tokens, mode="complete")


def decode_prompt(tokenizer: ByteBPETokenizer, ids: Iterable[int], *,
                  max_tokens: int) -> tuple[Message, ...]:
    return _decode(tokenizer, ids, max_tokens=max_tokens, mode="prompt")
