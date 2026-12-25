"""A byte-level BPE tokenizer that can be studied without outside libraries."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import json
from pathlib import Path

Pair = tuple[int, int]


def _pairs(ids: list[int]) -> Iterable[Pair]:
    """The adjacent pairs; overlapping positions are counted too."""
    return zip(ids, ids[1:])


def _merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replacing all occurrences of one pair without overlap, from left to right."""
    result: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


def _int_at_least(value: object, minimum: int, name: str) -> int:
    # bool is a subclass of int in Python, but it is not a valid ID here.
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _bytes_from_text(text: str) -> list[int]:
    if not isinstance(text, str):
        raise TypeError("expected a string")
    # we do not normalize Unicode or remove spaces; we keep the text as it is.
    return list(text.encode("utf-8", errors="strict"))


def _unique_object(items: list[tuple[str, object]]) -> dict[str, object]:
    """Rejecting repeated field names in a JSON file."""
    result: dict[str, object] = {}
    for name, value in items:
        if name in result:
            raise ValueError(f"duplicate JSON key: {name}")
        result[name] = value
    return result


class ByteBPETokenizer:
    """A teaching BPE: initial UTF-8 bytes, then ordered merge rules.

    IDs 0..255 for the bytes, and 256..258 reserved for the special tokens.
    The first merge's ID starts at 259. Bytes are merged within one document
    only, but the resulting token may extend across word boundaries inside it.
    """

    PAD_ID = 256
    BOS_ID = 257
    EOS_ID = 258
    BASE_VOCAB_SIZE = 259
    SPECIAL_IDS = frozenset((PAD_ID, BOS_ID, EOS_ID))
    FORMAT = "arabic_llm.byte_bpe"
    VERSION = 1

    def __init__(self) -> None:
        self._merges: list[Pair] = []
        self._ranks: dict[Pair, int] = {}
        self._token_bytes: dict[int, bytes] = {
            i: bytes([i]) for i in range(256)
        }

    @property
    def merges(self) -> tuple[Pair, ...]:
        """The learning order is the order of merge priority; the smallest first."""
        return tuple(self._merges)

    @property
    def vocab_size(self) -> int:
        """The actual number of IDs, including the reserved special tokens."""
        return self.BASE_VOCAB_SIZE + len(self._merges)

    def _append_merge(self, pair: Pair) -> int:
        """Adding a rule after making sure it depends only on earlier tokens."""
        a, b = pair
        if a not in self._token_bytes or b not in self._token_bytes:
            raise ValueError("merge refers to an unknown or special token")
        if pair in self._ranks:
            raise ValueError("duplicate merge")
        rank = len(self._merges)
        new_id = self.BASE_VOCAB_SIZE + rank
        self._token_bytes[new_id] = self._token_bytes[a] + self._token_bytes[b]
        self._merges.append(pair)
        self._ranks[pair] = rank
        return new_id

    def fit(
        self, texts: Iterable[str], vocab_size: int, *, min_frequency: int = 2
    ) -> ByteBPETokenizer:
        """Learn to merge pairs from the training documents until reaching the target or running out of pairs.

        vocab_size is an upper limit including the reserved IDs, not a guarantee.
        Ties are broken by choosing the lexically smallest pair by the two IDs.
        The model's rules are reset when retraining succeeds.
        """
        target = _int_at_least(vocab_size, self.BASE_VOCAB_SIZE, "vocab_size")
        threshold = _int_at_least(min_frequency, 1, "min_frequency")
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("texts must be an iterable of separate strings")
        # an independent list for each document: BPE learns no pair that crosses two documents.
        documents = [_bytes_from_text(text) for text in texts]
        candidate = ByteBPETokenizer()

        while candidate.vocab_size < target:
            counts: Counter[Pair] = Counter()
            for ids in documents:
                counts.update(_pairs(ids))
            if not counts:
                break

            # the highest count first, then the lexically smallest pair, to guarantee determinism.
            pair = min(counts, key=lambda p: (-counts[p], p))
            if counts[pair] < threshold:
                break

            new_id = candidate._append_merge(pair)
            documents = [_merge(ids, pair, new_id) for ids in documents]

        self._merges = candidate._merges
        self._ranks = candidate._ranks
        self._token_bytes = candidate._token_bytes
        return self

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        """UTF-8 encoding by applying the known merge rules in the priority of their learning."""
        ids = _bytes_from_text(text)
        while len(ids) >= 2:
            # several rules may apply; we choose the one learned earliest.
            applicable = (pair for pair in _pairs(ids) if pair in self._ranks)
            pair = min(applicable, key=self._ranks.__getitem__, default=None)
            if pair is None:
                break
            new_id = self.BASE_VOCAB_SIZE + self._ranks[pair]
            ids = _merge(ids, pair, new_id)

        # adding special tokens is explicit, so text strings do not turn into commands.
        if add_bos:
            ids.insert(0, self.BOS_ID)
        if add_eos:
            ids.append(self.EOS_ID)
        return ids

    def decode(
        self,
        ids: Iterable[int],
        *,
        skip_special_tokens: bool = True,
        errors: str = "strict",
    ) -> str:
        """Restoring the bytes, then decoding UTF-8 once over the whole sequence.

        strict rejects invalid sequences; replace suits unfinished generation.
        When skipping special tokens is disabled, we reject their presence instead of inserting a conventional text.
        """
        if errors not in ("strict", "replace"):
            raise ValueError("errors must be 'strict' or 'replace'")
        parts: list[bytes] = []
        for token_id in ids:
            token_id = _int_at_least(token_id, 0, "token ID")
            if token_id in self.SPECIAL_IDS:
                if not skip_special_tokens:
                    raise ValueError(f"special token {token_id} has no text bytes")
                continue
            if token_id not in self._token_bytes:
                raise ValueError(f"unknown token ID: {token_id}")
            parts.append(self._token_bytes[token_id])
        # each token may stand for part of a multi-byte character; we do not decode each token alone.
        return b"".join(parts).decode("utf-8", errors=errors)

    def save(self, path: str | Path) -> None:
        """Saving the rules and IDs in a versioned JSON format."""
        payload = {
            "format": self.FORMAT,
            "version": self.VERSION,
            "special_tokens": {
                "pad": self.PAD_ID, "bos": self.BOS_ID, "eos": self.EOS_ID
            },
            "vocab_size": self.vocab_size,
            "merges": self._merges,
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        """Reading a locally trusted file and rebuilding the rules, checking their structure."""
        payload = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
        )
        fields = {"format", "version", "special_tokens", "vocab_size", "merges"}
        if not isinstance(payload, dict) or set(payload) != fields:
            raise ValueError("invalid tokenizer JSON fields")
        if (
            payload["format"] != cls.FORMAT
            or type(payload["version"]) is not int
            or payload["version"] != cls.VERSION
        ):
            raise ValueError("unsupported tokenizer format or version")
        special = payload["special_tokens"]
        expected = {"pad": cls.PAD_ID, "bos": cls.BOS_ID, "eos": cls.EOS_ID}
        if (
            not isinstance(special, dict)
            or set(special) != set(expected)
            or any(type(special[key]) is not int for key in expected)
            or special != expected
        ):
            raise ValueError("invalid special token IDs")

        merges = payload["merges"]
        if not isinstance(merges, list):
            raise ValueError("merges must be a list")
        size = _int_at_least(payload["vocab_size"], cls.BASE_VOCAB_SIZE, "vocab_size")
        if size != cls.BASE_VOCAB_SIZE + len(merges):
            raise ValueError("vocab_size does not match number of merges")
        tokenizer = cls()
        for item in merges:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("each merge must contain two IDs")
            pair = (
                _int_at_least(item[0], 0, "merge left ID"),
                _int_at_least(item[1], 0, "merge right ID"),
            )
            # it also rejects forward references, repetition and special tokens.
            tokenizer._append_merge(pair)
        return tokenizer
