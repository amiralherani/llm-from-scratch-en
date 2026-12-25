"""CH24: a bilingual instruction data contract, and separating the groups without turning test into train."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
import unicodedata

from .chat_template import Message, validate_messages

SPLITS = ("train", "val", "test")
FIELDS = frozenset({"id", "group_id", "language", "messages", "provenance", "license"})
MESSAGE_FIELDS = frozenset({"role", "content"})
FORMAT = "arabic_llm.instruction_data"
VERSION = 1
# the manifest fingerprint of the original teaching set; it may not be replaced implicitly.
MANIFEST_SHA256 = "16438c3b2a69c81f31f75aed3de6c1e7725e70cba5dd034f218911d477d1a30c"
PRETRAIN_CORPUS_SHA256 = "1a40039e1a063ccf1f7004a06e668cfb1def90c87551f24c2d5c14368024fccb"


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8", errors="strict")


def _sha(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _strict_object(pairs: list[tuple[str, object]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _strict_json(text: str) -> object:
    def reject_constant(value: str) -> object:
        raise ValueError(f"nonstandard JSON constant: {value}")
    return json.loads(text, object_pairs_hook=_strict_object, parse_constant=reject_constant)


def _field_text(value: object, name: str) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonblank string without outer whitespace")
    value.encode("utf-8", errors="strict")
    if any(unicodedata.category(c) in ("Cc", "Cs") for c in value):
        raise ValueError(f"{name} must not contain control or surrogate characters")
    return value


def normalize_request(text: str) -> str:
    """NFKC/casefold/whitespace normalization for an exact lexical leak check."""
    if type(text) is not str:
        raise TypeError("text must be str")
    text.encode("utf-8", errors="strict")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass(frozen=True)
class InstructionRecord:
    id: str
    group_id: str
    language: str
    messages: tuple[Message, ...]
    provenance: str
    license: str

    def __post_init__(self) -> None:
        for name in ("id", "group_id", "language", "provenance", "license"):
            _field_text(getattr(self, name), name)
        if self.language not in ("ar", "en"):
            raise ValueError("language must be ar or en")
        if type(self.messages) is not tuple:
            raise ValueError("messages must be an immutable tuple")
        validate_messages(self.messages, mode="complete")
        for message in self.messages:
            if not message.content.strip():
                raise ValueError("instruction message must not be blank")
            if not normalize_request(message.content):
                raise ValueError("normalized instruction message must not be blank")

    def to_dict(self) -> dict:
        return {
            "id": self.id, "group_id": self.group_id, "language": self.language,
            "messages": [{"role": m.role, "content": m.content} for m in self.messages],
            "provenance": self.provenance, "license": self.license,
        }

    @classmethod
    def from_dict(cls, obj: object) -> InstructionRecord:
        if type(obj) is not dict or set(obj) != FIELDS:
            raise ValueError("instruction fields must match the exact record schema")
        raw = obj["messages"]
        if type(raw) is not list:
            raise ValueError("messages must be a JSON array")
        messages = []
        for row in raw:
            if type(row) is not dict or set(row) != MESSAGE_FIELDS:
                raise ValueError("message fields must be exactly role and content")
            messages.append(Message(row["role"], row["content"]))
        return cls(obj["id"], obj["group_id"], obj["language"], tuple(messages),
                   obj["provenance"], obj["license"])


@dataclass(frozen=True)
class PretrainMetadata:
    """Only hashes and IDs leave the scanner; no text is returned or tokenized."""
    ids: frozenset[str]
    group_ids: frozenset[str]
    normalized_text_sha256: frozenset[str]
    corpus_sha256: str


def pretrain_metadata(path: Path) -> PretrainMetadata:
    raw = Path(path).read_bytes()
    if _sha(raw) != PRETRAIN_CORPUS_SHA256:
        raise ValueError("pretrain corpus hash mismatch")
    ids: set[str] = set()
    groups: set[str] = set()
    hashes: set[str] = set()
    for line in raw.decode("utf-8", errors="strict").rstrip("\n").split("\n"):
        obj = _strict_json(line)
        if type(obj) is not dict or not {"id", "group_id", "text"} <= set(obj):
            raise ValueError("invalid pretrain record metadata")
        ident = _field_text(obj["id"], "pretrain id")
        if ident in ids:
            raise ValueError("duplicate pretrain id")
        ids.add(ident)
        groups.add(_field_text(obj["group_id"], "pretrain group id"))
        hashes.add(_sha(normalize_request(obj["text"]).encode("utf-8")))
    return PretrainMetadata(frozenset(ids), frozenset(groups), frozenset(hashes), _sha(raw))


def _parse_instruction_jsonl(raw: bytes) -> tuple[InstructionRecord, ...]:
    rows = []
    lines = raw.decode("utf-8", errors="strict").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for index, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"blank JSONL row at line {index}")
        try:
            rows.append(InstructionRecord.from_dict(_strict_json(line)))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid instruction at line {index}: {exc}") from exc
    if not rows:
        raise ValueError("instruction split must be nonempty")
    return tuple(rows)


def read_instruction_jsonl(path: Path) -> tuple[InstructionRecord, ...]:
    return _parse_instruction_jsonl(Path(path).read_bytes())


def _conversation_hash(record: InstructionRecord) -> str:
    return _sha(_json_bytes(record.to_dict()["messages"]))


def validate_instruction_splits(
    splits: Mapping[str, Sequence[InstructionRecord]], *,
    pretrain_metadata: PretrainMetadata | None = None
) -> dict:
    """All the members and limits are handled before any pass to the model; we drop no rows silently."""
    if not isinstance(splits, Mapping) or set(splits) != set(SPLITS):
        raise ValueError("expected train/val/test exactly")
    ids: set[str] = set()
    group_owner: dict[str, str] = {}
    conversations: set[str] = set()
    request_owner: dict[str, str] = {}
    split_counts: dict[str, dict] = {}
    group_members: dict[str, list[str]] = {}
    for split in SPLITS:
        rows = splits[split]
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not len(rows):
            raise ValueError(f"split {split} must be a nonempty sequence")
        counts: Counter[str] = Counter()
        groups: set[str] = set()
        for record in rows:
            if type(record) is not InstructionRecord:
                raise ValueError("expected InstructionRecord")
            if record.id in ids:
                raise ValueError(f"duplicate instruction id: {record.id}")
            ids.add(record.id)
            old = group_owner.setdefault(record.group_id, split)
            if old != split:
                raise ValueError(f"group leakage across splits: {record.group_id}")
            groups.add(record.group_id)
            group_members.setdefault(record.group_id, []).append(record.language)
            full_hash = _conversation_hash(record)
            if full_hash in conversations:
                raise ValueError("exact duplicate conversation")
            conversations.add(full_hash)
            for message in record.messages:
                normalized = normalize_request(message.content).encode("utf-8")
                content_hash = _sha(normalized)
                if message.role == "user":
                    prior = request_owner.setdefault(content_hash, split)
                    if prior != split:
                        raise ValueError("normalized user request leakage across splits")
                if pretrain_metadata is not None and content_hash in pretrain_metadata.normalized_text_sha256:
                    raise ValueError("normalized instruction message equals complete pretrain document")
            counts[record.language] += 1
            if pretrain_metadata is not None and (
                record.id in pretrain_metadata.ids or record.group_id in pretrain_metadata.group_ids
            ):
                raise ValueError("instruction id/group collides with pretrain metadata")
        if set(counts) != {"ar", "en"}:
            raise ValueError(f"split {split} must have both ar and en")
        split_counts[split] = {
            "records": len(rows), "groups": len(groups), "languages": dict(sorted(counts.items()))
        }
    # each group in this teaching sample is exactly one Arabic/English pair.
    for group, languages in group_members.items():
        if sorted(languages) != ["ar", "en"]:
            raise ValueError(f"group must contain one ar and one en: {group}")
    return {
        "records": len(ids), "groups": len(group_owner), "splits": split_counts,
        "group_assignments": dict(sorted(group_owner.items())),
        "unique_exact_conversations": len(conversations),
        "unique_normalized_user_requests": len(request_owner),
        "pretrain_metadata_checked": pretrain_metadata is not None,
        "pretrain_corpus_sha256": pretrain_metadata.corpus_sha256 if pretrain_metadata else None,
        "exact_conversation_overlap": 0, "cross_split_normalized_user_overlap": 0,
        "cross_split_group_overlap": 0,
    }


@dataclass(frozen=True)
class InstructionData:
    splits: Mapping[str, tuple[InstructionRecord, ...]]
    manifest: dict
    fingerprint: str
    split_fingerprints: Mapping[str, str]


def split_fingerprint(records: Sequence[InstructionRecord]) -> str:
    return _sha(_json_bytes([record.to_dict() for record in records]))


def load_instruction_splits(root: Path | str | None = None) -> InstructionData:
    """Check the contract's fingerprint first, then the content and the data rules; no tokenizing or training."""
    if root is None:
        root = Path(__file__).resolve().parents[2]
    root = Path(root)
    data = root / "data/ch24"
    raw = (data / "manifest.json").read_bytes()
    if _sha(raw) != MANIFEST_SHA256:
        raise ValueError("instruction manifest hash mismatch")
    manifest = _strict_json(raw.decode("utf-8", errors="strict"))
    if type(manifest) is not dict or manifest.get("format") != FORMAT or manifest.get("version") != VERSION:
        raise ValueError("unknown instruction manifest version")
    splits: dict[str, tuple[InstructionRecord, ...]] = {}
    fps: dict[str, str] = {}
    for split in SPLITS:
        payload = (data / f"{split}.jsonl").read_bytes()
        if _sha(payload) != manifest["files"][split]["sha256"]:
            raise ValueError(f"instruction {split} file hash mismatch")
        # the JSONL text that was hashed is the same one we parse.
        rows = _parse_instruction_jsonl(payload)
        splits[split] = rows
        fps[split] = split_fingerprint(rows)
        if fps[split] != manifest["files"][split]["fingerprint"]:
            raise ValueError(f"instruction {split} content fingerprint mismatch")
    metadata = pretrain_metadata(root / "data/ch02/corpus.jsonl")
    summary = validate_instruction_splits(splits, pretrain_metadata=metadata)
    if summary != manifest["validation"]:
        raise ValueError("instruction manifest validation summary mismatch")
    fingerprint = _sha(_json_bytes({"manifest": MANIFEST_SHA256, "splits": fps}))
    return InstructionData(MappingProxyType(splits), manifest, fingerprint, MappingProxyType(fps))
