"""CH26: the preference pair contract and the paired template for DPO."""
from __future__ import annotations
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import torch
from .chat_batch import ChatBatch, collate_chat_encodings, validate_chat_batch
from .chat_template import Message, encode_chat, encode_prompt, validate_messages
from .instruction_data import (
    SPLITS, _field_text, _strict_json, _json_bytes, _sha, normalize_request,
    load_instruction_splits, InstructionData, MESSAGE_FIELDS,
)
from .tokenizer import ByteBPETokenizer

FORMAT = "arabic_llm.preference_data"
VERSION = 1
MANIFEST_SHA256 = "a10f871a97a48b994b9b8aa26283d6d273427646b390940cd0e0873053f268cc"
FIELDS = frozenset({"id", "group_id", "language", "prompt", "chosen", "rejected", "provenance", "license"})
EXPECTED_COUNTS = {"train": 24, "val": 8, "test": 8}


@dataclass(frozen=True)
class PreferenceRecord:
    id: str
    group_id: str
    language: str
    prompt: tuple[Message, ...]
    chosen: str
    rejected: str
    provenance: str
    license: str

    def __post_init__(self) -> None:
        for name in ("id", "group_id", "language", "chosen", "rejected", "provenance", "license"):
            _field_text(getattr(self, name), name)
        if self.language not in ("ar", "en"):
            raise ValueError("language must be ar or en")
        if type(self.prompt) is not tuple:
            raise ValueError("prompt must be an immutable tuple")
        validate_messages(self.prompt, mode="prompt")
        # no historical answers; otherwise the CH24 mask would count earlier assistant tokens.
        if tuple(m.role for m in self.prompt) not in (("user",), ("system", "user")):
            raise ValueError("CH26 supports one user with optional system only")
        for msg in self.prompt:
            _field_text(msg.content, "prompt content")
        if normalize_request(self.chosen) == normalize_request(self.rejected):
            raise ValueError("chosen and rejected must differ after lexical normalization")

    def to_dict(self) -> dict:
        return {
            "id": self.id, "group_id": self.group_id, "language": self.language,
            "prompt": [{"role": m.role, "content": m.content} for m in self.prompt],
            "chosen": self.chosen, "rejected": self.rejected,
            "provenance": self.provenance, "license": self.license,
        }

    @classmethod
    def from_dict(cls, obj: object) -> PreferenceRecord:
        if type(obj) is not dict or set(obj) != FIELDS:
            raise ValueError("preference fields must match exact schema")
        raw = obj["prompt"]
        if type(raw) is not list:
            raise ValueError("prompt must be a JSON array")
        prompt = []
        for msg in raw:
            if type(msg) is not dict or set(msg) != MESSAGE_FIELDS:
                raise ValueError("message fields must be role and content")
            prompt.append(Message(msg["role"], msg["content"]))
        return cls(obj["id"], obj["group_id"], obj["language"], tuple(prompt),
                   obj["chosen"], obj["rejected"], obj["provenance"], obj["license"])


def _parse_preference_jsonl(raw: bytes) -> tuple[PreferenceRecord, ...]:
    lines = raw.decode("utf-8", errors="strict").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    rows = []
    for i, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"blank preference JSONL row at line {i}")
        try:
            rows.append(PreferenceRecord.from_dict(_strict_json(line)))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid preference row {i}: {exc}") from exc
    if not rows:
        raise ValueError("empty preference split")
    return tuple(rows)


def read_preference_jsonl(path: Path | str) -> tuple[PreferenceRecord, ...]:
    return _parse_preference_jsonl(Path(path).read_bytes())


def split_fingerprint(records: Sequence[PreferenceRecord]) -> str:
    return _sha(_json_bytes([r.to_dict() for r in records]))


def validate_preference_splits(
    splits: Mapping[str, Sequence[PreferenceRecord]], *,
    prior: InstructionData | None = None,
) -> dict:
    """IDs, groups and lexical fingerprints only; no proof of semantic independence."""
    if not isinstance(splits, Mapping) or set(splits) != set(SPLITS):
        raise ValueError("expected exactly train, val, test")
    ids: set[str] = set()
    owner: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    prompts: set[str] = set()
    pairs: set[str] = set()
    prior_ids: set[str] = set()
    prior_groups: set[str] = set()
    prior_user: set[str] = set()
    if prior is not None:
        for rows in prior.splits.values():
            for r in rows:
                prior_ids.add(r.id)
                prior_groups.add(r.group_id)
                prior_user.update(normalize_request(m.content) for m in r.messages if m.role == "user")
    counts_by_split: dict[str, dict] = {}
    for split in SPLITS:
        rows = splits[split]
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
            raise ValueError("nonempty preference sequence required")
        counts: Counter[str] = Counter()
        groups: set[str] = set()
        for r in rows:
            if type(r) is not PreferenceRecord:
                raise ValueError("expected PreferenceRecord")
            if r.id in ids or r.id in prior_ids:
                raise ValueError("duplicate preference id or CH24 collision")
            ids.add(r.id)
            if r.group_id in prior_groups:
                raise ValueError("CH24 group collision")
            if owner.setdefault(r.group_id, split) != split:
                raise ValueError("preference group leakage across splits")
            groups.add(r.group_id)
            members.setdefault(r.group_id, []).append(r.language)
            # we compare user even if system differs.
            user = normalize_request(r.prompt[-1].content)
            if user in prompts or user in prior_user:
                raise ValueError("duplicate normalized user prompt or CH24 collision")
            prompts.add(user)
            pair = _sha(_json_bytes([
                [(m.role, normalize_request(m.content)) for m in r.prompt],
                sorted((normalize_request(r.chosen), normalize_request(r.rejected))),
            ]))
            if pair in pairs:
                raise ValueError("duplicate normalized preference pair")
            pairs.add(pair)
            counts[r.language] += 1
        if set(counts) != {"ar", "en"}:
            raise ValueError("each split must contain both ar and en")
        counts_by_split[split] = {
            "records": len(rows), "groups": len(groups), "languages": dict(sorted(counts.items())),
        }
    for group, languages in members.items():
        if sorted(languages) != ["ar", "en"]:
            raise ValueError(f"preference group must contain exactly one ar and one en: {group}")
    return {
        "records": len(ids), "groups": len(owner), "splits": counts_by_split,
        "group_assignments": dict(sorted(owner.items())),
        "unique_normalized_user_prompts": len(prompts), "unique_normalized_pairs": len(pairs),
        "cross_split_group_overlap": 0, "normalized_user_prompt_overlap": 0,
        "normalized_pair_overlap": 0, "ch24_exact_user_prompt_overlap": 0 if prior is not None else None,
        "ch24_dataset_fingerprint": prior.fingerprint if prior is not None else None,
        "semantic_independence_proven": False,
    }


@dataclass(frozen=True)
class PreferenceData:
    splits: Mapping[str, tuple[PreferenceRecord, ...]]
    manifest: dict
    fingerprint: str
    split_fingerprints: Mapping[str, str]


def load_preference_splits(root: Path | str | None = None) -> PreferenceData:
    """Check the bytes and data of all the splits without a tokenizer or model."""
    if root is None:
        root = Path(__file__).resolve().parents[2]
    root = Path(root)
    data = root / "data/ch26"
    raw = (data / "manifest.json").read_bytes()
    if _sha(raw) != MANIFEST_SHA256:
        raise ValueError("preference manifest hash mismatch")
    manifest = _strict_json(raw.decode("utf-8", errors="strict"))
    if (type(manifest) is not dict or set(manifest) != {"format", "version", "files", "validation"}
            or manifest["format"] != FORMAT or type(manifest["version"]) is not int
            or manifest["version"] != VERSION):
        raise ValueError("unknown preference manifest schema")
    if type(manifest["files"]) is not dict or set(manifest["files"]) != set(SPLITS):
        raise ValueError("preference manifest split schema mismatch")
    splits = {}
    fps = {}
    for split in SPLITS:
        meta = manifest["files"][split]
        if type(meta) is not dict or set(meta) != {"sha256", "fingerprint"}:
            raise ValueError("preference file metadata schema mismatch")
        payload = (data / f"{split}.jsonl").read_bytes()
        if _sha(payload) != meta["sha256"]:
            raise ValueError(f"preference {split} file hash mismatch")
        rows = _parse_preference_jsonl(payload)
        if len(rows) != EXPECTED_COUNTS[split]:
            raise ValueError(f"preference {split} row count mismatch")
        splits[split] = rows
        fps[split] = split_fingerprint(rows)
        if fps[split] != meta["fingerprint"]:
            raise ValueError(f"preference {split} content fingerprint mismatch")
    prior = load_instruction_splits(root)  # CH24 is structural only, even for test.
    summary = validate_preference_splits(splits, prior=prior)
    if summary != manifest["validation"]:
        raise ValueError("preference manifest validation summary mismatch")
    fingerprint = _sha(_json_bytes({"manifest": MANIFEST_SHA256, "splits": fps}))
    return PreferenceData(MappingProxyType(splits), manifest, fingerprint, MappingProxyType(fps))


@dataclass(frozen=True)
class PreferenceBatch:
    """Each pair occupies a row with the same index in the chosen/rejected branches."""
    chosen: ChatBatch
    rejected: ChatBatch
    record_ids: tuple[str, ...]
    records: tuple[PreferenceRecord, ...]

    @property
    def pair_count(self) -> int:
        return len(self.record_ids)

    def to(self, device: str | torch.device) -> PreferenceBatch:
        validate_preference_batch(self)
        result = PreferenceBatch(self.chosen.to(device), self.rejected.to(device),
                                 self.record_ids, self.records)
        validate_preference_batch(result)
        return result


def _check_rows(records: tuple[PreferenceRecord, ...]) -> None:
    if type(records) is not tuple or not records or any(type(r) is not PreferenceRecord for r in records):
        raise ValueError("nonempty preference record tuple required")
    if len({r.id for r in records}) != len(records):
        raise ValueError("duplicate preference record ID in batch")
    if len({normalize_request(r.prompt[-1].content) for r in records}) != len(records):
        raise ValueError("duplicate normalized user in batch")


def collate_preference_records(records: Iterable[PreferenceRecord], tokenizer: ByteBPETokenizer, *,
                               max_context: int, device: str | torch.device = "cpu") -> PreferenceBatch:
    """Encode the same context with two complete answers; independent right padding, no truncation."""
    if not isinstance(tokenizer, ByteBPETokenizer):
        raise TypeError("expected ByteBPETokenizer")
    if isinstance(records, (str, bytes, bytearray)):
        raise TypeError("records must be preference records")
    rows = tuple(records)
    _check_rows(rows)
    chosen = [encode_chat(tokenizer, r.prompt + (Message("assistant", r.chosen),),
                          max_tokens=max_context) for r in rows]
    rejected = [encode_chat(tokenizer, r.prompt + (Message("assistant", r.rejected),),
                            max_tokens=max_context) for r in rows]
    kwargs = dict(vocab_size=tokenizer.vocab_size, max_context=max_context,
                  tokenizer=tokenizer, device=device)
    result = PreferenceBatch(collate_chat_encodings(chosen, **kwargs),
                             collate_chat_encodings(rejected, **kwargs),
                             tuple(r.id for r in rows), rows)
    validate_preference_batch(result)
    return result


def validate_preference_batch(batch: PreferenceBatch, *, max_context: int | None = None) -> None:
    """Check the match of the prefix, the ownership, the shift and the real order in each branch."""
    if type(batch) is not PreferenceBatch:
        raise TypeError("expected PreferenceBatch")
    _check_rows(batch.records)
    ids = tuple(r.id for r in batch.records)
    if type(batch.record_ids) is not tuple or batch.record_ids != ids:
        raise ValueError("preference record ID/order mismatch")
    c, r = batch.chosen, batch.rejected
    validate_chat_batch(c, max_context=max_context)
    validate_chat_batch(r, max_context=max_context)
    if (c.vocab_size != r.vocab_size or c.max_context != r.max_context
            or c.tokenizer_merges != r.tokenizer_merges or c.input_ids.device != r.input_ids.device
            or len(c.encodings) != batch.pair_count or len(r.encodings) != batch.pair_count):
        raise ValueError("preference branches have incompatible vocab/context/device/rows")
    cap = c.max_context if max_context is None else min(c.max_context, max_context)
    for i, record in enumerate(batch.records):
        prefix = encode_prompt(c.tokenizer, record.prompt, max_tokens=cap).ids
        for branch, reply in ((c, record.chosen), (r, record.rejected)):
            encoded = branch.encodings[i]
            expected = encode_chat(branch.tokenizer, record.prompt + (Message("assistant", reply),),
                                   max_tokens=cap)
            if encoded != expected or encoded.ids[:len(prefix)] != prefix:
                raise ValueError("preference branch/prompt/response mismatch")
            if len(encoded.ids) <= len(prefix) + 1:
                raise ValueError("response must contain content and EOS")
            # the target of ids[j] is at position j-1. We start after the assistant header and count EOS.
            expected_mask = torch.zeros_like(branch.assistant_candidate_mask[i])
            expected_mask[len(prefix) - 1:len(encoded.ids) - 1] = True
            if not torch.equal(branch.assistant_candidate_mask[i], expected_mask):
                raise ValueError("preference candidate mask must select final answer plus EOS only")
