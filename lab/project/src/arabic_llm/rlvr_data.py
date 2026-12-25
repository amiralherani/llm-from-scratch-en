"""CH27: arithmetic problems with a right answer derived from the task's structure, not from the model's text."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .chat_template import Message, validate_messages
from .instruction_data import (
    SPLITS, _field_text, _strict_json, _json_bytes, _sha, normalize_request,
    load_instruction_splits, InstructionData,
)
from .preference_data import PreferenceData, load_preference_splits
from .rlvr_reward import ArithmeticSpec
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

FORMAT = "arabic_llm.rlvr_data"
VERSION = 1
MANIFEST_SHA256 = "24a9ffb4bf9c9f7f4e8498d1e22d56ed3b563908294e88a4631ec75e9fb17136"
FIELDS = frozenset({
    "id", "group_id", "language", "operation", "operands", "expected",
    "messages", "provenance", "license",
})
EXPECTED_COUNTS = {"train": 24, "val": 8, "test": 8}
OPERATIONS = ("add", "sub", "mul", "exact_div")
_SYMBOLS = {"add": "+", "sub": "-", "mul": "×", "exact_div": "÷"}


def arithmetic_messages(spec: ArithmeticSpec, language: str) -> tuple[Message, ...]:
    """Deriving the prompt from the task's own structure; expected is not put into the prompt text."""
    if type(spec) is not ArithmeticSpec or type(language) is not str or language not in ("ar", "en"):
        raise ValueError("expected ArithmeticSpec and ar/en language")
    a, b = spec.operands
    # the brackets remove ambiguity when one of the two inputs is negative, without running text.
    def display(x: int) -> str:
        return f"({x})" if x < 0 else str(x)
    expression = f"{display(a)} {_SYMBOLS[spec.operation]} {display(b)}"
    if language == "ar":
        result = (Message("system", ar("rlvr_data_40")),
                  Message("user", f"\u0623\u0648\u062c\u062f \u0642\u064a\u0645\u0629 {expression}."))
    else:
        result = (Message("system", "Return only the integer."),
                  Message("user", f"Find the value of {expression}."))
    return validate_messages(result, mode="prompt")


def canonical_task_key(spec: ArithmeticSpec) -> tuple[str, int, int]:
    """Addition and multiplication are commutative: swapping the two inputs does not make an independent problem."""
    if type(spec) is not ArithmeticSpec:
        raise ValueError("expected ArithmeticSpec")
    a, b = spec.operands
    if spec.operation in ("add", "mul"):
        a, b = sorted((a, b))
    return (spec.operation, a, b)


@dataclass(frozen=True)
class RLVRRecord:
    id: str
    group_id: str
    language: str
    spec: ArithmeticSpec
    provenance: str
    license: str

    def __post_init__(self) -> None:
        for name in ("id", "group_id", "language", "provenance", "license"):
            _field_text(getattr(self, name), name)
        if type(self.spec) is not ArithmeticSpec:
            raise ValueError("expected ArithmeticSpec")
        if self.language not in ("ar", "en"):
            raise ValueError("language must be ar or en")
        arithmetic_messages(self.spec, self.language)

    @property
    def expected(self) -> int:
        return self.spec.expected

    @property
    def messages(self) -> tuple[Message, ...]:
        return arithmetic_messages(self.spec, self.language)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "group_id": self.group_id, "language": self.language,
            "operation": self.spec.operation, "operands": list(self.spec.operands),
            "expected": self.expected,
            "messages": [{"role": m.role, "content": m.content} for m in self.messages],
            "provenance": self.provenance, "license": self.license,
        }

    @classmethod
    def from_dict(cls, obj: object) -> RLVRRecord:
        if type(obj) is not dict or set(obj) != FIELDS:
            raise ValueError("RLVR fields must match exact schema")
        if type(obj["operands"]) is not list or len(obj["operands"]) != 2:
            raise ValueError("operands must be a JSON array of length two")
        spec = ArithmeticSpec(obj["operation"], tuple(obj["operands"]))
        row = cls(obj["id"], obj["group_id"], obj["language"], spec,
                  obj["provenance"], obj["license"])
        if type(obj["expected"]) is not int or obj["expected"] != row.expected:
            raise ValueError("gold answer does not match arithmetic operation")
        if obj["messages"] != row.to_dict()["messages"]:
            raise ValueError("messages do not match the derived arithmetic prompt")
        return row


def _parse_rlvr_jsonl(raw: bytes) -> tuple[RLVRRecord, ...]:
    lines = raw.decode("utf-8", errors="strict").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    rows = []
    for i, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"blank RLVR JSONL row at line {i}")
        try:
            rows.append(RLVRRecord.from_dict(_strict_json(line)))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid RLVR row {i}: {exc}") from exc
    if not rows:
        raise ValueError("empty RLVR split")
    return tuple(rows)


def read_rlvr_jsonl(path: Path | str) -> tuple[RLVRRecord, ...]:
    return _parse_rlvr_jsonl(Path(path).read_bytes())


def split_fingerprint(records: Sequence[RLVRRecord]) -> str:
    return _sha(_json_bytes([r.to_dict() for r in records]))


def validate_rlvr_splits(
    splits: Mapping[str, Sequence[RLVRRecord]], *,
    instruction: InstructionData | None = None,
    preference: PreferenceData | None = None,
) -> dict:
    """Separating the keys of problems, groups and lexical requests; not a proof of semantic independence."""
    if not isinstance(splits, Mapping) or set(splits) != set(SPLITS):
        raise ValueError("expected exactly train, val, test")
    ids: set[str] = set()
    owner: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    group_specs: dict[str, ArithmeticSpec] = {}
    task_owner: dict[tuple[str, int, int], str] = {}
    prompts: set[str] = set()
    prior_ids: set[str] = set()
    prior_groups: set[str] = set()
    prior_user: set[str] = set()
    if instruction is not None:
        for rows in instruction.splits.values():
            for r in rows:
                prior_ids.add(r.id)
                prior_groups.add(r.group_id)
                prior_user.update(normalize_request(m.content) for m in r.messages if m.role == "user")
    if preference is not None:
        for rows in preference.splits.values():
            for r in rows:
                prior_ids.add(r.id)
                prior_groups.add(r.group_id)
                prior_user.update(normalize_request(m.content) for m in r.prompt if m.role == "user")
    split_counts = {}
    for split in SPLITS:
        rows = splits[split]
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence) or not rows:
            raise ValueError("nonempty RLVR sequence required")
        counts: Counter[str] = Counter()
        ops: Counter[str] = Counter()
        results: Counter[str] = Counter()
        groups: set[str] = set()
        for r in rows:
            if type(r) is not RLVRRecord:
                raise ValueError("expected RLVRRecord")
            if r.id in ids or r.id in prior_ids:
                raise ValueError("duplicate RLVR id or CH24/26 collision")
            ids.add(r.id)
            if r.group_id in prior_groups:
                raise ValueError("CH24/26 group collision")
            if owner.setdefault(r.group_id, split) != split:
                raise ValueError("RLVR group leakage across splits")
            if group_specs.setdefault(r.group_id, r.spec) != r.spec:
                raise ValueError("members of bilingual group must share exact arithmetic spec")
            groups.add(r.group_id)
            members.setdefault(r.group_id, []).append(r.language)
            key = canonical_task_key(r.spec)
            if task_owner.setdefault(key, r.group_id) != r.group_id:
                raise ValueError("duplicate arithmetic key across groups")
            user = normalize_request(r.messages[-1].content)
            if user in prompts or user in prior_user:
                raise ValueError("duplicate normalized user prompt or CH24/26 collision")
            prompts.add(user)
            counts[r.language] += 1
            ops[r.spec.operation] += 1
            results[str(r.expected)] += 1
        if set(counts) != {"ar", "en"} or set(ops) != set(OPERATIONS):
            raise ValueError("each RLVR split must contain ar/en and all four operations")
        split_counts[split] = {
            "records": len(rows), "groups": len(groups),
            "languages": dict(sorted(counts.items())),
            "operations": dict(sorted(ops.items())),
            "expected_answer_counts": dict(sorted(results.items())),
        }
    for g, langs in members.items():
        if sorted(langs) != ["ar", "en"]:
            raise ValueError(f"RLVR group must contain exactly one ar and one en: {g}")
    return {
        "records": len(ids), "groups": len(owner), "splits": split_counts,
        "group_assignments": dict(sorted(owner.items())),
        "unique_normalized_user_prompts": len(prompts), "unique_arithmetic_keys": len(task_owner),
        "cross_split_group_overlap": 0, "arithmetic_key_overlap_across_groups": 0,
        "normalized_user_prompt_overlap": 0,
        "prior_exact_user_prompt_overlap": 0 if instruction is not None and preference is not None else None,
        "ch24_dataset_fingerprint": instruction.fingerprint if instruction is not None else None,
        "ch26_dataset_fingerprint": preference.fingerprint if preference is not None else None,
        "semantic_independence_proven": False,
    }


@dataclass(frozen=True)
class RLVRData:
    splits: Mapping[str, tuple[RLVRRecord, ...]]
    manifest: dict
    fingerprint: str
    split_fingerprints: Mapping[str, str]


def load_rlvr_splits(root: Path | str | None = None) -> RLVRData:
    """Checking the bytes and the contract only for all the splits; without tokenizing or inference."""
    if root is None:
        root = Path(__file__).resolve().parents[2]
    root = Path(root)
    data = root / "data/ch27"
    raw = (data / "manifest.json").read_bytes()
    if _sha(raw) != MANIFEST_SHA256:
        raise ValueError("RLVR manifest hash mismatch")
    manifest = _strict_json(raw.decode("utf-8", errors="strict"))
    if (type(manifest) is not dict or set(manifest) != {"format", "version", "files", "validation"}
            or manifest["format"] != FORMAT or type(manifest["version"]) is not int
            or manifest["version"] != VERSION):
        raise ValueError("unknown RLVR manifest schema")
    if type(manifest["files"]) is not dict or set(manifest["files"]) != set(SPLITS):
        raise ValueError("RLVR manifest split schema mismatch")
    splits, fps = {}, {}
    for split in SPLITS:
        meta = manifest["files"][split]
        if type(meta) is not dict or set(meta) != {"sha256", "fingerprint"}:
            raise ValueError("RLVR file metadata schema mismatch")
        payload = (data / f"{split}.jsonl").read_bytes()
        if _sha(payload) != meta["sha256"]:
            raise ValueError(f"RLVR {split} file hash mismatch")
        rows = _parse_rlvr_jsonl(payload)
        if len(rows) != EXPECTED_COUNTS[split]:
            raise ValueError(f"RLVR {split} row count mismatch")
        splits[split] = rows
        fps[split] = split_fingerprint(rows)
        if fps[split] != meta["fingerprint"]:
            raise ValueError(f"RLVR {split} content fingerprint mismatch")
    instruction = load_instruction_splits(root)
    preference = load_preference_splits(root)
    summary = validate_rlvr_splits(splits, instruction=instruction, preference=preference)
    if summary != manifest["validation"]:
        raise ValueError("RLVR manifest validation summary mismatch")
    fingerprint = _sha(_json_bytes({"manifest": MANIFEST_SHA256, "splits": fps}))
    return RLVRData(MappingProxyType(splits), manifest, fingerprint, MappingProxyType(fps))
