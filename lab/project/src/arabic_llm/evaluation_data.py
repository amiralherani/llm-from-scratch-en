"""CH34: a bilingual evaluation set frozen before generation, with a verbal leak guard.

No generation and no training here. We read the available reference texts only to check that there is no
verbal repetition; we do not re-evaluate the CH23/27 tests or use their answers as examples.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import re
import unicodedata

from .chat_template import Message, validate_messages
from .instruction_data import _strict_json, _field_text, normalize_request
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

MANIFEST_SHA256 = "f94df17084965390805de6868a810853a9bf8c507620348dcc059ce48e6745e9"
FORMAT = "arabic_llm.evaluation_data"
VERSION = 1
SPLIT = "heldout_ch34"
LANGUAGES = ("ar", "en")
CATEGORIES = ("math", "reading", "boundary")
NEAR_THRESHOLD = 0.65
TASK_FIELDS = frozenset(("id", "group_id", "language", "category", "prompt",
                         "answer_kind", "expected", "provenance", "license"))
TEXT_FIELDS = frozenset(("id", "group_id", "language", "text",
                         "provenance", "license"))
COUNTS = {"tasks": 24, "task_groups": 12, "texts": 8, "text_groups": 4}
SYSTEM = {
    ("ar", "integer"): ar("evaluation_data_31"),
    ("en", "integer"): "Return only the integer.",
    ("ar", "choice"): ar("evaluation_data_33"),
    ("en", "choice"): "Write only A or B.",
}


def _validate_common(row, kind: str) -> None:
    for name in ("id", "group_id", "language", "provenance", "license"):
        _field_text(getattr(row, name), name)
    if row.language not in LANGUAGES:
        raise ValueError("language must be ar or en")
    if not re.fullmatch(rf"ch34-{kind}-[0-9]{{2}}", row.group_id):
        raise ValueError("invalid group ID")
    if row.id != f"{row.group_id}-{row.language}":
        raise ValueError("record ID must match group and language")
    if row.provenance != "original-authored-ch34-heldout-v1":
        raise ValueError("unexpected provenance")
    if row.license != "original teaching material for this educational project; no public license asserted":
        raise ValueError("unexpected license metadata")


@dataclass(frozen=True)
class TaskRecord:
    id: str
    group_id: str
    language: str
    category: str
    prompt: str
    answer_kind: str
    expected: str
    provenance: str
    license: str

    def __post_init__(self) -> None:
        _validate_common(self, "task")
        for name in ("category", "prompt", "answer_kind", "expected"):
            _field_text(getattr(self, name), name)
        if self.category not in CATEGORIES:
            raise ValueError("unknown category")
        if self.category == "math":
            if self.answer_kind != "integer" or not re.fullmatch(r"(?:0|-?[1-9][0-9]*)", self.expected):
                raise ValueError("math expects a canonical ASCII integer")
        elif self.answer_kind != "choice" or self.expected not in ("A", "B"):
            raise ValueError("reading/boundary expects choice A or B")
        elif self.prompt.count("A:") != 1 or self.prompt.count("B:") != 1:
            raise ValueError("choice prompt must contain exactly one A: and B:")
        elif self.prompt.index("A:") >= self.prompt.index("B:"):
            raise ValueError("choice options must appear in A then B order")
        if not normalize_request(self.prompt):
            raise ValueError("empty normalized prompt")
        validate_messages(self.messages, mode="prompt")

    @property
    def messages(self) -> tuple[Message, ...]:
        return (Message("system", SYSTEM[self.language, self.answer_kind]),
                Message("user", self.prompt))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, obj: object) -> TaskRecord:
        if type(obj) is not dict or set(obj) != TASK_FIELDS:
            raise ValueError("task fields must match the exact schema")
        return cls(**obj)


@dataclass(frozen=True)
class TextRecord:
    id: str
    group_id: str
    language: str
    text: str
    provenance: str
    license: str

    def __post_init__(self) -> None:
        _validate_common(self, "text")
        _field_text(self.text, "text")
        if not normalize_request(self.text):
            raise ValueError("empty normalized text")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, obj: object) -> TextRecord:
        if type(obj) is not dict or set(obj) != TEXT_FIELDS:
            raise ValueError("text fields must match the exact schema")
        return cls(**obj)


@dataclass(frozen=True)
class EvaluationData:
    tasks: tuple[TaskRecord, ...]
    texts: tuple[TextRecord, ...]
    manifest_sha256: str
    audit: dict


def _read_jsonl(raw: bytes) -> list[dict]:
    decoded = raw.decode("utf-8", errors="strict")
    if not decoded.endswith("\n"):
        raise ValueError("JSONL requires final newline")
    result = []
    for line in decoded.splitlines():
        if not line or line.strip() != line:
            raise ValueError("JSONL cannot contain empty lines or surrounding whitespace")
        obj = _strict_json(line)
        if type(obj) is not dict:
            raise ValueError("JSONL rows must be objects")
        result.append(obj)
    if not result:
        raise ValueError("empty JSONL is not allowed")
    return result


def _validate_groups(tasks: tuple[TaskRecord, ...], texts: tuple[TextRecord, ...]) -> None:
    if len(tasks) != COUNTS["tasks"] or len(texts) != COUNTS["texts"]:
        raise ValueError("frozen data row counts differ")
    rows = (*tasks, *texts)
    ids = [r.id for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate record ID")
    for records, kind in ((tasks, "task"), (texts, "text")):
        groups = defaultdict(list)
        for row in records:
            groups[row.group_id].append(row)
        if len(groups) != COUNTS[kind + "_groups"]:
            raise ValueError("frozen group count differs")
        for group in groups.values():
            if sorted(r.language for r in group) != ["ar", "en"]:
                raise ValueError("each group must have exactly one AR and one EN row")
            if kind == "task" and len({(r.category, r.answer_kind, r.expected) for r in group}) != 1:
                raise ValueError("bilingual task metadata/answer mismatch")
    if set(r.group_id for r in tasks) & set(r.group_id for r in texts):
        raise ValueError("task/text group overlap")
    if Counter((r.language, r.category) for r in tasks) != {
        (lang, category): 4 for lang in LANGUAGES for category in CATEGORIES
    }:
        raise ValueError("task categories must be balanced per language")
    if Counter((r.language, r.category, r.expected) for r in tasks if r.answer_kind == "choice") != {
        (lang, category, answer): 2 for lang in LANGUAGES
        for category in ("reading", "boundary") for answer in ("A", "B")
    }:
        raise ValueError("choice labels must be balanced")


def _near_form(text: str) -> str:
    # removing the vowel marks for the approximate check, not to change the real evaluation text.
    folded = unicodedata.normalize("NFKD", normalize_request(text))
    stripped = "".join(c for c in folded if not unicodedata.category(c).startswith("M") and c != "\u0640")
    return " ".join("".join(c if c.isalnum() else " " for c in stripped).split())


def _shingles(text: str) -> frozenset[str]:
    normalized = _near_form(text)
    if not normalized:
        return frozenset()
    if len(normalized) < 3:
        return frozenset([normalized])
    return frozenset(normalized[i:i+3] for i in range(len(normalized)-2))


def trigram_jaccard(a: str, b: str) -> float:
    """An approximate verbal criterion; it does not detect semantic rewording or translation."""
    left, right = _shingles(a), _shingles(b)
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _scan_prior(raw: bytes, source: str) -> list[tuple[str, str, str]]:
    result = []
    for row in _read_jsonl(raw):
        rid = _field_text(row.get("id"), "prior id")
        if "text" in row:
            # the CH01 sample includes new lines: we do not use the _field_text guard for the earlier text.
            if type(row["text"]) is not str or not normalize_request(row["text"]):
                raise ValueError("invalid prior text")
            result.append((source, rid + ":text", row["text"]))
            continue
        messages = row.get("messages", row.get("prompt"))
        if type(messages) is not list or not messages:
            raise ValueError("unrecognized prior data row")
        user_parts = []
        for i, msg in enumerate(messages):
            if type(msg) is not dict or set(msg) != {"role", "content"}:
                raise ValueError("invalid prior message")
            if msg["role"] == "user":
                content = _field_text(msg["content"], "prior user content")
                user_parts.append(content)
                result.append((source, f"{rid}:user:{i}", content))
        if not user_parts:
            raise ValueError("prior row without a user message")
        if len(user_parts) > 1:
            result.append((source, rid + ":all_users", " ".join(user_parts)))
    return result


def audit_contamination(tasks: tuple[TaskRecord, ...], texts: tuple[TextRecord, ...],
                        sources: dict[str, bytes]) -> dict:
    """Checking NFKC matches and character trigrams for each text/prompt across the available sources.

    We keep the IDs of the matches, not the earlier text. The fixed system prompt is not checked, on purpose;
    the chat template is shared on purpose. The internal comparison leaves out the translations of the same group.
    """
    prior = []
    file_counts = {}
    for source in sorted(sources):
        rows = _scan_prior(sources[source], source)
        file_counts[source] = len(rows)
        prior.extend(rows)
    if not prior:
        raise ValueError("prior sources must be nonempty")
    current = [(r.id, r.group_id, r.prompt) for r in tasks] + [(r.id, r.group_id, r.text) for r in texts]
    prior_prepared = [(src, rid, normalize_request(txt), _shingles(txt)) for src, rid, txt in prior]
    prepared = [(rid, group, normalize_request(txt), _shingles(txt)) for rid, group, txt in current]
    exact_hits, near_hits = [], []
    max_prior = max_internal = 0.0
    prior_pairs = internal_pairs = 0

    def compare(left, right) -> float:
        union = left | right
        return len(left & right) / len(union) if union else 0.0

    def record(match: dict, score: float, exact: bool) -> None:
        if exact:
            exact_hits.append(match)
        if score >= NEAR_THRESHOLD:
            near_hits.append(match | {"jaccard": score})

    for rid, group, normalized, grams in prepared:
        for source, other, other_normalized, other_grams in prior_prepared:
            score = compare(grams, other_grams)
            prior_pairs += 1
            max_prior = max(max_prior, score)
            record({"id": rid, "other_id": other, "source": source}, score,
                   normalized == other_normalized)
    for i, (rid, group, normalized, grams) in enumerate(prepared):
        for other, other_group, other_normalized, other_grams in prepared[i+1:]:
            if group == other_group:
                continue
            score = compare(grams, other_grams)
            internal_pairs += 1
            max_internal = max(max_internal, score)
            record({"id": rid, "other_id": other, "source": "heldout_other_group"}, score,
                   normalized == other_normalized)
    return {
        "status": "PASS" if not exact_hits and not near_hits else "FAIL",
        "threshold": NEAR_THRESHOLD,
        "candidate_rows": len(current),
        "prior_files": len(sources),
        "prior_source_units_by_file": file_counts,
        "prior_source_units": len(prior),
        "prior_comparisons": prior_pairs,
        "heldout_other_group_comparisons": internal_pairs,
        "max_prior_trigram_jaccard": max_prior,
        "max_heldout_other_group_trigram_jaccard": max_internal,
        "exact_hits": exact_hits, "near_hits": near_hits,
        "limitations": [
            "Lexical only; no proof against semantic paraphrases or translations.",
            "Available project data JSONL only; not external corpora or model provenance.",
            "All prior splits scanned as strings only; no reuse of their labels or scores.",
            "Repeated prior units across prepared/raw files counted as separate comparisons.",
            "Shared system/chat framing and translations within heldout group are excluded.",
        ],
    }


def load_evaluation_data(root: Path) -> EvaluationData:
    """An exclusive load of the frozen release manifest; reject changes before any forward."""
    root = Path(root)
    raw = (root / "data/ch34/manifest.json").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("CH34 frozen manifest SHA-256 mismatch")
    manifest = _strict_json(raw.decode("utf-8", errors="strict"))
    if (
        type(manifest) is not dict or set(manifest) != {
            "format", "version", "split", "frozen_before_generation", "counts",
            "files", "prior_sources", "audit_contract"
        } or manifest["format"] != FORMAT or type(manifest["version"]) is not int
        or manifest["version"] != VERSION or manifest["split"] != SPLIT
        or manifest["frozen_before_generation"] is not True or manifest["counts"] != COUNTS
    ):
        raise ValueError("invalid manifest")
    paths = {"data/ch34/tasks.jsonl", "data/ch34/texts.jsonl"}
    if set(manifest["files"]) != paths:
        raise ValueError("invalid manifest file set")
    # we restrict the earlier source folders to those pinned in the manifest. A later chapter can add
    # a new folder without invalidating the historical CH34 experiment, but changing/adding a file inside
    # one of the earlier source folders is detected.
    prior_dirs = {Path(name).parts[1] for name in manifest["prior_sources"]}
    prior_paths = {
        p.relative_to(root).as_posix()
        for directory in prior_dirs
        for p in (root / "data" / directory).rglob("*.jsonl")
    }
    if set(manifest["prior_sources"]) != prior_paths:
        raise ValueError("prior data source inventory changed")

    def checked_sources(mapping: dict) -> dict[str, bytes]:
        output = {}
        for name, expected in sorted(mapping.items()):
            content = (root / name).read_bytes()
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"data SHA-256 mismatch: {name}")
            output[name] = content
        return output

    files = checked_sources(manifest["files"])
    prior = checked_sources(manifest["prior_sources"])
    tasks = tuple(TaskRecord.from_dict(r) for r in _read_jsonl(files["data/ch34/tasks.jsonl"]))
    texts = tuple(TextRecord.from_dict(r) for r in _read_jsonl(files["data/ch34/texts.jsonl"]))
    _validate_groups(tasks, texts)
    audit = audit_contamination(tasks, texts, prior)
    if audit["status"] != "PASS":
        raise ValueError("CH34 contamination gate failed")
    return EvaluationData(tasks, texts, MANIFEST_SHA256, audit)
