"""Engineering a small corpus: a JSONL contract, removing exact duplicates, a reproducible split."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import unicodedata

SPLIT_NAMES = ("train", "val", "test")
LANGUAGES = frozenset({"ar", "en", "mixed", "other"})
SPLIT_POLICIES = frozenset({"group_hash", "group_stratified_hash_rank"})
FIELDS = frozenset({"id", "text", "language", "source", "license", "group_id"})


def _utf8(value: str) -> bytes:
    return value.encode("utf-8", errors="strict")


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Document:
    """A complete document with metadata declared by the input; it is not a verified license."""

    id: str
    text: str
    language: str
    source: str
    license: str
    group_id: str

    def __post_init__(self) -> None:
        for field in sorted(FIELDS):
            value = getattr(self, field)
            if type(value) is not str:
                raise ValueError(f"{field} must be a string")
            try:
                _utf8(value)
            except UnicodeEncodeError as exc:
                raise ValueError(f"{field} must contain valid UTF-8 text") from exc
            if field == "text":
                if not value:
                    raise ValueError("text must not be empty")
            else:
                if not value.strip() or value != value.strip():
                    raise ValueError(f"{field} must be nonblank, with no outer whitespace")
                if any(ord(c) < 32 or ord(c) == 127 for c in value):
                    raise ValueError(f"{field} must not contain ASCII control characters")
        if self.language not in LANGUAGES:
            raise ValueError(f"unsupported language tag: {self.language!r}")

    @property
    def text_sha256(self) -> str:
        return _sha256(_utf8(self.text))


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON field: {key}")
        out[key] = value
    return out


def read_corpus(path: str | Path) -> list[Document]:
    """Accepts one JSON line per document, without skipping a bad line or changing the text."""
    docs: list[Document] = []
    ids: set[str] = set()
    with Path(path).open("r", encoding="utf-8", errors="strict") as stream:
        for number, line in enumerate(stream, 1):
            try:
                obj = json.loads(line, object_pairs_hook=_unique_object)
                if not isinstance(obj, dict) or set(obj) != FIELDS:
                    raise ValueError(f"expected exactly fields {sorted(FIELDS)}")
                doc = Document(**obj)
                if doc.id in ids:
                    raise ValueError(f"duplicate document ID: {doc.id}")
                ids.add(doc.id)
                docs.append(doc)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"invalid corpus record at line {number}: {exc}") from exc
    if not docs:
        raise ValueError("corpus must contain at least one record")
    return docs


def _validate_documents(records: Iterable[Document]) -> list[Document]:
    docs = list(records)
    if not docs:
        raise ValueError("corpus must contain at least one record")
    seen: set[str] = set()
    for d in docs:
        if not isinstance(d, Document):
            raise TypeError("records must be Document instances")
        if d.id in seen:
            raise ValueError(f"duplicate document ID: {d.id}")
        seen.add(d.id)
    return sorted(docs, key=lambda d: d.id)


def _serialize(docs: Iterable[Document]) -> bytes:
    """A fixed canonical representation in ID order; each line ends with one LF."""
    return _utf8("".join(
        _canonical_json(asdict(doc)) + "\n" for doc in sorted(docs, key=lambda d: d.id)
    ))


def _check_split_settings(seed: int, ratios: Sequence[int]) -> None:
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not isinstance(ratios, (tuple, list)) or len(ratios) != 3:
        raise ValueError("ratios must be three positive integer percentages")
    if any(type(n) is not int or n <= 0 for n in ratios) or sum(ratios) != 100:
        raise ValueError("ratios must be positive integers summing to 100")


def _group_digest(group_id: str, seed: int) -> bytes:
    if type(seed) is not int or type(group_id) is not str or not group_id.strip():
        raise ValueError("expected integer seed and nonblank group_id")
    return hashlib.sha256(_utf8(_canonical_json([seed, group_id]))).digest()


def group_bucket(group_id: str, seed: int = 2026) -> int:
    """A deterministic bucket 0..99; it does not use Python's per-process hash."""
    prefix = _group_digest(group_id, seed)[:8]
    return int.from_bytes(prefix, "big") % 100


def _largest_remainders(n: int, ratios: Sequence[int]) -> tuple[int, ...]:
    """Distributing the total number of groups; ties go to train, then val, then test."""
    products = [n * p for p in ratios]
    counts = [v // 100 for v in products]
    order = sorted(range(3), key=lambda i: (-(products[i] % 100), i))
    for i in order[:n - sum(counts)]:
        counts[i] += 1
    return tuple(counts)


def _split_name(bucket: int, ratios: Sequence[int]) -> str:
    if bucket < ratios[0]:
        return "train"
    if bucket < ratios[0] + ratios[1]:
        return "val"
    return "test"


def validate_splits(splits: Mapping[str, Iterable[Document]]) -> None:
    """Rejects individuals, repeated content, and a group spread over different splits."""
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError("splits must contain exactly train, val and test")
    ids: set[str] = set()
    texts: set[bytes] = set()
    groups: dict[str, str] = {}
    for name in SPLIT_NAMES:
        docs = list(splits[name])
        if not docs:
            raise ValueError(f"empty split: {name}")
        for doc in docs:
            if not isinstance(doc, Document):
                raise TypeError("splits must contain Document instances")
            if doc.id in ids:
                raise ValueError(f"duplicate document ID: {doc.id}")
            ids.add(doc.id)
            raw = _utf8(doc.text)
            if raw in texts:
                raise ValueError(f"duplicate exact text in prepared splits: {doc.id}")
            texts.add(raw)
            if doc.group_id in groups and groups[doc.group_id] != name:
                raise ValueError(f"group straddles splits: {doc.group_id}")
            groups[doc.group_id] = name


@dataclass(frozen=True)
class PreparedCorpus:
    """The setup's output; the splits are ordered by ID and the manifest holds no time-based paths."""

    splits: dict[str, tuple[Document, ...]]
    manifest: dict[str, object]


def prepare_corpus(
    records: Iterable[Document], *, seed: int = 2026,
    ratios: Sequence[int] = (80, 10, 10),
    split_policy: str = "group_hash",
) -> PreparedCorpus:
    """Remove exact matches first, then separate document families within a small corpus.

    An exact match joins the two source groups into one compound, to avoid spreading their relatives.
    group_hash assigns groups by an independent hash bucket.
    group_stratified_hash_rank orders the groups within a language-tag stratum
    and applies the group quotas by floors and the largest remainders.
    We guarantee no exact document share or coverage of a given language, and do not detect semantic repetition.
    """
    _check_split_settings(seed, ratios)
    if not isinstance(split_policy, str) or split_policy not in SPLIT_POLICIES:
        raise ValueError("unsupported split_policy")
    docs = _validate_documents(records)
    by_text: dict[bytes, list[Document]] = defaultdict(list)
    for doc in docs:
        by_text[_utf8(doc.text)].append(doc)
    parents = {doc.group_id: doc.group_id for doc in docs}

    def find(group: str) -> str:
        root = group
        while parents[root] != root:
            root = parents[root]
        while group != root:
            parent = parents[group]
            parents[group] = root
            group = parent
        return root

    def union(a: str, b: str) -> None:
        a, b = find(a), find(b)
        # the root of each compound is the smallest ID; independent of the input order.
        if a != b:
            low, high = sorted((a, b))
            parents[high] = low

    retained: list[Document] = []
    duplicates: list[dict[str, str]] = []
    # docs are sorted; the first occurrence of a content is the smallest ID.
    for group in by_text.values():
        keep = group[0]
        retained.append(keep)
        for other in group[1:]:
            # a license or language conflict needs a fix of the source data, not a guess.
            if (keep.license, keep.language) != (other.license, other.language):
                raise ValueError(
                    f"conflicting language or license for exact duplicate: "
                    f"{keep.id}, {other.id}"
                )
            union(keep.group_id, other.group_id)
            duplicates.append({
                "kept_id": keep.id,
                "discarded_id": other.id,
                "kept_group_id": keep.group_id,
                "discarded_group_id": other.group_id,
                "discarded_source": other.source,
                "text_sha256": keep.text_sha256,
            })

    # the compound group's stratum: all the language tags declared by its remaining documents.
    # no document is changed and no item is separated from its family to improve the quota.
    languages_by_group: dict[str, set[str]] = defaultdict(set)
    for doc in retained:
        languages_by_group[find(doc.group_id)].add(doc.language)
    group_strata = {g: tuple(sorted(labels)) for g, labels in languages_by_group.items()}
    canonical_groups = sorted(group_strata)
    by_stratum: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for canonical_id in canonical_groups:
        by_stratum[group_strata[canonical_id]].append(canonical_id)

    group_ranks: dict[str, int] = {}
    canonical_assignment: dict[str, str] = {}
    strata: list[dict[str, object]] = []
    if split_policy == "group_hash":
        for canonical_id in canonical_groups:
            canonical_assignment[canonical_id] = _split_name(
                group_bucket(canonical_id, seed), ratios
            )
    else:
        for labels, groups in sorted(by_stratum.items()):
            ranked = sorted(groups, key=lambda g: (_group_digest(g, seed), g))
            counts = _largest_remainders(len(ranked), ratios)
            cursor = 0
            for split, count in zip(SPLIT_NAMES, counts):
                for rank in range(cursor, cursor + count):
                    canonical_id = ranked[rank]
                    canonical_assignment[canonical_id] = split
                    group_ranks[canonical_id] = rank  # the rank starts from zero
                cursor += count
            strata.append({
                "languages": list(labels),
                "canonical_group_count": len(ranked),
                "group_quotas": dict(zip(SPLIT_NAMES, counts)),
            })

    group_assignment = []
    assignments: dict[str, str] = {}
    for group_id in sorted(parents):
        representative = find(group_id)
        split = canonical_assignment[representative]
        assignments[group_id] = split
        entry = {
            "group_id": group_id, "canonical_group_id": representative, "split": split,
        }
        if split_policy == "group_hash":
            entry["bucket"] = group_bucket(representative, seed)
        else:
            entry.update({
                "stratum_languages": list(group_strata[representative]),
                "rank_in_stratum_zero_based": group_ranks[representative],
                "rank_sha256": _group_digest(representative, seed).hex(),
                "diagnostic_bucket": group_bucket(representative, seed),
            })
        group_assignment.append(entry)

    parts: dict[str, list[Document]] = {name: [] for name in SPLIT_NAMES}
    for doc in retained:
        parts[assignments[doc.group_id]].append(doc)
    splits = {
        name: tuple(sorted(parts[name], key=lambda d: d.id)) for name in SPLIT_NAMES
    }
    validate_splits(splits)

    stats: dict[str, dict[str, object]] = {}
    for name, items in splits.items():
        stats[name] = {
            "count": len(items),
            "language_counts": dict(sorted(Counter(d.language for d in items).items())),
            "declared_group_count": len({d.group_id for d in items}),
            "canonical_group_count": len({find(d.group_id) for d in items}),
            "text_utf8_bytes": sum(len(_utf8(d.text)) for d in items),
            "sha256": _sha256(_serialize(items)),
        }

    manifest: dict[str, object] = {
        "format": "arabic_llm.corpus_manifest",
        "version": 1,
        "input_count": len(docs),
        "input_canonical_sha256": _sha256(_serialize(docs)),
        "unique_count": len(retained),
        "duplicate_count": len(duplicates),
        "duplicates": sorted(duplicates, key=lambda d: d["discarded_id"]),
        "seed": seed,
        "ratios_percent": dict(zip(SPLIT_NAMES, ratios)),
        "split_policy": split_policy,
        "split_policy_description": (
            "sha256(JSON([seed,canonical_group_id]))[:8] big-endian mod 100"
            if split_policy == "group_hash" else
            "language-label strata of retained canonical groups; full SHA256 rank; "
            "largest remainders of group quotas, ties train,val,test; "
            "diagnostic_bucket not used for assignment"
        ),
        "strata": strata,
        "text_policy": "exact UTF-8 bytes; no normalization",
        "group_assignments": group_assignment,
        "splits": stats,
    }
    return PreparedCorpus(splits, manifest)


def write_prepared(prepared: PreparedCorpus, directory: str | Path) -> None:
    """Write the bytes that match the manifest's fingerprints, and write nothing if the contract is broken."""
    if not isinstance(prepared, PreparedCorpus):
        raise TypeError("expected PreparedCorpus")
    validate_splits(prepared.splits)
    payloads = {name: _serialize(items) for name, items in prepared.splits.items()}
    for name in SPLIT_NAMES:
        if prepared.manifest["splits"][name]["sha256"] != _sha256(payloads[name]):
            raise ValueError(f"manifest hash mismatch: {name}")
    manifest_bytes = _utf8(json.dumps(
        prepared.manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ) + "\n")
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        (target / f"{name}.jsonl").write_bytes(payloads[name])
    (target / "manifest.json").write_bytes(manifest_bytes)


def near_duplicate_pairs(
    records: Iterable[Document], *, threshold: float = 0.85,
    shingle_size: int = 5, max_docs: int = 200, max_chars: int = 4096
) -> list[dict[str, object]]:
    """An optional O(n²) diagnosis on an NFC/casefold/whitespace copy; it does not change the corpus.

    A small example of Jaccard similarity for sets of adjacent characters. Going past its limits is refused,
    so it does not silently cut a document, and it removes no document based on the result.
    """
    if (type(threshold) not in (float, int) or not 0 < threshold <= 1
            or not math.isfinite(threshold)):
        raise ValueError("threshold must be finite in (0,1]")
    if any(type(n) is not int or n <= 0 for n in (shingle_size, max_docs, max_chars)):
        raise ValueError("shingle_size and diagnostic bounds must be positive integers")
    docs = _validate_documents(records)
    if len(docs) > max_docs:
        raise ValueError("near-duplicate diagnostic exceeds max_docs")
    shingles: list[set[str]] = []
    for doc in docs:
        # normalization for the diagnosis only; Document.text stays unchanged.
        value = " ".join(unicodedata.normalize("NFC", doc.text).casefold().split())
        if max(len(doc.text), len(value)) > max_chars:
            raise ValueError(f"near-duplicate diagnostic exceeds max_chars: {doc.id}")
        shingles.append(
            {value[i:i + shingle_size] for i in range(len(value) - shingle_size + 1)}
            if len(value) >= shingle_size else {value}
        )
    result: list[dict[str, object]] = []
    for i, a in enumerate(shingles):
        for j in range(i + 1, len(shingles)):
            b = shingles[j]
            similarity = len(a & b) / len(a | b)
            if similarity >= threshold:
                result.append({
                    "id_a": docs[i].id,
                    "id_b": docs[j].id,
                    "similarity": similarity,
                })
    return result
