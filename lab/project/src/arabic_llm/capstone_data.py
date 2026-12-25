"""CH37: building a new data contract and an independent tokenizer for a small smoke sample.

For the CH37 run only: no call to the historical load_frozen_data and no tokenizing of test.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import MappingProxyType
import unicodedata

from .corpus import Document, SPLIT_NAMES, prepare_corpus, read_corpus, validate_splits
from .data_contract import FrozenData
from .model_budget import parameter_counts
from .model_config import ModelConfig, load_model_config
from .tokenizer import ByteBPETokenizer


DEFAULT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = "configs/capstone/ch37.json"
CONFIG_SHA256 = "9393ffc0d018028ad4262fdc149d7b5dd04ba4419bd9297346d7e4cf49390161"
SOURCE = "original generated teaching text for CH37 capstone smoke; no external sources"
LICENSE = "original teaching text for this educational project; no public license asserted"
EXPECTED_COUNTS = dict(zip(SPLIT_NAMES, (28, 6, 6)))
OUTPUT_FILES = ("tokenizer.json", "model_config.json", "data_manifest.json")


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def _read_verified(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"CH37 frozen SHA-256 mismatch: {path.name}")
    return raw


def load_smoke_config(root: str | Path = DEFAULT_ROOT) -> dict:
    """Check the same frozen bytes before building the experiment."""
    cfg = json.loads(_read_verified(Path(root) / CONFIG_PATH, CONFIG_SHA256))
    if (cfg["chapter"], cfg["version"], cfg["format"]) != (
        37, 1, "arabic_llm.ch37_capstone_smoke"
    ):
        raise ValueError("not CH37 smoke config")
    return cfg


def normalized_key(text: str) -> str:
    """A copy for diagnosis only; we do not change the text that goes into the tokenizer."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def validate_capstone_documents(records: Iterable[Document]) -> tuple[Document, ...]:
    """Reject duplicates (even after limited normalization), and bad metadata or groups."""
    docs = tuple(records)
    if len(docs) != sum(EXPECTED_COUNTS.values()):
        raise ValueError("expected exactly 40 original CH37 documents")
    ids, text_keys = set(), set()
    groups: dict[str, list[str]] = defaultdict(list)
    for d in docs:
        if not isinstance(d, Document):
            raise TypeError("capstone records must be Document instances")
        if d.id in ids:
            raise ValueError("duplicate document id")
        if (d.source, d.license) != (SOURCE, LICENSE):
            raise ValueError("unexpected corpus provenance")
        if d.language not in ("ar", "en") or d.id != d.group_id + "-" + d.language:
            raise ValueError("invalid language or group/id binding")
        if re.fullmatch(r"ch37-[0-9]{2}-[a-z0-9-]+", d.group_id) is None:
            raise ValueError("invalid CH37 group id")
        text = d.text
        if (not text.strip() or any(unicodedata.category(c) in ("Cc", "Cs") for c in text)
                or len(text.encode("utf-8", errors="strict")) > 2048):
            raise ValueError("invalid CH37 document text")
        key = normalized_key(text)
        if key in text_keys:
            raise ValueError("duplicate normalized document text")
        ids.add(d.id)
        text_keys.add(key)
        groups[d.group_id].append(d.language)
    if len(groups) != 20 or any(sorted(g) != ["ar", "en"] for g in groups.values()):
        raise ValueError("every group must contain exactly one Arabic and one English document")
    return tuple(sorted(docs, key=lambda d: d.id))


def split_capstone_documents(records: Iterable[Document], cfg: dict):
    """Group by topic/language, then a deterministic split before calling BPE."""
    docs = validate_capstone_documents(records)
    data = cfg["data"]
    prepared = prepare_corpus(docs, seed=data["split_seed"], ratios=data["ratios"],
                              split_policy=data["split_policy"])
    validate_splits(prepared.splits)
    if prepared.manifest["duplicate_count"] != 0:
        raise ValueError("unexpected deduplication of verified corpus")
    expected = sorted(d.id for d in docs)
    actual = sorted(d.id for split in prepared.splits.values() for d in split)
    if actual != expected:
        raise ValueError("split coverage mismatch")
    for split, count in EXPECTED_COUNTS.items():
        items = prepared.splits[split]
        if len(items) != count or Counter(d.language for d in items) != {
            "ar": count // 2, "en": count // 2
        }:
            raise ValueError("unexpected grouped bilingual split counts")
    return prepared


@dataclass(frozen=True)
class PreparedData:
    cfg: dict
    profile: ModelConfig
    frozen_data: FrozenData
    tokenizer_path: Path
    tokenizer: ByteBPETokenizer
    manifest_path: Path
    config_sha256: str


def prepare_capstone_data(output_dir: str | Path, *, root: str | Path = DEFAULT_ROOT
                          ) -> PreparedData:
    """From the frozen corpus to tokenizer, configuration and manifest files that can be reproduced.

    Reject collisions with existing files. The tokenizer learns train only; we do not pass test
    to fit or encode. The chapter's test watches these limits by tracking the calls.
    """
    root, output = Path(root), Path(output_dir)
    cfg = load_smoke_config(root)
    data = cfg["data"]
    raw = _read_verified(root / data["path"], data["sha256"])
    _read_verified(root / data["datacard_path"], data["datacard_sha256"])
    output.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_FILES:
        path = output / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"CH37 will not overwrite {name}")
    # read the same bytes whose fingerprint we checked.
    with TemporaryDirectory(prefix="ch37-data-") as tmp:
        temp = Path(tmp)
        corpus_path = temp / "corpus.jsonl"
        corpus_path.write_bytes(raw)
        prepared = split_capstone_documents(read_corpus(corpus_path), cfg)
        splits = prepared.splits
        training_texts = tuple(d.text for d in splits["train"])
        tokenizer = ByteBPETokenizer().fit(training_texts, data["vocab_target"],
                                           min_frequency=data["min_frequency"])
        tok_file = temp / "tokenizer.json"
        tokenizer.save(tok_file)
        tok_sha = sha256(tok_file.read_bytes()).hexdigest()
        profile = ModelConfig(**cfg["model"], vocab_size=tokenizer.vocab_size,
                              binding_mode="frozen", tokenizer_sha256=tok_sha)
        model_file = temp / "model_config.json"
        model_file.write_bytes(_json_bytes(profile.to_dict()))
        if load_model_config(model_file, tokenizer_path=tok_file) != profile:
            raise ValueError("model/tokenizer binding did not roundtrip")

        # a test of the byte round trip and of counting the targets in train and val only.
        stats = {}
        for split in ("train", "val"):
            rows = []
            for d in splits[split]:
                ids = tokenizer.encode(d.text)
                if tokenizer.decode(ids, skip_special_tokens=False) != d.text:
                    raise ValueError("BPE Unicode roundtrip failed")
                rows.append({"id": d.id, "content_tokens": len(ids),
                             "target_tokens": len(ids) + 1})
            stats[split] = {"documents": len(rows), "roundtrip_documents": len(rows),
                            "content_tokens": sum(r["content_tokens"] for r in rows),
                            "target_tokens": sum(r["target_tokens"] for r in rows),
                            "per_document": rows}
        hashes = {CONFIG_PATH: CONFIG_SHA256, data["path"]: data["sha256"],
                  data["datacard_path"]: data["datacard_sha256"],
                  "tokenizer.json": tok_sha,
                  "model_config.json": sha256(model_file.read_bytes()).hexdigest()}
        manifest = {
            "chapter": 37, "format": "arabic_llm.ch37_data_manifest", "version": 1,
            "scope": "CH37 independent educational smoke; no historical model or test scoring",
            "hashes": hashes, "corpus_split_manifest": prepared.manifest,
            "split_document_ids": {s: [d.id for d in docs] for s, docs in splits.items()},
            "split_group_ids": {s: sorted({d.group_id for d in docs}) for s, docs in splits.items()},
            "normalized_duplicate_policy": "reject NFKC-casefold-whitespace exact matches; raw text unchanged; not semantic dedup",
            "normalized_duplicate_count": 0, "source": SOURCE, "license": LICENSE,
            "tokenizer": {"fit_split": "train", "fit_documents": len(training_texts),
                          "fit_document_ids": [d.id for d in splits["train"]],
                          "requested_vocab_size": data["vocab_target"],
                          "actual_vocab_size": tokenizer.vocab_size,
                          "minimum_frequency": data["min_frequency"],
                          "merges": len(tokenizer.merges)},
            "encoding_stats": stats,
            "reserved_test": {"document_count": len(splits["test"]), "encoded_documents": 0,
                              "encoded_tokens": 0, "scored": False,
                              "blind_benchmark": False},
            "parameter_budget": parameter_counts(profile),
        }
        manifest_file = temp / "data_manifest.json"
        manifest_file.write_bytes(_json_bytes(manifest))
        # publish only the new files (we do not replace an earlier release).
        for name in OUTPUT_FILES:
            with (output / name).open("xb") as stream:
                stream.write((temp / name).read_bytes())
        frozen_hashes = dict(hashes)
        frozen_hashes["data_manifest.json"] = sha256(manifest_file.read_bytes()).hexdigest()
    frozen = FrozenData(MappingProxyType(splits), tokenizer, MappingProxyType(frozen_hashes))
    return PreparedData(cfg, profile, frozen, output / "tokenizer.json", tokenizer,
                        output / "data_manifest.json", CONFIG_SHA256)
