"""Chapter 2's experiment: learning on train, selection on val, and a final, limited measurement on test."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

# run directly from the repository or from the unpacked package, without installing the module.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arabic_llm.corpus import prepare_corpus, read_corpus, validate_splits, write_prepared
from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.tokenizer_eval import (
    Evaluation, ValidationCandidate, choose_validation_candidate, evaluate_languages,
    fraction_record, macro_tokens_per_byte,
)

CAPS = (259, 320, 512, 768)
MIN_FREQUENCY = 2
SEED = 2026
RATIOS = (80, 10, 10)
LANGUAGES = ("ar", "en")
SPLIT_POLICY = "group_stratified_hash_rank"
MIN_HELDOUT_DOCS_PER_LANGUAGE = 5
PROTOCOL = {
    "chapter": "CH02",
    "purpose": "educational_fragmentation_experiment",
    "seed": SEED,
    "split_ratios": list(RATIOS),
    "split_policy": SPLIT_POLICY,
    "min_heldout_docs_per_language": MIN_HELDOUT_DOCS_PER_LANGUAGE,
    "vocab_caps": list(CAPS),
    "min_frequency": MIN_FREQUENCY,
    "languages": list(LANGUAGES),
    "fit_split": "train",
    "selection_split": "val",
    "objective": "minimize unweighted mean of per-language content_tokens/utf8_bytes on val",
    "tie_break": ["smaller actual_vocab_size", "smaller vocab_cap"],
    "test_use": "baseline and frozen selected only; no test-based selection",
}
PROTOCOL_PATH = ROOT / "configs/tokenizer/ch02.json"
METRIC_FIELDS = (
    "documents", "utf8_bytes", "codepoints", "content_tokens", "exact_roundtrips",
    "all_roundtrips_exact", "bytes_per_token", "tokens_per_codepoint", "tokens_per_byte",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_bilingual(evaluation: Evaluation, split: str) -> None:
    """Stop the experiment if one of the two measurement sets is missing or the round trip fails."""
    totals = evaluation["overall"]
    if totals["all_roundtrips_exact"] is not True:
        raise ValueError(f"round-trip failed in {split}")
    for lang in LANGUAGES:
        row = evaluation["by_language"].get(lang)
        if row is None or row["documents"] == 0 or row["utf8_bytes"] == 0:
            raise ValueError(f"missing nonempty {lang} documents in {split}")


def _validate_byte_baseline(evaluation: Evaluation) -> None:
    for row in (evaluation["overall"], *evaluation["by_language"].values()):
        if row["content_tokens"] != row["utf8_bytes"]:
            raise AssertionError("byte baseline must produce exactly one token per byte")


def _metrics_rows(split: str, cap: int, actual: int, evaluation: Evaluation):
    for scope, label, metrics in (
        ("overall", "", evaluation["overall"]),
        *(("language", name, row) for name, row in evaluation["by_language"].items()),
    ):
        yield {
            "split": split, "vocab_cap": cap, "actual_vocab_size": actual,
            "scope": scope, "language": label, **metrics,
        }


def _write_metrics_csv(path: Path, rows: list[dict]) -> None:
    fields = ("split", "vocab_cap", "actual_vocab_size", "scope", "language", *METRIC_FIELDS)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(corpus_path: Path, output_dir: Path, prepared_dir: Path | None = None) -> dict:
    # the protocol is fixed for this release; we allow no undocumented sub-change before measuring.
    loaded_protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if json.dumps(loaded_protocol, sort_keys=True) != json.dumps(PROTOCOL, sort_keys=True):
        raise ValueError("CH02 fixed protocol config does not match implementation")
    # 1. split at the document/group level before learning any BPE rule.
    source_sha256 = sha256_file(corpus_path)
    records = read_corpus(corpus_path)
    if sha256_file(corpus_path) != source_sha256:
        raise ValueError("corpus changed during read")
    prepared = prepare_corpus(records, seed=SEED, ratios=RATIOS, split_policy=SPLIT_POLICY)
    validate_splits(prepared.splits)
    # a coverage check with descriptive data only, before training the tokenizer or measuring the tokenization.
    for name, docs in prepared.splits.items():
        minimum = 1 if name == "train" else MIN_HELDOUT_DOCS_PER_LANGUAGE
        for lang in LANGUAGES:
            count = sum(doc.language == lang for doc in docs)
            if count < minimum:
                raise ValueError(
                    f"bilingual coverage preflight: need >= {minimum} {lang} in {name}; got {count}"
                )
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir = prepared_dir if prepared_dir is not None else corpus_path.parent / "prepared"
    write_prepared(prepared, prepared_dir)

    train_docs = prepared.splits["train"]
    val_docs = prepared.splits["val"]
    train_texts = [doc.text for doc in train_docs]

    # 2. pure bytes, then three BPE experiments on training alone.
    tokenizers = {}
    validation_candidates = []
    val_rows = []
    for cap in CAPS:
        tokenizer = ByteBPETokenizer()
        if cap != ByteBPETokenizer.BASE_VOCAB_SIZE:
            tokenizer.fit(train_texts, vocab_size=cap, min_frequency=MIN_FREQUENCY)
        tokenizers[cap] = tokenizer
        val_metrics = evaluate_languages(tokenizer, val_docs)
        _validate_bilingual(val_metrics, "val")
        if cap == CAPS[0]:
            _validate_byte_baseline(val_metrics)
        validation_candidates.append(ValidationCandidate(cap, tokenizer.vocab_size, val_metrics))
        val_rows.append({
            "vocab_cap": cap, "actual_vocab_size": tokenizer.vocab_size,
            "learned_merges": len(tokenizer.merges),
            "macro_tokens_per_byte": fraction_record(macro_tokens_per_byte(val_metrics, LANGUAGES)),
            "metrics": val_metrics,
        })

    # 3. selection using validation only, then save the tokenizer and fix its fingerprint.
    winner = choose_validation_candidate(validation_candidates, LANGUAGES)
    selected_path = output_dir / "tokenizer_ch02.json"
    tokenizers[winner.cap].save(selected_path)
    selected_sha256 = sha256_file(selected_path)
    selected = ByteBPETokenizer.load(selected_path)
    if selected.merges != tokenizers[winner.cap].merges:
        raise AssertionError("selected tokenizer changed after reloading")

    train_metrics = evaluate_languages(selected, train_docs)
    _validate_bilingual(train_metrics, "train")
    train_row = {
        "vocab_cap": winner.cap, "actual_vocab_size": selected.vocab_size,
        "metrics": train_metrics,
    }

    # 4. measure the test set after the selection is fixed, for the baseline and the winner only.
    # if the winner is the byte baseline, we do not count the row twice.
    test_docs = prepared.splits["test"]
    test_rows = []
    test_tokenizers = [(CAPS[0], selected if winner.cap == CAPS[0] else tokenizers[CAPS[0]])]
    if winner.cap != CAPS[0]:
        test_tokenizers.append((winner.cap, selected))
    for cap, tokenizer in test_tokenizers:
        test_metrics = evaluate_languages(tokenizer, test_docs)
        _validate_bilingual(test_metrics, "test")
        if cap == CAPS[0]:
            _validate_byte_baseline(test_metrics)
        test_rows.append({
            "vocab_cap": cap, "actual_vocab_size": tokenizer.vocab_size,
            "metrics": test_metrics,
        })

    if sha256_file(selected_path) != selected_sha256:
        raise AssertionError("selected tokenizer changed after test evaluation")

    if sha256_file(corpus_path) != source_sha256:
        raise ValueError("corpus changed during experiment")
    manuscript_report = {
        "schema_version": 1,
        "chapter": "CH02",
        "protocol_config_sha256": sha256_file(PROTOCOL_PATH),
        "corpus": {
            "source_file_name": corpus_path.name,
            "source_sha256": source_sha256,
            "manifest_file_sha256": sha256_file(prepared_dir / "manifest.json"),
            "split_file_sha256": {
                name: sha256_file(prepared_dir / f"{name}.jsonl")
                for name in ("train", "val", "test")
            },
            "documents_by_split": {name: len(docs) for name, docs in prepared.splits.items()},
            "seed": SEED, "ratios": list(RATIOS), "split_policy": SPLIT_POLICY,
        },
        "protocol": {
            **PROTOCOL,
            "token_counting": "content token IDs only; no BOS/EOS/PAD",
            "ratio_undefined": "null (CSV empty)",
        },
        "validation_candidates": val_rows,
        "selected": {
            "vocab_cap": winner.cap, "actual_vocab_size": selected.vocab_size,
            "learned_merges": len(selected.merges),
            "macro_tokens_per_byte": fraction_record(macro_tokens_per_byte(winner.metrics, LANGUAGES)),
            "file_name": selected_path.name, "sha256": selected_sha256,
        },
        "train_selected": train_row,
        "test_final": test_rows,
        "implementation_sha256": {
            "tokenizer.py": sha256_file(ROOT / "src/arabic_llm/tokenizer.py"),
            "corpus.py": sha256_file(ROOT / "src/arabic_llm/corpus.py"),
            "tokenizer_eval.py": sha256_file(ROOT / "src/arabic_llm/tokenizer_eval.py"),
            "run_ch02.py": sha256_file(ROOT / "scripts/run_ch02.py"),
        },
        "limitations": [
            "The small authored sample is not representative of Arabic or English.",
            "Metrics measure token fragmentation, not understanding, model quality or real workload cost.",
            "Compression-only selection with ranked BPE tends to favor the largest effective cap; it does not establish an optimal model vocabulary.",
            "Corpus split/group and exact-duplicate checks do not establish semantic non-contamination.",
            "The frozen tokenizer is a teaching artifact, not an optimized production tokenizer.",
        ],
    }

    rows = []
    rows.extend(_metrics_rows("train_selected", winner.cap, selected.vocab_size, train_metrics))
    for row in val_rows:
        rows.extend(_metrics_rows("val", row["vocab_cap"], row["actual_vocab_size"], row["metrics"]))
    for row in test_rows:
        rows.extend(_metrics_rows("test", row["vocab_cap"], row["actual_vocab_size"], row["metrics"]))
    _write_metrics_csv(output_dir / "ch02_metrics.csv", rows)
    manuscript_report["metrics_csv_sha256"] = sha256_file(output_dir / "ch02_metrics.csv")
    report_path = output_dir / "ch02_report.json"
    report_path.write_text(json.dumps(manuscript_report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
    return manuscript_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/ch02/corpus.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--prepared-dir", type=Path, default=None)
    args = parser.parse_args()
    report = run(args.corpus, args.output_dir, args.prepared_dir)
    print("Split document counts:", report["corpus"]["documents_by_split"])
    print("Validation objective: macro mean content tokens per UTF-8 byte")
    for row in report["validation_candidates"]:
        print(f"  cap={row['vocab_cap']} actual={row['actual_vocab_size']} "
              f"val_objective={row['macro_tokens_per_byte']['decimal']:.6f}")
    winner = report["selected"]
    print(f"Frozen selection: cap={winner['vocab_cap']} actual={winner['actual_vocab_size']}")
    print(f"Selected tokenizer SHA-256: {winner['sha256']}")
    for row in report["test_final"]:
        totals = row["metrics"]["overall"]
        print(f"Test cap={row['vocab_cap']}: tokens={totals['content_tokens']} "
              f"bytes={totals['utf8_bytes']} exact={totals['exact_roundtrips']}/{totals['documents']}")
    print("PASS — validation selection and final baseline/selected comparison.")


if __name__ == "__main__":
    main()
