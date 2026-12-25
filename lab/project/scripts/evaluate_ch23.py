"""Evaluate the held-out test after the validation choice is fixed; it does not retrain."""
from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import argparse
import json
import os

from run_ch23 import (
    ROOT, REPORT, CHECKPOINT, open_selected_checkpoint, make_loader, model_sha,
    file_meta, require, digest,
)
from arabic_llm.packed_data import build_packed_dataset
from arabic_llm.heldout_evaluation import evaluate_heldout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-report", type=Path, default=ROOT/"artifacts"/REPORT)
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"artifacts"/CHECKPOINT)
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts/ch23_heldout_report.json")
    args = parser.parse_args()
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    # we do not overwrite the evaluation log or allow two simultaneous evaluations on the same path.
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"held-out result exists: {out}; choose a fresh output for independent reproduction")
    lock = out.with_name(out.name+".in_progress")
    claim = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(claim)
    try:
        training_meta = file_meta(args.training_report)
        # we check the selection, the link, the fingerprint and the pointer before tokenizing test.
        restored, report, prepared = open_selected_checkpoint(args.checkpoint, args.training_report)
        require(training_meta == file_meta(args.training_report),"training report changed during selection")
        cfg, _, data, _, _, _, _, _, frozen = prepared
        policy = report["checkpoint"]
        model = restored.engine.model
        before = model_sha(model)
        require(before == policy["model_sha256"],"selected model digest changed")
        require(not out.exists(),"held-out output created concurrently")
        b = cfg["batching"]
        dataset = build_packed_dataset(data, "test", context_length=b["context_length"],
                                       chunk_length=b["chunk_length"],pack=b["pack"])
        docs = data.splits["test"]
        # no forward before a full check of the texts and positions in evaluate_heldout.
        metrics = evaluate_heldout(model,make_loader(dataset,cfg),
            doc_languages={d.id:d.language for d in docs},
            doc_texts={d.id:d.text for d in docs},tokenizer=data.tokenizer)
        after = model_sha(model)
        require(before == after, "held-out evaluation mutated model")
        require(file_meta(args.checkpoint)["sha256"] == policy["sha256"],"checkpoint changed")
        require(file_meta(args.training_report)==training_meta,"training report changed during evaluation")
        require(metrics.target_count == dataset.target_count, "held-out target count mismatch")
        result = {
            "chapter":23, "status":"PASS", "split":"test",
            "evaluation_passes":1,
            "training_report":training_meta,
            "selected_checkpoint":file_meta(args.checkpoint),
            "selected_epoch":policy["selected_epoch"],
            "selected_val_nll":policy["val_nll"],
            "selection_rule":"minimum validation NLL over epochs 1..12, earliest tie; no test metric used",
            "model_sha256_before":before, "model_sha256_after":after,
            "weights_unchanged":True,
            "frozen_data_contract_sha256":frozen["contract_sha256"],
            "test_document_count":len(docs),
            "test_group_count":len({d.group_id for d in docs}),
            "test_document_ids_sha256":digest(sorted(d.id for d in docs)),
            "packed_rows":len(dataset),
            "metrics":asdict(metrics),
            "scope":"One fixed-weight complete held-out pass of the previously selected checkpoint. Test does not participate in tuning, updates, selection or generation probes.",
        }
        raw = (json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        # a new file only; an atomic link prevents a silent replacement.
        with NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
            path = Path(tmp.name)
        try:
            os.link(path,out)
        finally:
            path.unlink()
        print(f"PASS held-out once: selected epoch={policy['selected_epoch']} "
              f"targets={metrics.target_count} NLL={metrics.mean_nll:.6f} PPL={metrics.perplexity:.6f} "
              f"BPB={metrics.content_bpb.bits_per_byte:.6f}")
        print("SHA-256",sha256(raw).hexdigest())
    finally:
        lock.unlink(missing_ok=True)

if __name__ == "__main__":
    main()
