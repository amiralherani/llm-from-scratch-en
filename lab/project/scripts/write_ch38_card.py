"""Create the Arabic CH38 model card from audited measurements."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def write_card(bundle, audit_path, oracle_path, output):
    tr = read(bundle/"training_report.json")
    au = read(audit_path)
    ve = read(oracle_path)
    if not all(r["status"] == "PASS" for r in (tr, au, ve)):
        raise ValueError("verified reports required")
    if not (tr["final_model_sha256"] == au["model_sha256"] == ve["model_sha256"] and
            tr["checkpoint_sha256"] == au["checkpoint_sha256"] == ve["checkpoint_sha256"]):
        raise ValueError("inconsistent release identities")
    c = tr["model"]
    first, last = tr["observations"][0], tr["observations"][-1]
    best = min(tr["observations"], key=lambda row:row["val"]["mean_nll"])
    lines = [
        "# CH38 teaching model card: Arabic and English", "",
        "**Release scope:** practical pretraining from scratch, CPU/FP32; not a chat assistant and not a production model. "
        "The book's reference architecture of 15,735,168 parameters and a 1024 window remains a design goal that was not trained here.", "",
        "## The actual architecture and identity", "",
        f"- Parameters: {tr['parameters']:,}; vocabulary {c['vocab_size']:,}; architectural context {c['context_length']}.",
        f"- Layers {c['n_layers']}; width {c['d_model']}; Q/KV heads: {c['n_q_heads']}/{c['n_kv_heads']}; "
        f"head dimension {c['head_dim']}; FFN = {c['ffn_hidden_dim']}.",
        "- Decoder-only, RMSNorm, RoPE, GQA, SwiGLU, with the embedding and head weights tied. Random initialization; "
        "seed 3801, and its fingerprint was rebuilt from scratch in the auditor; no outside or historical weight.",
        f"- The CH21 checkpoint: {tr['checkpoint_bytes']:,} bytes, including the weights, the moments, the counters, the schedule and the RNG state.",
        f"- SHA-256 checkpoint: `{tr['checkpoint_sha256']}`.",
        f"- SHA-256 tensors: `{tr['final_model_sha256']}`.", "",
        "## The data and the training budget", "",
        f"- {au['documents']} original teaching texts spread over {au['groups']} bilingual groups: "
        + " / ".join(f"{s}: {n}" for s,n in au["split_documents"].items()) + ".",
        "- BPE learned from train only; no outside sources or weights. The families were separated before fit. "
        "The raw test split is visible in the data; it was not tokenized and no evaluation was recorded on it, and it is not a blind test.",
        f"- train target positions per epoch: {tr['train_targets_per_epoch']:,}; targets seen with repetition: "
        f"{tr['trained_targets']:,} in {len(tr['windows_per_epoch'])} epochs and {tr['successful_updates']} updates.",
        f"- Full-pass targets on validation: {tr['val_targets_per_pass']:,}. "
        "The choice of the end point is fixed before training; no choice by validation.", "",
        "## The actual metrics", "",
        "| Metric | Before training | After training |", "|---|---:|---:|",
        f"| Train NLL | {first['train']['mean_nll']:.6f} | {last['train']['mean_nll']:.6f} |",
        f"| Validation NLL | {first['val']['mean_nll']:.6f} | {last['val']['mean_nll']:.6f} |",
        f"| Validation PPL | {first['val']['perplexity']:.6f} | {last['val']['perplexity']:.6f} |", "",
        f"- Best recorded validation NLL: {best['val']['mean_nll']:.6f} at epoch {best['epoch']}, "
        f"against {last['val']['mean_nll']:.6f} at the end. This is a description after the fact, not a choice of weights; "
        "the gap between the training and validation losses draws attention to the risk of overfitting the sample.",
        f"- An independent audit of {au['train_only_bpe_merges_verified']} merge rules and {au['tensor_members_verified']} tensor elements.",
        f"- {ve['greedy_decisions']} greedy decisions matching between full-prefix and KV; "
        f"{ve['full_prefix_positions']} against {ve['cached_positions']} positions fed to forward. "
        "These are input counters, not speed-up ratios or FLOPs.",
        f"- The largest KV size stored in the experiment: {ve['max_stored_kv_bytes']:,} bytes; it does not include the weights and the temporary memory.",
        f"- Valid UTF-8 in {ve['valid_utf8_cases']} / {ve['cached_matches_full_cases']} generation cases; "
        "we do not claim mastery of the language.", "", "## Generation examples (shown without correction)", "",
    ]
    for rec in ve["records"]:
        req = rec["request"]
        if req["request_id"] not in ("demo-ar", "demo-en", "demo-bilingual"):
            continue
        cache = rec["cached"]
        lines.extend((f"- **{req['request_id']}** — prompt: {json.dumps(req['prompt'],ensure_ascii=False)}",
                      f"  - literal completion: {json.dumps(cache['text'],ensure_ascii=False)}",
                      f"  - valid UTF-8: {cache['utf8_valid']}; stop reason: {cache['stop_reason']}."))
    lines.extend(("", "## Limits and use", "",
        "- A small, generated teaching sample, repeated across epochs; a lower loss does not prove the quality of meaning, generalization or factual soundness.",
        "- A context of 256 is supported by the architecture and the inference limit was tested; no mastery of relations over the full context length or support for a 1024 context is claimed.",
        "- Tested on CPU/Linux only; no GPU/Windows certification, no production service measurement, no multiple users.",
        "- No SFT/DPO/RLVR for this weight yet, no use for sensitive decisions, and no guarantee that the answers are right or unbiased.",
        "- Its use: teaching and understanding the LLM life cycle, trying completion, reading checkpoints and reviewing metrics. "
        "Alignment and independent evaluation are the CH39 stage.", ""))
    with output.open("x", encoding="utf8") as f:
        f.write("\n".join(lines))
    print("CH38 model card written")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=ROOT/"artifacts/ch38")
    p.add_argument("--audit", type=Path, default=ROOT/"artifacts/ch38_audit.json")
    p.add_argument("--oracle", type=Path, default=ROOT/"artifacts/ch38_full_prefix_oracle.json")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    write_card(a.bundle, a.audit, a.oracle, a.output)
