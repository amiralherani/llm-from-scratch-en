"""CH33 — independent stdlib audit of provenance, raw rewards and speculative event ledger.

No PyTorch, no inference or training. Probabilities/uniforms are reported measurements:
we check their decision consistency, not their origin in logits or RNG streams.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import audit_ch30 as ch30
import audit_ch31 as ch31
import audit_ch32 as ch32
from audit_ch22 import ROOT, csv_rows, load, meta, require, sha, verify_meta
from audit_ch24 import read_jsonl
from audit_ch25 import eq

CONFIG = ROOT / "configs/inference/ch33.json"
CONFIG_SHA = "2a9c262feb68cc1c997e82d7c337a535193fb2f0c12d360c8a2e0468eb9cb590"
WORK = (
    "target_forward_calls", "target_forward_token_positions",
    "draft_forward_calls", "draft_forward_token_positions",
    "rounds", "proposed_tokens", "accepted_tokens", "discarded_tokens", "rejections",
    "correction_tokens", "bonus_tokens", "target_rollback_positions", "draft_rollback_positions",
    "peak_target_cache_bytes", "peak_draft_cache_bytes", "peak_combined_cache_bytes",
)
BASELINE = (
    "historical_target_calls", "historical_target_positions",
    "sequential_same_length_calls", "sequential_same_length_positions",
    "same_generated_ids", "same_stop_reason", "same_reward",
)
ROW33 = ch30.ROW30 | set(WORK) | set(BASELINE) | {"gamma", "events"}
EVENT = {"prefix_length", "candidates", "accepted_count", "correction_token", "bonus_token",
         "target_input_positions", "draft_input_positions", "target_rollback_positions",
         "draft_rollback_positions", "acceptance_probabilities", "acceptance_uniforms"}
DRAFT = {"variant": "int4", "bits": 4, "group_size": 32,
         "model_sha256": "3d4408e7a443e63278811102f6af20322083b99f3c1753b3969e87f4735743d7",
         "selection_rule": "Predeclared CH32 INT4 reconstruction for pedagogical demonstration, not chosen by evaluation."}
KEY = lambda r: (r["mode"], r["id"], r["sample_index"])


def path(cfg, key):
    return ROOT / cfg["references"][key]["path"]


def check_protocol(cfg):
    eq(sha(CONFIG.read_bytes()), CONFIG_SHA, "CH33 immutable config")
    eq(cfg, load(CONFIG), "CH33 supplied config")
    eq([cfg[k] for k in ("chapter", "version", "format", "gamma")],
       [33, 1, "arabic_llm.speculative_decoding_experiment", 4], "CH33 protocol")
    eq(cfg["budget"], dict(rollouts=168, greedy_exact_required=8, sampled_rollouts=160,
                          model_updates=0, test_model_evaluations=0), "fixed experiment budget")
    eq(cfg["draft"], DRAFT, "fixed draft")
    ch30.refs_checked(cfg["references"])
    prior, qcfg = load(path(cfg, "ch31_config")), load(path(cfg, "ch32_config"))
    eq(sha(path(cfg, "ch31_config").read_bytes()), ch31.CONFIG_SHA, "CH31 config hash")
    eq(sha(path(cfg, "ch32_config").read_bytes()), ch32.CONFIG_SHA, "CH32 config hash")
    for k in ("device", "dtype", "threads", "split", "prompt_count", "max_new_tokens",
              "seed", "model", "model_sha256", "modes", "handoff"):
        eq(cfg[k], prior[k], f"inherited {k}")
        eq(cfg[k], qcfg[k], f"CH32 inherited {k}")

    # CH32 audit reconstructs packed bytes and scalar FP32 weights; it calls the
    # independent CH31/30 raw checkpoint and validation-tokenization audits.
    # It does NOT re-encode test data or run a model.
    historical_audit = ch32.audit(ROOT / "artifacts")
    eq(historical_audit, load(path(cfg, "ch32_audit")), "CH32 independent raw audit")
    qtruth = historical_audit["variants"]["int4"]
    qreport = load(path(cfg, "ch32_report"))
    old = load(path(cfg, "ch31_report"))
    eq(qreport["config"], qcfg, "CH32 report config")
    eq(old["config"], prior, "CH31 report config")
    eq(qtruth["checkpoint"], meta(path(cfg, "draft_checkpoint")), "exact draft container")
    eq(qtruth["metadata"]["reconstructed_model_sha256"], DRAFT["model_sha256"], "draft scalar digest")
    eq(qtruth["metadata"]["source_model_sha256"], cfg["model_sha256"], "draft source digest")
    eq(qtruth["metadata"]["source_checkpoint_sha256"], meta(path(cfg, "grpo_checkpoint"))["sha256"],
       "draft source checkpoint")
    return old, qtruth


def reconstruct_rounds(row, cfg):
    """Rebuild all emitted IDs and work counters solely from each round's ledger."""
    emitted = []
    p = len(row["prompt_ids"])
    geometry = cfg["model"]
    limit = min(geometry["context_length"], p + cfg["max_new_tokens"])
    eos = 258
    b = 2 * geometry["n_layers"] * geometry["n_kv_heads"] * geometry["head_dim"] * geometry["dtype_bytes"]
    eq(row["gamma"], cfg["gamma"], "fixed gamma")
    require(0 < p <= limit, "prompt extent")
    require(type(row["events"]) is list, "round list")
    counters = dict.fromkeys(WORK, 0)
    peak = 0

    def legal(t):
        return type(t) is int and 0 <= t < geometry["vocab_size"] and t not in (256, 257)

    for event in row["events"]:
        eq(set(event), EVENT, "round schema")
        prefix = p + len(emitted)
        require(prefix < limit and (not emitted or emitted[-1] != eos),
                "extra round after terminal completion")
        eq(event["prefix_length"], prefix, "round prefix length")
        suffix = p if not emitted else 1
        kmax = min(cfg["gamma"], limit - prefix)
        candidates = event["candidates"]
        require(type(candidates) is list and 1 <= len(candidates) <= kmax and all(map(legal, candidates)),
                "legal bounded candidate block")
        k = len(candidates)
        require(eos not in candidates[:-1] and (k == kmax or candidates[-1] == eos),
                "proposal block ends only at EOS or proposal budget")
        accepted = event["accepted_count"]
        require(type(accepted) is int and 0 <= accepted <= k, "accepted prefix length")
        corr, bonus = event["correction_token"], event["bonus_token"]
        rejected = accepted < k
        alphas, uniforms = event["acceptance_probabilities"], event["acceptance_uniforms"]
        require(type(alphas) is list and type(uniforms) is list, "acceptance ledger lists")
        if row["method"] == "greedy":
            eq(alphas, [], "no stochastic probabilities in greedy")
            eq(uniforms, [], "no stochastic uniforms in greedy")
        else:
            eq(len(alphas), accepted + int(rejected), "tested acceptance probabilities")
            eq(len(uniforms), len(alphas), "tested acceptance uniforms")
            for i, (a, u) in enumerate(zip(alphas, uniforms)):
                require(type(a) in (int, float) and math.isfinite(a) and 0 <= a <= 1,
                        "finite acceptance probability")
                require(type(u) in (int, float) and math.isfinite(u) and 0 <= u < 1,
                        "finite uniform in [0,1)")
                eq(u < a, i < accepted, "strict acceptance decision")
        emitted.extend(candidates[:accepted])
        if rejected:
            require(legal(corr) and corr != candidates[accepted] and bonus is None,
                    "one correction outside rejected proposal's residual support")
            require(eos not in emitted, "no correction after accepted EOS")
            emitted.append(corr)
        else:
            eq(corr, None, "no correction without rejection")
            needs_bonus = emitted[-1] != eos and p + len(emitted) < limit
            if needs_bonus:
                require(legal(bonus), "required bonus token")
                emitted.append(bonus)
            else:
                eq(bonus, None, "no bonus after EOS or exhausted budget")
        discard = k - accepted
        eq(event["target_rollback_positions"], discard, "target rollback positions")
        eq(event["draft_rollback_positions"], discard, "draft rollback positions")
        eq(event["target_input_positions"], suffix + k, "target verification input positions")
        eq(event["draft_input_positions"], suffix + k, "draft proposal input positions")
        require(p + len(emitted) <= limit and eos not in emitted[:-1], "emitted sequence termination")
        counters["rounds"] += 1
        counters["target_forward_calls"] += 1
        counters["draft_forward_calls"] += 1 + k
        counters["target_forward_token_positions"] += suffix + k
        counters["draft_forward_token_positions"] += suffix + k
        counters["proposed_tokens"] += k
        counters["accepted_tokens"] += accepted
        counters["discarded_tokens"] += discard
        counters["rejections"] += int(rejected)
        counters["correction_tokens"] += int(rejected)
        counters["bonus_tokens"] += int(bonus is not None)
        counters["target_rollback_positions"] += discard
        counters["draft_rollback_positions"] += discard
        peak = max(peak, prefix + k)  # both caches hold the verified candidate block

    require(p + len(emitted) == limit or (emitted and emitted[-1] == eos),
            "premature end of rounds")
    eq(emitted, row["generated_ids"], "round ledger reconstructed completion")
    counters["peak_target_cache_bytes"] = counters["peak_draft_cache_bytes"] = b * peak
    counters["peak_combined_cache_bytes"] = 2 * b * peak
    eq(counters, {k: row[k] for k in WORK}, "reconstructed round accounting")
    eq(row["forward_calls"], counters["target_forward_calls"] + counters["draft_forward_calls"],
       "total actual calls")
    eq(row["forward_token_positions"],
       counters["target_forward_token_positions"] + counters["draft_forward_token_positions"],
       "total actual input positions")
    return counters


def validate_rows(rows, old, cfg):
    eq(len(rows), 168, "total rows")
    eq(len(old), 168, "historical rows")
    eq(list(map(KEY, rows)), list(map(KEY, old)), "ordered pairing")
    eq(len(set(map(KEY, rows))), 168, "unique pairs")
    records = {r["id"]: r for r in read_jsonl(ROOT / "data/ch27/val.jsonl")}
    table = ch30.vocab_bytes()
    paired_fields = ch30.ROW30 - {"generated_ids", "text", "utf8_valid", "stop_reason",
                                    "reward", "reason", "parsed", "forward_calls", "forward_token_positions"}
    for row, pre in zip(rows, old):
        eq(set(row), ROW33, "row schema")
        eq(set(pre), ch31.ROW31, "historical row schema")
        eq({k: row[k] for k in paired_fields}, {k: pre[k] for k in paired_fields},
           "paired prompt, mode and seed")
        n = ch30.raw_reward(row, records[row["id"]], pre["prompt_ids"], table, cfg["max_new_tokens"],
                            cfg["model"]["context_length"], display=True)
        p = len(row["prompt_ids"])
        eq(row["historical_target_calls"], pre["forward_calls"], "historic target calls")
        eq(row["historical_target_positions"], pre["forward_token_positions"], "historic target positions")
        eq(row["sequential_same_length_calls"], n, "arithmetic sequential calls at actual length")
        eq(row["sequential_same_length_positions"], p + n - 1 if n else 0,
           "arithmetic sequential positions at actual length")
        for key, field in (("same_generated_ids", "generated_ids"), ("same_stop_reason", "stop_reason"),
                           ("same_reward", "reward")):
            eq(row[key], row[field] == pre[field], "paired " + field)
            if row["mode"] == "greedy":
                eq(row[key], True, "greedy exact parity")
        reconstruct_rounds(row, cfg)
    greedy = [r for r in rows if r["mode"] == "greedy"]
    sampled = [r for r in rows if r["mode"] != "greedy"]
    eq([len(greedy), len(sampled)], [8, 160], "greedy/sampled coverage")
    return {"greedy_checked": len(greedy), "greedy_exact": sum(r["same_generated_ids"] for r in greedy),
            "sampled_checked": len(sampled), "sampled_same_ids": sum(r["same_generated_ids"] for r in sampled),
            "same_reward": sum(r["same_reward"] for r in rows), "same_stop_reason": sum(r["same_stop_reason"] for r in rows),
            "correct": sum(r["reward"] for r in rows), "baseline_correct": sum(r["reward"] for r in old)}


def aggregate(rows):
    sums = [k for k in WORK if not k.startswith("peak_")] + list(BASELINE)
    sums += ["forward_calls", "forward_token_positions"]
    out = {k: sum(r[k] for r in rows) for k in sums}
    for k in ("peak_target_cache_bytes", "peak_draft_cache_bytes", "peak_combined_cache_bytes"):
        out[k] = max(r[k] for r in rows)
    out["acceptance_rate"] = out["accepted_tokens"] / max(1, out["proposed_tokens"])
    out["target_calls_saved_vs_same_length"] = out["sequential_same_length_calls"] - out["target_forward_calls"]
    out["target_positions_delta_vs_same_length"] = out["target_forward_token_positions"] - out["sequential_same_length_positions"]
    out["total_positions_delta_vs_same_length"] = out["forward_token_positions"] - out["sequential_same_length_positions"]
    return out


def audit(artifacts):
    cfg = load(CONFIG)
    old_report, qtruth = check_protocol(cfg)
    report = load(artifacts / "ch33_report.json")
    eq([report[k] for k in ("chapter", "status", "config", "config_sha256")],
       [33, "PASS", cfg, CONFIG_SHA], "report protocol")
    for k in ("data", "environment", "handoff"):
        eq(report[k], old_report[k], "inherited " + k)
    eq(report["source_model"], old_report["model"], "inherited target model provenance")
    fp32_bytes = cfg["model"]["parameters"] * cfg["model"]["dtype_bytes"]
    eq(report["target"], {"checkpoint": meta(path(cfg, "grpo_checkpoint")),
                           "model_sha256_after": cfg["model_sha256"], "runtime_fp32_parameter_bytes": fp32_bytes},
       "target binding")
    eq(report["draft"], {"checkpoint": qtruth["checkpoint"], "metadata": qtruth["metadata"],
                          "model_sha256_after": DRAFT["model_sha256"], "runtime_fp32_parameter_bytes": fp32_bytes},
       "draft binding")
    eq(report["guards"], dict(target_checkpoint_unchanged=True, draft_checkpoint_unchanged=True,
                              torch_rng_unchanged=True, python_rng_unchanged=True,
                              target_and_draft_frozen_eval_gradients_absent=True), "recorded read-only guards")
    eq(set(report["artifacts"]), {"ch33_rollouts.jsonl", "ch33_summary.csv"}, "artifact inventory")
    for k, v in report["artifacts"].items():
        verify_meta(artifacts / k, v)
    rows = read_jsonl(artifacts / "ch33_rollouts.jsonl")
    old = read_jsonl(path(cfg, "ch31_rollouts"))
    comparison = validate_rows(rows, old, cfg)
    eq(report["historical_comparison"], comparison, "reported historical comparison")
    budget = {"rollouts": len(rows), "model_updates": 0, "test_model_evaluations": 0, **aggregate(rows)}
    eq(report["budget"], budget, "reported budget")
    summaries = []
    for base in ch30.summaries(rows, cfg):
        sub = [r for r in rows if r["mode"] == base["mode"]]
        stats = aggregate(sub)
        base["forward_token_positions_per_completion"] = stats["forward_token_positions"] / len(sub)
        summaries.append({**base, **stats})
    eq(report["summaries"], summaries, "independent mode summaries")
    eq(csv_rows(artifacts / "ch33_summary.csv"), summaries, "CSV mode summaries")
    return {"chapter": 33, "status": "PASS", "config_sha256": CONFIG_SHA,
            "report": meta(artifacts / "ch33_report.json"), "audited_artifacts": report["artifacts"],
            "source_reference_count": len(cfg["references"]),
            "target": report["target"], "draft": report["draft"],
            "validation_prompts_rebuilt": 8, "test_tokenizations_by_audit": 0, "model_forwards_by_audit": 0,
            "historical_comparison": comparison, "budget": budget, "summaries": summaries,
            "scope_limitations": [
                "Independent standard-library audit verifies original and reconstructed packed weights via CH32, val prompt/seed identity and raw rewards via CH30/31, and rebuilds every completion and work/cache counter from its event ledger.",
                "Logged acceptance probabilities, uniforms and IDs are checked for legal decision structure; no numerical logit, RNG stream, sampling distribution, speed, allocator-memory or generalization claim is independently reexecuted by this audit.",
                "Read-only flags are recorded claims; refer to the executable runner and separate algorithmic tests."]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = audit(args.artifacts)
    out = args.output or args.artifacts / "ch33_independent_audit.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    print("PASS CH33 independent event/lineage audit", result["budget"]["rollouts"],
          "rows;", result["budget"]["rounds"], "rounds; greedy exact",
          result["historical_comparison"]["greedy_exact"])
    print("SHA-256", sha(out.read_bytes()))


if __name__ == "__main__":
    main()
