"""CH23: an arithmetic audit of the measurement outputs without re-timing PyTorch."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return type(a) in (int, float) and math.isfinite(a) and math.isclose(a, b, rel_tol=1e-12)


def audit(path):
    """An independent recomputation from JSON and the stored window plan, without PyTorch."""
    raw = path.read_bytes()
    report = json.loads(raw)
    runs = report["repeat_runs"]
    require(report["chapter"] == 23 and len(runs) == report["sequential_fresh_process_repeats"] == 3,
            "profile identity or repetition count mismatch")
    require(report["deterministic_timing"] is False and
            report["separate_from_training_artifacts"] is True, "timing scope mismatch")
    require(report["identical_window_trace_and_end_model_across_repeats"] is True,
            "trace policy missing")
    config_sha = hashlib.sha256((ROOT / "configs/tensor/ch23.json").read_bytes()).hexdigest()
    summary = {}
    keys = ("successful_updates", "micro_batches", "target_tokens", "padded_slots", "padding_slots")
    for run in runs:
        r, policy = run["rates"], run["policy"]
        require(run["config_sha256"] == config_sha, "configuration fingerprint mismatch")
        require(policy["warmup_epoch"] == 1 and policy["measured_epoch"] == 2 and
                policy["warmup_windows"] == policy["timed_windows"] == 8 and
                policy["test_model_evaluations"] == policy["test_tokens_encoded"] == 0,
                "scope/window/heldout mismatch")
        costs = run["window_costs"]
        require(len(costs) == 8 and all(0 < c["micro_batches"] <= c["target_tokens"] <= c["padded_slots"]
                                        for c in costs), "invalid cost records")
        target = sum(c["target_tokens"] for c in costs)
        slots = sum(c["padded_slots"] for c in costs)
        batches = sum(c["micro_batches"] for c in costs)
        require(target == 11522 and tuple(r[x] for x in keys) ==
                (8, batches, target, slots, slots - target), "profile window arithmetic mismatch")
        wall, cpu = run["wall_time_seconds"], run["process_cpu_time_seconds"]
        require(wall > 0 and cpu > 0, "invalid timer")
        for key, expected in {
            "target_tokens_per_second": target / wall,
            "padded_slots_per_second": slots / wall,
            "updates_per_second": 8 / wall,
            "target_fraction_of_slots": target / slots,
        }.items():
            require(close(r[key], expected), f"invalid rate: {key}")
        ratio = cpu / wall
        require(close(run["process_cpu_to_wall_ratio"], ratio), "CPU/wall mismatch")
        inv = run["logical_tensor_payload"]
        pbytes = 147776 * 4
        require(inv["parameter_elements"] == 147776 and
                inv["parameter_tensors"] == inv["adam_state_parameter_count"], "state inventory mismatch")
        require(all(inv[name] == pbytes for name in
                    ("weights_bytes", "gradients_bytes", "adam_first_moment_bytes",
                     "adam_second_moment_bytes")), "logical FP32 payload mismatch")
        require(inv["all_counted_tensor_bytes"] == 4*pbytes + inv["model_buffer_logical_bytes"] and
                inv["weight_gradient_adam_total_bytes"] == 4*pbytes, "memory total mismatch")
        ref = run["reference_fp32_analytic_not_executed"]
        require(ref["parameter_elements"] == 12884352 and
                ref["weights_gradients_moments"] == 12884352*16, "analytical budget mismatch")
        snapshots = run["memory_rss"]
        names = ("before_torch_import", "after_torch_and_runner_import",
                 "after_setup_including_materialized_plan_and_model", "after_warmup",
                 "after_measurement_before_accounting")
        peaks = [snapshots[name]["peak_rss_kib"] for name in names]
        require(peaks == sorted(peaks) and all(x > 0 for x in peaks), "bad lifetime high-water values")
        after = snapshots[names[-1]]
        values = {"wall_time_seconds": wall, "process_cpu_time_seconds": cpu,
                  "process_cpu_to_wall_ratio": ratio,
                  "lifetime_peak_rss_kib_through_measurement": after["peak_rss_kib"],
                  "current_rss_kib_after_measurement": after["current_rss_kib"],
                  **{key: r[key] for key in ("target_tokens_per_second",
                                            "padded_slots_per_second", "updates_per_second")}}
        for key, value in values.items():
            summary.setdefault(key, []).append(value)
    for run in runs[1:]:
        for key in ("window_costs", "repeat_trace_sha256", "end_model_sha256",
                    "logical_tensor_payload", "order_sha256", "config_sha256"):
            require(run[key] == runs[0][key], f"repetition mismatch: {key}")
    # comparing the effect of the timed window with the same epoch in the final training.
    history = ROOT / "artifacts/ch23_history.csv"
    train = json.loads((ROOT / "artifacts/ch23_train_report.json").read_text(encoding="utf-8"))
    require(train["config_sha256"] == config_sha and
            train["data_plan"]["order_sha256"] == runs[0]["order_sha256"],
            "profile does not use closure training plan")
    rows = []
    with history.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["epoch"]) != 2:
                continue
            record = {
                k: int(row[k]) for k in
                ("attempt", "update", "micro_batches", "processed_micro_batches", "target_count")
            }
            record.update({k: float(row[k]) for k in
                           ("lr", "sum_nll", "mean_nll", "grad_norm", "clipped_grad_norm",
                            "scale_before", "scale_after")})
            record["skipped"] = row["skipped"] == "True"
            record["skip_reason"] = row["skip_reason"] or None
            rows.append(record)
    actual_trace = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"),
                                             allow_nan=False).encode()).hexdigest()
    require(len(rows) == 8 and actual_trace == runs[0]["repeat_trace_sha256"],
            "profile trace differs from closure training epoch 2")
    for key, values in summary.items():
        actual = report["summary_min_median_max"][key]
        for statistic, expected in (("min", min(values)), ("median", statistics.median(values)),
                                    ("max", max(values))):
            require(close(actual[statistic], expected), f"invalid summary: {key}/{statistic}")
    return {
        "status": "PASS", "reader": "Python standard library only",
        "profile_sha256": hashlib.sha256(raw).hexdigest(),
        "repeats": len(runs), "timed_updates_per_repeat": 8,
        "timed_targets_per_repeat": runs[0]["rates"]["target_tokens"],
        "timed_slots_per_repeat": runs[0]["rates"]["padded_slots"],
        "epoch_2_closure_training_trace_exact": True,
        "scope": "arithmetic and recorded fingerprint agreement with main run; no timer/RSS measurement rerun",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, default=ROOT / "artifacts/ch23_resource_profile.json")
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/ch23_resource_audit.json")
    args = p.parse_args()
    result = audit(args.profile)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
