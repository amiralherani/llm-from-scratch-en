"""CH23: a real CPU measurement, keeping the non-deterministic timing apart from the training report."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "artifacts/ch23_resource_profile.json"
REPEATS = 3


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def rss_snapshot():
    """Linux ru_maxrss: the peak over the process's life, and VmRSS: a current snapshot from /proc."""
    import resource
    require(sys.platform.startswith("linux"), "RSS units audited on Linux only")
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    row = next(line for line in status.splitlines() if line.startswith("VmRSS:"))
    fields = row.split()
    require(len(fields) == 3 and fields[2] == "kB", "unexpected Linux VmRSS units")
    return {
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "current_rss_kib": int(fields[1]),
    }


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def worker():
    # called in a new process; PyTorch is not loaded in the parent.
    memory = {"before_torch_import": rss_snapshot()}
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from run_ch23 import (CONFIG_SHA256, prepare, run_binding, make_engine, model_sha)
    from arabic_llm.model_budget import parameter_counts, fp32_static_bytes
    from arabic_llm.model_config import load_model_config
    from arabic_llm.resource_accounting import (
        window_cost, measured_rates, logical_training_tensor_bytes,
    )
    memory["after_torch_and_runner_import"] = rss_snapshot()

    cfg, profile, data, datasets, plan, order_hash, counts, _, frozen = prepare()
    require(cfg["chapter"] == 23 and cfg["device"] == "cpu" and cfg["precision"] == "fp32",
            "CH23 profile requires the fixed CPU FP32 run")
    require(torch.get_num_threads() == 1 and torch.get_num_interop_threads() == 1,
            "unexpected torch thread settings")
    require(set(datasets) == {"train", "val"} and
            frozen["test_model_evaluations"] == 0 and frozen["test_tokens_encoded"] == 0,
            "unexpected split access")
    require(len(plan) >= 2 and len(plan[0]) == len(plan[1]) == 8,
            "profile requires two complete eight-window epochs")
    binding = run_binding(profile, cfg, order_hash, counts)
    engine = make_engine(cfg, profile, binding)
    warmup, measured = plan[0], plan[1]
    warm_costs, costs = tuple(map(window_cost, warmup)), tuple(map(window_cost, measured))
    require(all(p.device.type == "cpu" and p.dtype == torch.float32
                for p in engine.model.parameters()), "unexpected model device or precision")
    require(sum(c.target_tokens for c in warm_costs) ==
            sum(c.target_tokens for c in costs) == datasets["train"].target_count,
            "profile split or epoch coverage mismatch")
    memory["after_setup_including_materialized_plan_and_model"] = rss_snapshot()

    # the benchmark warmup is separate from warmup_steps for the LR schedule.
    warm_records = [engine.train_window(window) for window in warmup]
    measured_rates(warm_costs, warm_records, 1.0)  # an arithmetic check, not a measured time.
    require(engine.completed_updates == 8 and engine.attempted_windows == 8,
            "warmup did not complete")
    memory["after_warmup"] = rss_snapshot()

    # the timing limits: train_window only, without fit/chunking/packing/evaluation/saving or fingerprints.
    start_wall = time.perf_counter_ns()
    start_cpu = time.process_time_ns()
    records = [engine.train_window(window) for window in measured]
    elapsed_cpu = (time.process_time_ns() - start_cpu) / 1e9
    elapsed_wall = (time.perf_counter_ns() - start_wall) / 1e9
    memory["after_measurement_before_accounting"] = rss_snapshot()
    require(elapsed_cpu > 0, "nonpositive process CPU time")
    rates = measured_rates(costs, records, elapsed_wall)
    require(engine.completed_updates == 16 and engine.attempted_windows == 16,
            "timed epoch did not complete")

    inventory = logical_training_tensor_bytes(engine.model, engine.optimizer)
    analytic_tiny = fp32_static_bytes(profile)
    require(inventory["parameter_elements"] == parameter_counts(profile)["total"] == 147776,
            "unexpected model parameter budget")
    for key in ("weights", "gradients", "adam_first_moment", "adam_second_moment"):
        require(inventory[key + "_bytes"] == analytic_tiny[key],
                f"actual logical {key} payload disagrees with FP32 budget")
    require(inventory["weight_gradient_adam_total_bytes"] ==
            analytic_tiny["weights_gradients_moments"], "FP32 storage total mismatch")
    require(inventory["parameter_tensors"] == inventory["adam_state_parameter_count"],
            "uninitialized optimizer states")
    reference = load_model_config(ROOT / "configs/model/reference_frozen.json",
                                  tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")
    reference_parameters = parameter_counts(reference)["total"]
    require(reference_parameters == 12884352, "unexpected analytical reference profile")
    # we take the fingerprints after the timing and after the memory snapshot, so their cost is not measured.
    trace = [asdict(x) for x in records]
    trace_sha = hashlib.sha256(json.dumps(trace, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()

    return {
        "scope": "actual training-window profiling only; never scores test",
        "config_sha256": CONFIG_SHA256,
        "order_sha256": order_hash,
        "seed": cfg["seed"],
        "profile": cfg["profile"],
        "environment": {
            "device": "cpu", "precision": "fp32", "backend": cfg["backend"],
            "python": platform.python_version(), "torch": str(torch.__version__),
            "system": platform.system(), "machine": platform.machine(),
            "cpu_model": cpu_model(), "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
            "mkl_num_threads": os.getenv("MKL_NUM_THREADS"),
            "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        },
        "policy": {
            "warmup_epoch": 1, "measured_epoch": 2,
            "warmup_windows": len(warmup), "timed_windows": len(measured),
            "warmup_targets": sum(c.target_tokens for c in warm_costs),
            "measured_update_first": records[0].update,
            "measured_update_last": records[-1].update,
            "timed_boundary": "8 train_window calls on pre-materialized train batches; excludes setup, packing, evaluation, checkpoint, hash, and memory/accounting reads",
            "test_model_evaluations": 0, "test_tokens_encoded": 0,
        },
        "wall_time_seconds": elapsed_wall,
        "process_cpu_time_seconds": elapsed_cpu,
        "process_cpu_to_wall_ratio": elapsed_cpu / elapsed_wall,
        "rates": rates,
        "window_costs": [asdict(x) for x in costs],
        "repeat_trace_sha256": trace_sha,
        "end_model_sha256": model_sha(engine.model),
        "memory_rss": memory,
        "logical_tensor_payload": inventory,
        "reference_fp32_analytic_not_executed": {
            "parameter_elements": reference_parameters, **fp32_static_bytes(reference),
        },
    }


def range_median(values):
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def run_profile():
    # the processes run one after another and do not compete; outside system load is not isolated.
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    results = []
    for repeat in range(1, REPEATS + 1):
        child = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker"],
                               env=env, cwd=ROOT, check=True, capture_output=True, text=True)
        if child.stderr:
            print(child.stderr, file=sys.stderr, end="")
        measured = json.loads(child.stdout)
        results.append(measured)
        rates = measured["rates"]
        rss = measured["memory_rss"]["after_measurement_before_accounting"]["peak_rss_kib"]
        print(f"repeat {repeat}: {measured['wall_time_seconds']:.6f} s, "
              f"{rates['target_tokens_per_second']:.2f} targets/s, "
              f"{rates['padded_slots_per_second']:.2f} slots/s, peak RSS {rss} KiB",
              flush=True)
    expected = results[0]
    for run in results[1:]:
        for key in ("config_sha256", "order_sha256", "seed", "profile", "policy",
                    "window_costs", "repeat_trace_sha256", "end_model_sha256",
                    "logical_tensor_payload", "reference_fp32_analytic_not_executed"):
            require(run[key] == expected[key], f"resource repetitions disagree: {key}")
    for run in results:
        hwm = [snapshot["peak_rss_kib"] for snapshot in run["memory_rss"].values()]
        require(hwm == sorted(hwm), "lifetime peak RSS decreased")
        for field in ("successful_updates", "target_tokens", "padded_slots",
                      "padding_slots", "micro_batches", "target_fraction_of_slots"):
            require(run["rates"][field] == expected["rates"][field],
                    f"resource repetition budget differs: {field}")

    summary = {
        field: range_median([r[field] for r in results])
        for field in ("wall_time_seconds", "process_cpu_time_seconds", "process_cpu_to_wall_ratio")
    }
    summary.update({
        field: range_median([r["rates"][field] for r in results])
        for field in ("target_tokens_per_second", "padded_slots_per_second", "updates_per_second")
    })
    summary["lifetime_peak_rss_kib_through_measurement"] = range_median([
        r["memory_rss"]["after_measurement_before_accounting"]["peak_rss_kib"] for r in results])
    summary["current_rss_kib_after_measurement"] = range_median([
        r["memory_rss"]["after_measurement_before_accounting"]["current_rss_kib"] for r in results])

    return {
        "chapter": 23, "format": "arabic_llm.ch23_resource_profile", "version": 1,
        "deterministic_timing": False, "separate_from_training_artifacts": True,
        "sequential_fresh_process_repeats": REPEATS,
        "identical_window_trace_and_end_model_across_repeats": True,
        "scope_notes": [
            "Independent profiling run from scratch; not the 12-epoch timed end-to-end training run.",
            "Measured epoch 2 follows one full untimed warmup epoch; LR schedule is unchanged.",
            "Wall clock rates count successful complete windows; targets exclude PAD and slots count every B*T including PAD.",
            "Window time includes validations, forward/backward, clipping and ReferenceAdamW update, excludes packing/setup/evaluation/checkpoint and fingerprinting.",
            "Each Linux ru_maxrss is lifetime process high-water RSS in KiB, not phase-local or tensor-only memory, and includes imports, materialized 12-epoch plan, allocator overhead and other process allocations.",
            "VmRSS is the current process RSS snapshot, not a peak. No baseline subtraction is treated as a tensor memory measurement.",
            "Logical payload is measured numel*element_size for live weight/gradient/AdamW tensors and separate model buffers; not allocator storage or activations or temporaries.",
            "Reference Frozen static budget is analytical only; no reference training, GPU, or speed extrapolation was executed.",
            "Wall-clock results are descriptive, environment-dependent, sequential (not concurrent repeats). Other system load was not controlled; no uncertainty or deployment claim.",
            "No held-out test tokenization or evaluation in this independent training probe.",
        ],
        "summary_min_median_max": summary,
        "repeat_runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(), ensure_ascii=False, allow_nan=False))
        return
    result = run_profile()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print("PASS actual CH23 resource profile:", result["summary_min_median_max"], flush=True)


if __name__ == "__main__":
    main()
