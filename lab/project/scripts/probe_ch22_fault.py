"""CH22: independent of the four experiments; rerun the CH20 test and record the window diagnostics."""
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
import argparse
import json
from run_ch20 import (ROOT, CONFIG, CONFIG_SHA256, load_frozen_data,
    load_model_config, build_packed_dataset, overflow_probe, require, torch)
from arabic_llm.accumulation import WindowMetrics
from arabic_llm.training_diagnostics import summarize_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts/ch22_fault_probe.json")
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH20 config changed")
    cfg = json.loads(raw)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_frozen_data(ROOT)
    profile = load_model_config(ROOT/cfg["profile"],
        tokenizer_path=ROOT/"artifacts/tokenizer_ch02.json")
    b = cfg["batching"]
    train = build_packed_dataset(data, "train", context_length=b["context_length"],
        chunk_length=b["chunk_length"], pack=b["pack"])
    evidence = overflow_probe(cfg, profile, train)
    windows = [WindowMetrics(**evidence[name]) for name in ("warmup", "skipped", "recovered")]
    summary = summarize_windows(windows, max_grad_norm=cfg["max_grad_norm"])
    require(summary.attempted_windows == 3 and summary.successful_updates == 2,
        "wrong diagnostic counters")
    require(summary.skipped_windows == summary.nonfinite_skips == 1,
        "missing nonfinite skip")
    require(summary.skipped_target_count == windows[1].target_count,
        "skipped targets absent")
    independent_sum = windows[0].sum_nll + windows[2].sum_nll
    require(summary.sum_nll == independent_sum,
        "skipped NLL entered successful updates")
    require(summary.mean_nll == independent_sum/summary.updated_target_count,
        "loss denominator includes failed attempt")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "PASS", "scope": "CPU FP32 synthetic Inf hook; not CUDA FP16",
        "fault": evidence, "diagnostics": asdict(summary)}
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False,
            sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    print("PASS: Inf skip detected; attempts=3 updates=2; weights/moments/LR unchanged; retry recovered.")


if __name__ == "__main__":
    main()
