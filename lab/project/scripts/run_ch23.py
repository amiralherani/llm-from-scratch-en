"""CH23: final pretraining and fixed-rule selection; no tokenizing or evaluation of test."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
import re
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

# reusing pure/fixed operations from CH22; importing them does not start an experiment.
from run_ch22 import (
    ROOT, PROFILE_SHA256, TOKENIZER_PATH, require, digest, write_json, file_meta,
    write_csv, model_sha, make_loader, group_windows, row_key, fixed_eval,
    generation_records, epoch_row,
)
import torch
from arabic_llm.accumulation import AccumulationEngine
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import build_packed_dataset
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.packed_generation import generate_packed
from arabic_llm.training_checkpoint import (
    CheckpointBinding, DataCursor, fingerprint_windows,
    load_training_checkpoint, save_training_checkpoint,
)
from arabic_llm.training_diagnostics import (
    EpochObservation, diagnose_epochs, estimate_training_flops, summarize_windows,
)

CONFIG = ROOT / "configs/tensor/ch23.json"
CONFIG_SHA256 = "2723fbed0dc13cff162f0b048a0deff39512013304a9c22f7ff45c3f205bd97c"
REPORT = "ch23_train_report.json"
HISTORY = "ch23_history.csv"
EPOCHS = "ch23_epochs.csv"
CHECKPOINT = "ch23_pretrained.ckpt"
TERMINAL = "ch23_terminal.ckpt"
GENERATIONS = "ch23_generations.json"
FILES = (REPORT, HISTORY, EPOCHS, CHECKPOINT, GENERATIONS)


def prepare():
    """Building the training/validation plan alone, before training or loading."""
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH23 config SHA-256 mismatch")
    cfg = json.loads(raw)
    require(sha256((ROOT / cfg["profile"]).read_bytes()).hexdigest() == PROFILE_SHA256,
            "profile SHA-256 mismatch")
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)  # called once in a new process, as in CH22
    torch.use_deterministic_algorithms(True)
    data = load_frozen_data(ROOT)
    profile = load_model_config(ROOT / cfg["profile"], tokenizer_path=TOKENIZER_PATH)
    b = cfg["batching"]
    datasets = {
        split: build_packed_dataset(data, split, context_length=b["context_length"],
                                    chunk_length=b["chunk_length"], pack=b["pack"])
        for split in ("train", "val")
    }
    # we use the test IDs only to confirm the separation; we do not call the tokenizer on them.
    ids = {s: {d.id for d in docs} for s, docs in data.splits.items()}
    groups = {s: {d.group_id for d in docs} for s, docs in data.splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        require(not (ids[a] & ids[b] or groups[a] & groups[b]), "split overlap")
    train = datasets["train"]
    plan = tuple(tuple(group_windows(make_loader(train, cfg, e, shuffle=True),
                                     cfg["accumulation_steps"])) for e in range(cfg["epochs"]))
    expected = Counter(row_key(r) for r in train.rows)
    stats = []
    for e, windows in enumerate(plan, start=1):
        batches = [batch for w in windows for batch in w]
        require(Counter(row_key(row) for batch in batches for row in batch.rows) == expected,
                "incomplete or duplicate row coverage")
        targets = sum(batch.target_count for batch in batches)
        require(targets == train.target_count, "target coverage mismatch")
        stats.append({"epoch": e, "windows": len(windows), "micro_batches": len(batches),
                      "targets": targets, "tail_micro_batches": len(windows[-1]),
                      "tail_targets": sum(batch.target_count for batch in windows[-1])})
    order_hash, counts = fingerprint_windows(plan)
    # collected before any update from the independent plan; epochs 6 and 9 have only seven windows.
    require(counts == (8, 8, 8, 8, 8, 7, 8, 8, 7, 8, 8, 8) and
            order_hash == "f49718ad1c55d761f88bfd46cb023263d08bc6ffe38980b34648a049ec361275",
            "unexpected frozen window budget/order")
    frozen = {
        "contract_sha256": CONTRACT_SHA256, "artifact_hashes": dict(data.hashes),
        "split_document_counts": {s: len(v) for s, v in ids.items()},
        "split_id_sha256": {s: digest(sorted(v)) for s, v in ids.items()},
        "document_and_group_ids_disjoint": True,
        "train_rows": len(train), "val_rows": len(datasets["val"]),
        "train_targets_per_epoch": train.target_count,
        "val_targets_per_pass": datasets["val"].target_count,
        "test_model_evaluations": 0, "test_tokens_encoded": 0,
    }
    return cfg, profile, data, datasets, plan, order_hash, counts, stats, frozen


def run_binding(profile, cfg, order_hash, counts):
    run_hash = digest({"config_sha256": CONFIG_SHA256, "seed": cfg["seed"],
                       "lr": cfg["lr"], "selection": cfg["selection"]})
    return CheckpointBinding(profile, CONTRACT_SHA256, order_hash, tuple(counts), run_hash)


def make_engine(cfg, profile, binding):
    h, lr, seed = cfg["optimizer"], cfg["lr"], cfg["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    model = PackedDecoderLM(profile, seed=seed, dtype=torch.float32, device="cpu",
                            backend=cfg["backend"])
    opt = ReferenceAdamW(model.parameters(), lr=lr["peak_lr"], betas=tuple(h["betas"]),
                         eps=h["eps"], weight_decay=h["weight_decay"])
    schedule = WarmupCosineSchedule(total_steps=sum(binding.windows_per_epoch),
                                    warmup_steps=h["warmup_steps"], **lr)
    return AccumulationEngine(model, opt, schedule, accumulation_steps=cfg["accumulation_steps"],
                              max_grad_norm=cfg["max_grad_norm"], precision=cfg["precision"])


def select_epoch(observations, epochs):
    """Completed training epochs only; an exact tie goes to the earlier one, and test is not entered."""
    require(type(epochs) is int and epochs >= 1 and len(observations) == epochs + 1 and
            all(type(o["epoch"]) is int and o["epoch"] == i for i, o in enumerate(observations)),
            "invalid epoch history")
    for o in observations:
        value = o["val"]["mean_nll"]
        require(type(value) in (float, int) and math.isfinite(value) and value >= 0,
                "validation NLL must be finite and nonnegative")
    eligible = observations[1:]
    return min(eligible, key=lambda o: (o["val"]["mean_nll"], o["epoch"]))["epoch"]


def open_selected_checkpoint(path, report_path, *, prepared=None):
    """Rebuilding a trusted link from the configuration; no tokenizing of test and no use of RNG restoring."""
    if prepared is None:
        prepared = prepare()
    cfg, profile, _, _, _, order_hash, counts, _, frozen = prepared
    binding = run_binding(profile, cfg, order_hash, counts)
    report = json.loads(Path(report_path).read_bytes())
    require(report["chapter"] == 23 and report["status"] == "PASS",
            "not a completed CH23 training report")
    require(report["config_sha256"] == CONFIG_SHA256 and report["config"] == cfg and
            report["profile_sha256"] == PROFILE_SHA256 and report["model"] == profile.to_dict() and
            report["frozen_data"] == frozen and report["run"]["binding"] == binding.to_dict(),
            "training report identity mismatch")
    checkpoint = report["checkpoint"]
    e = select_epoch(report["run"]["observations"], cfg["epochs"])
    trace = report["run"]["selection_trace"]
    require(len(trace) == cfg["epochs"] and [t["epoch"] for t in trace] == list(range(1, cfg["epochs"] + 1)) and
            all(t["val_nll"] == report["run"]["observations"][t["epoch"]]["val"]["mean_nll"] for t in trace),
            "candidate trace mismatch")
    best = math.inf
    for i, t in enumerate(trace, start=1):
        improves = t["val_nll"] < best
        require(t["selected_at_epoch"] is improves and
                t["cursor"] == {"epoch": i, "next_window": 0} and
                t["attempted_windows"] == sum(counts[:i]) and
                type(t["successful_updates"]) is int and 0 <= t["successful_updates"] <= t["attempted_windows"] and
                type(t["candidate_bytes"]) is int and t["candidate_bytes"] > 0 and
                all(type(t[k]) is str and re.fullmatch(r"[0-9a-f]{64}", t[k]) is not None
                    for k in ("candidate_sha256", "model_sha256")),
                "invalid candidate state trace")
        if improves:
            best = t["val_nll"]
    selected = trace[e - 1]
    require(checkpoint["selected_epoch"] == e and checkpoint["cursor"] == {"epoch": e, "next_window": 0} and
            checkpoint["binding"] == binding.to_dict() and
            checkpoint["sha256"] == selected["candidate_sha256"] and
            checkpoint["bytes"] == selected["candidate_bytes"] and
            checkpoint["successful_updates"] == selected["successful_updates"] and
            checkpoint["attempted_windows"] == selected["attempted_windows"] and
            checkpoint["model_sha256"] == selected["model_sha256"] and
            checkpoint["val_nll"] == selected["val_nll"],
            "checkpoint selection mismatch")
    actual = file_meta(Path(path))
    require(actual["bytes"] == checkpoint["bytes"] and actual["sha256"] == checkpoint["sha256"],
            "selected checkpoint digest mismatch")
    restored = load_training_checkpoint(path, binding, restore_rng=False)
    require(restored.cursor == DataCursor(e, 0) and model_sha(restored.engine.model) == checkpoint["model_sha256"] and
            restored.engine.completed_updates == checkpoint["successful_updates"] and
            restored.engine.attempted_windows == checkpoint["attempted_windows"],
            "loaded selected checkpoint state mismatch")
    return restored, report, prepared


def execute_run(prepared, output):
    cfg, profile, data, datasets, plan, order_hash, counts, stats, frozen = prepared
    binding = run_binding(profile, cfg, order_hash, counts)
    engine = make_engine(cfg, profile, binding)
    initial_sha = model_sha(engine.model)
    parameters = sum(p.numel() for p in engine.model.parameters())
    require(parameters == 147776, "unexpected Tiny Frozen parameter count")
    start = fixed_eval(engine.model, cfg, data, datasets)
    observations = [EpochObservation(0, start["train"], start["val"], None)]
    gen_before = generation_records(engine.model, cfg, data)
    cursor = DataCursor(0, 0)
    history, trace = [], []
    best = None
    selected_generation = None
    terminal = None
    with TemporaryDirectory(prefix=".ch23-candidates-", dir=output) as scratch:
        candidate = Path(scratch) / "candidate.ckpt"
        for epoch, windows in enumerate(plan, start=1):
            records = []
            for window in windows:
                require(cursor.consumed(binding) == engine.attempted_windows, "cursor mismatch")
                expected_lr = engine.schedule.lr_at(engine.completed_updates + 1)
                result = engine.train_window(window)
                require(result.lr == expected_lr and result.attempt == engine.attempted_windows,
                        "LR or attempt mismatch")
                require(result.target_count == sum(b.target_count for b in window) and
                        result.micro_batches == len(window), "bad window accounting")
                if not result.skipped:
                    require(result.update == engine.completed_updates and
                            result.clipped_grad_norm <= cfg["max_grad_norm"] * (1 + 1e-6),
                            "update/clip mismatch")
                cursor = cursor.advance(binding)
                require(cursor.consumed(binding) == engine.attempted_windows,
                        "cursor did not advance")
                history.append({"seed": cfg["seed"], "epoch": epoch, "window": len(records) + 1,
                                "tail": len(window) < cfg["accumulation_steps"],
                                "micro_target_counts": ";".join(str(b.target_count) for b in window),
                                **asdict(result)})
                records.append(result)
            summary = summarize_windows(records, max_grad_norm=cfg["max_grad_norm"])
            require(summary.target_count == datasets["train"].target_count,
                    "epoch target count mismatch")
            metrics = fixed_eval(engine.model, cfg, data, datasets)
            observations.append(EpochObservation(epoch, metrics["train"], metrics["val"], summary))
            # we record the fingerprint of a full real candidate at each epoch, not a guessed fingerprint.
            val_nll = metrics["val"].mean_nll
            boundary_sha = model_sha(engine.model)
            save_training_checkpoint(candidate, engine, binding, cursor)
            cm = file_meta(candidate)
            improves = best is None or val_nll < best["val_nll"]
            entry = {
                "epoch": epoch, "val_nll": val_nll,
                "model_sha256": boundary_sha, "candidate_sha256": cm["sha256"],
                "candidate_bytes": cm["bytes"], "cursor": asdict(cursor),
                "successful_updates": engine.completed_updates,
                "attempted_windows": engine.attempted_windows,
                "selected_at_epoch": improves,
            }
            trace.append(entry)
            if improves:
                candidate.replace(output / CHECKPOINT)
                selected_generation = generation_records(engine.model, cfg, data)
                best = entry
            elif epoch == cfg["epochs"]:
                # we also save the last state even if it is not the best on val.
                candidate.replace(output / TERMINAL)
                terminal = {**file_meta(output / TERMINAL), "epoch": epoch,
                            "cursor": asdict(cursor), "model_sha256": boundary_sha,
                            "successful_updates": engine.completed_updates,
                            "attempted_windows": engine.attempted_windows}
            else:
                candidate.unlink()
            print(f"PASS epoch={epoch}/{cfg['epochs']} train={metrics['train'].mean_nll:.6f} "
                  f"val={val_nll:.6f} skips={summary.skipped_windows} "
                  f"selection={'new_best' if improves else 'retain'}", flush=True)
    require(cursor == DataCursor(cfg["epochs"], 0), "terminal cursor mismatch")
    final_sha = model_sha(engine.model)
    require(final_sha != initial_sha, "training made no parameter change")
    require(best is not None and selected_generation is not None, "no selected checkpoint")
    observed = [asdict(o) for o in observations]
    selected_epoch = select_epoch(observed, cfg["epochs"])
    require(best["epoch"] == selected_epoch, "incremental and offline selection disagree")
    require(best == trace[selected_epoch - 1], "best trace mismatch")
    require((terminal is None) == (selected_epoch == cfg["epochs"]), "terminal policy mismatch")

    # checking the real load after all training is over and before reaching test.
    selected_path = output / CHECKPOINT
    restored = load_training_checkpoint(selected_path, binding, restore_rng=False)
    require(restored.cursor == DataCursor(selected_epoch, 0) and
            model_sha(restored.engine.model) == best["model_sha256"] and
            restored.engine.completed_updates == best["successful_updates"] and
            restored.engine.attempted_windows == best["attempted_windows"],
            "restored selected state mismatch")
    require(best["successful_updates"] > 0 and best["model_sha256"] != initial_sha,
            "selected checkpoint has no effective training")
    restored_metrics = fixed_eval(restored.engine.model, cfg, data, datasets)
    require(restored_metrics["train"] == observations[selected_epoch].train and
            restored_metrics["val"] == observations[selected_epoch].val,
            "restored selected fixed metrics mismatch")
    loaded_generation = generation_records(restored.engine.model, cfg, data)
    require(loaded_generation == selected_generation, "restored selected generation mismatch")

    checkpoint = {**file_meta(selected_path), "binding": binding.to_dict(),
                  "selected_epoch": selected_epoch, "cursor": asdict(restored.cursor),
                  "val_nll": best["val_nll"], "model_sha256": best["model_sha256"],
                  "successful_updates": best["successful_updates"],
                  "attempted_windows": best["attempted_windows"],
                  "restored_weights_metrics_generation_exact": True,
                  "selection": cfg["selection"]}
    require(checkpoint["sha256"] == best["candidate_sha256"], "selected candidate bytes mismatch")
    gen_report = {"seed": cfg["seed"], "selected_epoch": selected_epoch,
                  "checkpoint_sha256": checkpoint["sha256"], "before": gen_before,
                  "after_loaded_checkpoint": loaded_generation, "live_and_loaded_exact": True,
                  "policy": cfg["policies"]["generation"]}

    updated = sum(o.windows.updated_target_count for o in observations[1:])
    attempted = sum(o.windows.target_count for o in observations[1:])
    run = {
        "seed": cfg["seed"], "binding": binding.to_dict(), "parameter_count": parameters,
        "initial_model_sha256": initial_sha, "final_model_sha256": final_sha,
        "schedule": asdict(engine.schedule), "observations": observed,
        "diagnosis": asdict(diagnose_epochs(observations, **cfg["diagnosis"])),
        "selection_trace": trace, "final_cursor": asdict(cursor),
        "attempted_windows": engine.attempted_windows, "successful_updates": engine.completed_updates,
        "skipped_windows": engine.attempted_windows - engine.completed_updates,
        "attempted_targets": attempted, "updated_targets": updated,
        "skipped_targets": attempted - updated,
        "approximate_training_flops_6PD": estimate_training_flops(parameters, updated),
    }
    rows = [epoch_row(cfg["seed"], "ch23_fixed", o) for o in observations]
    write_csv(output / HISTORY, history)
    write_csv(output / EPOCHS, rows)
    write_json(output / GENERATIONS, gen_report)
    report = {
        "chapter": 23, "status": "PASS", "config": cfg, "config_sha256": CONFIG_SHA256,
        "model": profile.to_dict(), "profile_sha256": PROFILE_SHA256,
        "environment": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                        "device": "cpu", "backend": cfg["backend"],
                        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                        "deterministic": torch.are_deterministic_algorithms_enabled()},
        "frozen_data": frozen,
        "data_plan": {"order_sha256": order_hash, "windows_per_epoch": list(counts),
                      "epochs": stats, "planned_windows": sum(counts),
                      "planned_targets": sum(e["targets"] for e in stats)},
        "run": run, "checkpoint": checkpoint, "terminal_checkpoint": terminal,
        "history": {**file_meta(output / HISTORY), "rows": len(history)},
        "epochs_csv": {**file_meta(output / EPOCHS), "rows": len(rows)},
        "generations": file_meta(output / GENERATIONS),
        "notes": [
            "Validation selection uses trained epochs 1..12 only; initial epoch zero is a diagnostic baseline.",
            "Candidate full checkpoint hashes were computed from files at every epoch; nonselected nonterminal files were discarded.",
            "All 12 epochs ran regardless of held-out or validation loss; no early stopping.",
            "NLL is summed over valid targets; online vs fixed-weight NLL are distinct.",
            "Content BPB excludes EOS NLL; denominator is exact UTF-8 document bytes under the frozen tokenizer.",
            "Test is checked only through the frozen data contract, never encoded or scored here.",
            "6PD is a rough teaching estimate, not measured FLOPs or elapsed seconds.",
            "Resource/throughput measurements and final held-out evaluation are separate artifacts.",
            "Small authored bilingual corpus and tiny model; no general language or deployment claim.",
        ],
    }
    write_json(output / REPORT, report)
    for name in (*FILES, *((TERMINAL,) if terminal is not None else ())):
        print(f"PASS {name} SHA-256={file_meta(output / name)['sha256']}", flush=True)
    print(f"PASS validation selection: epoch={selected_epoch}, val NLL={best['val_nll']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--generate-from", type=Path)
    parser.add_argument("--report", type=Path, help="the CH23 report to link to the selection; by default next to the checkpoint")
    parser.add_argument("--prompt")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=202623)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.prompt is not None and args.generate_from is None:
        parser.error("--prompt requires --generate-from")
    if args.report is not None and args.generate_from is None:
        parser.error("--report requires --generate-from")
    if args.prompt is None and (args.temperature != 0.0 or args.top_k is not None or
                                args.seed != 202623 or args.max_new_tokens != 16):
        parser.error("custom generation options require --prompt")
    if args.generate_from is not None:
        report_path = args.report or args.generate_from.parent / REPORT
        restored, report, prepared = open_selected_checkpoint(args.generate_from, report_path)
        cfg, _, data, *_ = prepared
        if args.prompt is None:
            generated = generation_records(restored.engine.model, cfg, data)
        else:
            result = generate_packed(restored.engine.model, data.tokenizer, args.prompt,
                                     tokenizer_path=TOKENIZER_PATH,
                                     max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                                     top_k=args.top_k, seed=args.seed)
            generated = [{"prompt": args.prompt, **asdict(result)}]
        print(json.dumps({"checkpoint": file_meta(args.generate_from), "selected_epoch": report["checkpoint"]["selected_epoch"],
                          "generated": generated}, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
        return
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    require(not any((output / name).exists() for name in (*FILES, TERMINAL)),
            "CH23 artifacts already exist; use a fresh --output-dir")
    execute_run(prepare(), output)


if __name__ == "__main__":
    main()
