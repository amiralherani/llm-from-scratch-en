"""CH22: a descriptive two-seed experiment to diagnose pretraining from scratch."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from arabic_llm.accumulation import AccumulationEngine
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import build_packed_dataset, make_packed_loader
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.packed_generation import generate_packed
from arabic_llm.training_checkpoint import (
    CheckpointBinding, DataCursor, fingerprint_windows,
    load_training_checkpoint, save_training_checkpoint,
)
from arabic_llm.training_diagnostics import (
    EpochObservation, diagnose_epochs, estimate_training_flops,
    evaluate_split, summarize_windows,
)

CONFIG = ROOT / "configs/tensor/ch22.json"
CONFIG_SHA256 = "97c6df4c3a5fb39752b9c68a1c8d2973c93490e6e2cb51d22d106c053e71d4ee"
PROFILE_SHA256 = "6cf47ef05c427b2a49ad6734b1f523b30ae035d49e818bfae6d977903a93597c"
TOKENIZER_PATH = ROOT / "artifacts/tokenizer_ch02.json"
REPORT = "ch22_report.json"
HISTORY = "ch22_history.csv"
EPOCHS = "ch22_epochs.csv"
CHECKPOINT = "ch22_pretrained.ckpt"
GENERATIONS = "ch22_generations.json"
FILES = (REPORT, HISTORY, EPOCHS, CHECKPOINT, GENERATIONS)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return sha256(canonical_bytes(value)).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def file_meta(path):
    raw = path.read_bytes()
    return {"filename": path.name, "sha256": sha256(raw).hexdigest(), "bytes": len(raw)}


def write_csv(path, rows):
    require(bool(rows), "empty CSV")
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def model_sha(model):
    # a fingerprint for each name, shape, type and bytes; without NumPy or pickle.
    hashes = {}
    for name, tensor in model.state_dict().items():
        raw = bytes(tensor.detach().cpu().contiguous().view(torch.uint8).flatten().tolist())
        hashes[name] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                        "sha256": sha256(raw).hexdigest()}
    return digest(hashes)


def make_loader(dataset, cfg, epoch=0, *, shuffle=False):
    b = cfg["batching"]
    return make_packed_loader(dataset, max_slots=b["max_slots"], max_batch_size=b["max_batch_size"],
                              seed=cfg["data_order_seed"], epoch=epoch, shuffle=shuffle,
                              num_workers=b["num_workers"])


def group_windows(batches, k):
    stream = iter(batches)
    while group := tuple(islice(stream, k)):
        yield group


def row_key(row):
    return tuple((s.doc_id, s.offset, s.length) for s in row.segments)


def prepare():
    # checking the bytes we use; the configuration is closed before the results are seen.
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH22 config SHA-256 mismatch")
    cfg = json.loads(raw)
    require(sha256((ROOT / cfg["profile"]).read_bytes()).hexdigest() == PROFILE_SHA256,
            "profile SHA-256 mismatch")
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_frozen_data(ROOT)
    profile = load_model_config(ROOT / cfg["profile"], tokenizer_path=TOKENIZER_PATH)
    b = cfg["batching"]
    datasets = {
        split: build_packed_dataset(data, split, context_length=b["context_length"],
                                    chunk_length=b["chunk_length"], pack=b["pack"])
        for split in ("train", "val")
    }
    ids = {s: {d.id for d in docs} for s, docs in data.splits.items()}
    groups = {s: {d.group_id for d in docs} for s, docs in data.splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        require(not (ids[a] & ids[b] or groups[a] & groups[b]), "split overlap")
    train = datasets["train"]
    # one plan for all the arms; the epochs differ in order, not in budget.
    plan = tuple(tuple(group_windows(make_loader(train, cfg, e, shuffle=True),
                                     cfg["accumulation_steps"])) for e in range(cfg["epochs"]))
    expected = Counter(row_key(r) for r in train.rows)
    plan_stats = []
    for e, windows in enumerate(plan, start=1):
        batches = [batch for w in windows for batch in w]
        require(Counter(row_key(row) for batch in batches for row in batch.rows) == expected,
                "incomplete/duplicate row coverage")
        targets = sum(batch.target_count for batch in batches)
        require(targets == train.target_count, "target coverage mismatch")
        plan_stats.append({"epoch": e, "windows": len(windows), "micro_batches": len(batches),
                           "targets": targets, "tail_micro_batches": len(windows[-1]),
                           "tail_targets": sum(batch.target_count for batch in windows[-1])})
    order_hash, counts = fingerprint_windows(plan)
    require(all(n == 8 for n in counts), "unexpected fixed budget")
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
    return cfg, profile, data, datasets, plan, order_hash, counts, plan_stats, frozen


def run_binding(profile, cfg, order_hash, counts, seed, arm):
    # an independent fingerprint for each arm; we do not mix weights from another learning rate or seed.
    run_hash = digest({"config_sha256": CONFIG_SHA256, "seed": seed, "arm": arm,
                       "lr": cfg["arms"][arm]})
    return CheckpointBinding(profile, CONTRACT_SHA256, order_hash, tuple(counts), run_hash)


def make_engine(cfg, profile, binding, seed, arm):
    h, lr = cfg["optimizer"], cfg["arms"][arm]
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


def fixed_eval(model, cfg, data, datasets):
    # the loss of fixed weights; we do not mix it with the mean loss while the weights are updated.
    return {
        split: evaluate_split(model, make_loader(ds, cfg), split,
                              doc_languages={d.id: d.language for d in data.splits[split]},
                              doc_texts={d.id: d.text for d in data.splits[split]},
                              tokenizer=data.tokenizer)
        for split, ds in datasets.items()
    }


def generation_records(model, cfg, data):
    result = []
    spec = cfg["generation"]
    for language, prompt in sorted(spec["prompts"].items()):
        for mode, options in (("greedy", {"temperature": 0.0}),
                              ("sampled_top_k", spec["sampling"])):
            record = generate_packed(model, data.tokenizer, prompt,
                                     tokenizer_path=TOKENIZER_PATH,
                                     max_new_tokens=spec["max_new_tokens"], **options)
            result.append({"language": language, "prompt": prompt, "mode": mode, **asdict(record)})
    return result


def epoch_row(seed, arm, observation):
    train, val, w = observation.train, observation.val, observation.windows
    return {
        "seed": seed, "arm": arm, "epoch": observation.epoch,
        "train_targets": train.target_count, "train_sum_nll": train.sum_nll,
        "train_nll": train.mean_nll, "train_ppl": train.perplexity,
        "train_content_bpb": train.content_bpb.bits_per_byte,
        "val_targets": val.target_count, "val_sum_nll": val.sum_nll,
        "val_nll": val.mean_nll, "val_ppl": val.perplexity,
        "val_content_bpb": val.content_bpb.bits_per_byte,
        "val_minus_train_nll": val.mean_nll - train.mean_nll,
        "online_nll": None if w is None else w.mean_nll,
        "online_targets": None if w is None else w.updated_target_count,
        "attempted_windows": None if w is None else w.attempted_windows,
        "successful_updates": None if w is None else w.successful_updates,
        "skipped_windows": None if w is None else w.skipped_windows,
        "updated_targets": None if w is None else w.updated_target_count,
        "clipped_windows": None if w is None else w.clipped_windows,
        "grad_norm_mean": None if w is None else w.grad_norm_mean,
        "grad_norm_max": None if w is None else w.grad_norm_max,
    }


def execute_run(cfg, profile, data, datasets, plan, binding, seed, arm,
                output, representative):
    engine = make_engine(cfg, profile, binding, seed, arm)
    initial_model_sha = model_sha(engine.model)
    parameters = sum(p.numel() for p in engine.model.parameters())
    require(parameters == 147776, "unexpected Tiny Frozen parameter count")
    start = fixed_eval(engine.model, cfg, data, datasets)
    observations = [EpochObservation(0, start["train"], start["val"], None)]
    before_generation = generation_records(engine.model, cfg, data) if representative else None
    cursor = DataCursor(0, 0)
    window_rows = []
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
                        result.clipped_grad_norm <= cfg["max_grad_norm"] * (1.0 + 1e-6),
                        "update/clip mismatch")
            cursor = cursor.advance(binding)
            require(cursor.consumed(binding) == engine.attempted_windows, "cursor did not advance")
            window_rows.append({"seed": seed, "arm": arm, "epoch": epoch,
                                "window": len(records) + 1, "tail": len(window) < cfg["accumulation_steps"],
                                "micro_target_counts": ";".join(str(b.target_count) for b in window),
                                **asdict(result)})
            records.append(result)
        summary = summarize_windows(records, max_grad_norm=cfg["max_grad_norm"])
        require(summary.target_count == datasets["train"].target_count, "epoch targets mismatch")
        metrics = fixed_eval(engine.model, cfg, data, datasets)
        observations.append(EpochObservation(epoch, metrics["train"], metrics["val"], summary))
        print(f"PASS seed={seed} arm={arm} epoch={epoch} train={metrics['train'].mean_nll:.6f} "
              f"val={metrics['val'].mean_nll:.6f} skips={summary.skipped_windows}", flush=True)
    require(cursor == DataCursor(len(plan), 0), "terminal cursor mismatch")
    final_model_sha = model_sha(engine.model)
    require(final_model_sha != initial_model_sha, "training made no change to parameters")
    diagnosis = diagnose_epochs(observations, **cfg["diagnosis"])
    updated_targets = sum(o.windows.updated_target_count for o in observations[1:])
    attempted = sum(o.windows.target_count for o in observations[1:])
    summary = {
        "seed": seed, "arm": arm, "binding": binding.to_dict(), "parameter_count": parameters,
        "initial_model_sha256": initial_model_sha, "final_model_sha256": final_model_sha,
        "schedule": asdict(engine.schedule), "observations": [asdict(o) for o in observations],
        "diagnosis": asdict(diagnosis), "final_cursor": asdict(cursor),
        "attempted_windows": engine.attempted_windows, "successful_updates": engine.completed_updates,
        "skipped_windows": engine.attempted_windows - engine.completed_updates,
        "attempted_targets": attempted, "updated_targets": updated_targets,
        "skipped_targets": attempted - updated_targets,
        "approximate_training_flops_6PD": estimate_training_flops(parameters, updated_targets),
    }
    epoch_rows = [epoch_row(seed, arm, o) for o in observations]
    generation_report = checkpoint_meta = None
    if representative:
        path = output / CHECKPOINT
        # we read the real artifact and generate from it; a live weight in memory is not enough.
        expected_after = generation_records(engine.model, cfg, data)
        save_training_checkpoint(path, engine, binding, cursor)
        restored = load_training_checkpoint(path, binding, restore_rng=False)
        require(restored.cursor == cursor and model_sha(restored.engine.model) == final_model_sha,
                "checkpoint final weights/cursor differ")
        actual_after = generation_records(restored.engine.model, cfg, data)
        require(actual_after == expected_after, "checkpoint generation differs from live weights")
        generation_report = {"seed": seed, "arm": arm, "before": before_generation,
                             "after_loaded_checkpoint": actual_after, "live_and_loaded_exact": True,
                             "policy": cfg["policies"]["generation"]}
        checkpoint_meta = {**file_meta(path), "binding": binding.to_dict(),
                           "cursor": asdict(cursor), "model_sha256": final_model_sha,
                           "successful_updates": engine.completed_updates,
                           "restored_weights_and_generation_exact": True,
                           "selection": cfg["policies"]["checkpoint"]}
    return summary, window_rows, epoch_rows, generation_report, checkpoint_meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--generate-from", type=Path,
                        help="load the representative CH22 checkpoint, check its link, then generate the fixed texts")
    parser.add_argument("--prompt", help="a custom prompt instead of the two fixed tests")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.prompt is not None and args.generate_from is None:
        parser.error("--prompt requires --generate-from")
    if args.prompt is None and (args.temperature != 0.0 or args.top_k is not None or
                                args.seed != 2026 or args.max_new_tokens != 16):
        parser.error("custom generation options require --prompt")
    cfg, profile, data, datasets, plan, order_hash, counts, plan_stats, frozen = prepare()
    rep = cfg["representative"]
    if args.generate_from is not None:
        binding = run_binding(profile, cfg, order_hash, counts, rep["seed"], rep["arm"])
        restored = load_training_checkpoint(args.generate_from, binding, restore_rng=False)
        require(restored.cursor == DataCursor(len(plan), 0), "expected representative terminal checkpoint")
        if args.prompt is None:
            generated = generation_records(restored.engine.model, cfg, data)
        else:
            result = generate_packed(restored.engine.model, data.tokenizer, args.prompt,
                                     tokenizer_path=TOKENIZER_PATH,
                                     max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                                     top_k=args.top_k, seed=args.seed)
            generated = [{"prompt": args.prompt, **asdict(result)}]
        print(json.dumps({"checkpoint": file_meta(args.generate_from), "generated": generated},
                         ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
        return
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    runs, history, epoch_rows = [], [], []
    generation_report = checkpoint_meta = None
    for seed in cfg["seeds"]:
        for arm in ("lr_low", "lr_high"):
            binding = run_binding(profile, cfg, order_hash, counts, seed, arm)
            result, windows, epochs, generated, checkpoint = execute_run(
                cfg, profile, data, datasets, plan, binding, seed, arm, output,
                seed == rep["seed"] and arm == rep["arm"],
            )
            runs.append(result)
            history.extend(windows)
            epoch_rows.extend(epochs)
            if generated is not None:
                generation_report, checkpoint_meta = generated, checkpoint
    require(generation_report is not None and checkpoint_meta is not None, "missing representative")
    comparisons = []
    for seed in cfg["seeds"]:
        low, high = (next(r for r in runs if r["seed"] == seed and r["arm"] == a)
                     for a in ("lr_low", "lr_high"))
        require(low["initial_model_sha256"] == high["initial_model_sha256"], "unpaired initialization")
        require(low["observations"][0] == high["observations"][0], "unpaired initial evaluation")
        require(low["attempted_windows"] == high["attempted_windows"] and
                low["attempted_targets"] == high["attempted_targets"], "unpaired budget")
        final_low, final_high = low["observations"][-1], high["observations"][-1]
        comparisons.append({"seed": seed, "initialization_equal": True, "attempt_budget_equal": True,
                            "final_val_nll_high_minus_low": final_high["val"]["mean_nll"] - final_low["val"]["mean_nll"],
                            "final_train_nll_high_minus_low": final_high["train"]["mean_nll"] - final_low["train"]["mean_nll"]})
    require(len({r["initial_model_sha256"] for r in runs}) == len(cfg["seeds"]), "seeds produced same model")
    write_csv(output / HISTORY, history)
    write_csv(output / EPOCHS, epoch_rows)
    write_json(output / GENERATIONS, generation_report)
    report = {
        "chapter": 22, "status": "PASS", "config": cfg, "config_sha256": CONFIG_SHA256,
        "model": profile.to_dict(), "profile_sha256": PROFILE_SHA256,
        "environment": {"python": sys.version.split()[0], "torch": str(torch.__version__), "device": "cpu",
                        "backend": cfg["backend"], "threads": torch.get_num_threads(),
                        "interop_threads": torch.get_num_interop_threads(),
                        "deterministic": torch.are_deterministic_algorithms_enabled()},
        "frozen_data": frozen,
        "data_plan": {"order_sha256": order_hash, "windows_per_epoch": list(counts),
                      "epochs": plan_stats, "planned_windows_per_run": sum(counts),
                      "planned_targets_per_run": sum(x["targets"] for x in plan_stats)},
        "runs": runs, "paired_comparisons": comparisons, "checkpoint": checkpoint_meta,
        "history": {**file_meta(output / HISTORY), "rows": len(history)},
        "epochs_csv": {**file_meta(output / EPOCHS), "rows": len(epoch_rows)},
        "generations": file_meta(output / GENERATIONS),
        "notes": ["NLL is summed over valid target tokens then divided by their count; never average batch means.",
                  "Online window loss uses moving parameters; epoch train and val metrics use fixed parameters.",
                  "Content BPB excludes EOS NLL and divides by exact UTF-8 document bytes; same packed context as NLL.",
                  "6PD is a rough dense-training estimate over updated target tokens, not measured FLOPs.",
                  "Test is only checked via the frozen data contract, never encoded or scored.",
                  "Four exploratory runs on authored small corpus; no early-stop selection, significance or universal LR claims.",
                  "CH21 checkpoint is terminal for this declared schedule; it is not a production pretrained model."],
    }
    write_json(output / REPORT, report)
    for name in FILES:
        print(f"PASS {name} SHA-256={file_meta(output / name)['sha256']}", flush=True)


if __name__ == "__main__":
    main()
