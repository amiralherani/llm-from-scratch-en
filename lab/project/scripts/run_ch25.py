"""CH25: fine-tuning directed at the assistant only, from the chosen CH23 weight."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from shutil import copyfile
from tempfile import TemporaryDirectory
from run_ch23 import (ROOT, digest, file_meta, model_sha, require, select_epoch,
                      write_csv, write_json, open_selected_checkpoint as open_base_checkpoint)
from run_ch24 import enc_record
import torch
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.chat_batch import collate_chat_encodings
from arabic_llm.chat_template import Message
from arabic_llm.instruction_data import load_instruction_splits
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.sft import SFTTrainer, evaluate_sft
from arabic_llm.sft_checkpoint import SFTBinding, save_sft_checkpoint, load_sft_checkpoint
from arabic_llm.chat_generation import generate_chat
from arabic_llm.tokenizer import ByteBPETokenizer

CONFIG = ROOT / "configs/training/ch25.json"
CONFIG_SHA256 = "b23c31603a5e33ac75aad198f039c8082abe1542124d6b9b276a10fe085e154b"
REPORT, HISTORY, EPOCHS, CHECKPOINT, GENERATIONS = (
    "ch25_report.json", "ch25_history.csv", "ch25_epochs.csv",
    "ch25_sft.ckpt", "ch25_generations.json")
FILES = (REPORT, HISTORY, EPOCHS, CHECKPOINT, GENERATIONS)

def chunks(records, size):
    return tuple(tuple(records[i:i + size]) for i in range(0, len(records), size))

def prepare():
    """Check the identity, load the given weight, and build the train/val path only."""
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH25 config SHA-256 mismatch")
    cfg = json.loads(raw)
    refs = cfg["references"]
    for key, ref in refs.items():
        require(file_meta(ROOT / ref["path"])["sha256"] == ref["sha256"], f"dependency: {key}")
    def path(key):
        return ROOT / refs[key]["path"]
    ch24 = json.loads(path("ch24_report").read_bytes())
    ch24cfg = json.loads(path("ch24_config").read_bytes())
    data = load_instruction_splits(ROOT)  # a check of the schema and fingerprints only, even for test
    require(ch24["chapter"] == 24 and ch24["status"] == "PASS" and ch24["config"] == ch24cfg
            and ch24["dataset_fingerprint"] == data.fingerprint and
            ch24["split_fingerprints"] == dict(data.split_fingerprints), "CH24 report/data mismatch")
    tokenizer = ByteBPETokenizer.load(path("tokenizer"))
    # the trusted function sets CPU and PyTorch determinism; it does not restore RNG.
    restored, base_report, _ = open_base_checkpoint(path("base_checkpoint"), path("base_training_report"))
    base = restored.engine.model
    base_sha = model_sha(base)
    require(base_sha == base_report["checkpoint"]["model_sha256"], "wrong base weights")
    prior_optimizer_states = len(restored.engine.optimizer.state)
    del restored  # dropping the old optimizer; we start the SFT moments afresh.
    profile = base.config
    require(profile.context_length == cfg["batching"]["context_length"] and
            profile.vocab_size == ch24cfg["vocab_size"] and
            torch.get_num_threads() == cfg["threads"] and
            torch.are_deterministic_algorithms_enabled() and
            all(p.dtype == torch.float32 and p.device.type == "cpu" for p in base.parameters()),
            "wrong base geometry/runtime")
    records = {s: data.splits[s] for s in ("train", "val")}
    encoded, rows = {}, {}
    for split, recs in records.items():
        pairs = [enc_record(r, tokenizer, profile.context_length) for r in recs]
        encoded[split], rows[split] = zip(*pairs)
        old = [json.loads(line) for line in path(f"ch24_{split}_encodings").read_text().splitlines()]
        require(digest(rows[split]) == digest(old), f"{split} encoding mismatch")
    def collate(enc):
        return collate_chat_encodings(enc, vocab_size=profile.vocab_size,
                                      max_context=profile.context_length, tokenizer=tokenizer)
    size = cfg["batching"]["batch_size"]
    accumulation = cfg["batching"]["accumulation_steps"]
    fixed_batches = {s: tuple(collate(b) for b in chunks(enc, size)) for s, enc in encoded.items()}
    totals = {s: sum(b.assistant_candidate_count for b in batches) for s, batches in fixed_batches.items()}
    require(len(records["train"]) == cfg["budget"]["train_records"] and
            totals == {"train": cfg["budget"]["train_targets_per_epoch"], "val": 44}, "split size")
    # the plan is fixed before the first update, with every record checked at every epoch.
    plan, plan_batches = [], []
    for epoch in range(1, cfg["epochs"] + 1):
        order = list(range(len(records["train"])))
        random.Random(cfg["data_order_seed"] + epoch).shuffle(order)
        groups = chunks(chunks(order, size), accumulation)
        windows, specs = [], []
        for window_idx, microbatches in enumerate(groups, 1):
            batches = tuple(collate([encoded["train"][i] for i in mb]) for mb in microbatches)
            specs.append({"window": window_idx,
                "microbatch_record_ids": [[records["train"][i].id for i in mb] for mb in microbatches],
                "microbatch_target_counts": [b.assistant_candidate_count for b in batches],
                "target_count": sum(b.assistant_candidate_count for b in batches)})
            windows.append(batches)
        ids = [rid for spec in specs for mb in spec["microbatch_record_ids"] for rid in mb]
        require(Counter(ids) == Counter(r.id for r in records["train"]), "row coverage")
        require(len(windows) == cfg["budget"]["windows_per_epoch"] and
                sum(len(w) for w in windows) == cfg["budget"]["micro_batches_per_epoch"] and
                sum(x["target_count"] for x in specs) == totals["train"], "window budget")
        plan.append({"epoch": epoch, "shuffle_seed": cfg["data_order_seed"] + epoch,
                     "windows": specs})
        plan_batches.append(tuple(windows))
    require(sum(len(x["windows"]) for x in plan) == cfg["budget"]["total_attempted_windows"] and
            cfg["epochs"] * totals["train"] == cfg["budget"]["total_train_targets"], "total budget")
    frozen = {
        "dataset_fingerprint": data.fingerprint, "split_fingerprints": dict(data.split_fingerprints),
        "references": refs, "records": {s: len(rs) for s, rs in records.items()},
        "assistant_targets_per_pass": totals,
        "valid_targets_per_pass": {s: sum(b.target_count for b in batches)
                                   for s, batches in fixed_batches.items()},
        "test_policy": "schema/hash validation only; no test tokenization or forwarding",
        "instruction_test_tokens_encoded": 0, "instruction_test_model_evaluations": 0,
        "pretraining_test_tokens_encoded": 0, "pretraining_test_model_evaluations": 0,
        "plan_sha256": digest(plan)}
    return dict(cfg=cfg, tokenizer=tokenizer, records=records, encoded=encoded, rows=rows,
                fixed_batches=fixed_batches, data_plan=plan, plan_batches=plan_batches,
                frozen=frozen, base_model=base, base_sha=base_sha, base_report=base_report,
                profile=profile, prior_optimizer_states=prior_optimizer_states)

def make_binding(prepared, observation):
    refs = prepared["cfg"]["references"]
    return SFTBinding(
        model_config=prepared["profile"], tokenizer_sha256=refs["tokenizer"]["sha256"],
        template_sha256=refs["template"]["sha256"],
        dataset_manifest_sha256=refs["dataset_manifest"]["sha256"],
        dataset_fingerprint=prepared["frozen"]["dataset_fingerprint"],
        base_checkpoint_sha256=refs["base_checkpoint"]["sha256"], sft_config_sha256=CONFIG_SHA256,
        selected_epoch=observation["epoch"], selected_updates=observation["successful_updates"],
        selected_val_nll=observation["val"]["mean_nll"])

def generation_records(model, prepared):
    cfg, tokenizer = prepared["cfg"], prepared["tokenizer"]
    g = cfg["generation"]
    require(g["split"] == "val", "only predetermined validation prompts")
    by_id = {r.id: r for r in prepared["records"]["val"]}
    out = []
    for rid in g["record_ids"]:
        r = by_id[rid]
        messages = tuple(r.messages[:-1])
        kw = dict(max_new_tokens=g["max_new_tokens"],
                  tokenizer_path=ROOT / cfg["references"]["tokenizer"]["path"])
        out.append({"id": rid, "language": r.language, "split": "val",
            "messages": [asdict(m) for m in messages], "reference_assistant": r.messages[-1].content,
            "greedy": asdict(generate_chat(model, tokenizer, messages, **kw, temperature=0.0)),
            "sampling": asdict(generate_chat(model, tokenizer, messages, **kw, **g["sampling"]))})
    return out

def fixed_eval(model, prepared):
    return {s: asdict(evaluate_sft(model, batches)) for s, batches in prepared["fixed_batches"].items()}

def selected_metadata(trace, observations, prepared):
    epoch = select_epoch(observations, prepared["cfg"]["epochs"])
    t = trace[epoch - 1]
    return {
        "filename": CHECKPOINT, "sha256": t["candidate_sha256"], "bytes": t["candidate_bytes"],
        "selected_epoch": epoch, "successful_updates": t["successful_updates"],
        "attempted_windows": t["attempted_windows"], "model_sha256": t["model_sha256"],
        "val_nll": t["val_nll"], "binding": make_binding(prepared, observations[epoch]).to_dict(),
        "weights_only": True, "resumable_training": False}

def epoch_csv_row(e):
    return {"epoch": e["epoch"], "attempted_windows": e["attempted_windows"],
        "successful_updates": e["successful_updates"], "skipped_windows": e["skipped_windows"],
        "consumed_targets": e["consumed_targets"], "updated_targets": e["updated_targets"],
        **{f"{s}_{k}": v for s in ("train", "val") for k, v in e[s].items()}}

def open_sft_selected_checkpoint(path, report_path, *, prepared=None):
    """Check the selection and the identity, then load a new weight without training or using test."""
    if prepared is None:
        prepared = prepare()
    cfg = prepared["cfg"]
    report = json.loads(Path(report_path).read_bytes())
    require(report["chapter"] == 25 and report["status"] == "PASS" and
            report["config_sha256"] == CONFIG_SHA256 and report["config"] == cfg and
            report["frozen_data"] == prepared["frozen"] and
            report["model"] == prepared["profile"].to_dict() and
            report["initial_model_sha256"] == prepared["base_sha"] and
            report["run"]["data_plan"] == prepared["data_plan"], "CH25 report identity mismatch")
    observations, trace = report["run"]["observations"], report["run"]["selection_trace"]
    require(len(trace) == cfg["epochs"], "wrong candidate trace length")
    epoch = select_epoch(observations, cfg["epochs"])
    best = math.inf
    for i, t in enumerate(trace, 1):
        o = observations[i]
        nll = o["val"]["mean_nll"]
        require(t["epoch"] == i and t["val_nll"] == nll and
                t["selected_at_epoch"] is (nll < best) and
                t["attempted_windows"] == i * cfg["budget"]["windows_per_epoch"] and
                o["attempted_windows"] == t["attempted_windows"] and
                type(t["successful_updates"]) is int and o["successful_updates"] == t["successful_updates"] and
                0 <= t["successful_updates"] <= o["attempted_windows"] and
                o["val"]["target_count"] == prepared["frozen"]["assistant_targets_per_pass"]["val"] and
                all(type(t[k]) is str and len(t[k]) == 64 and all(c in "0123456789abcdef" for c in t[k])
                    for k in ("candidate_sha256", "model_sha256")) and
                type(t["candidate_bytes"]) is int and t["candidate_bytes"] > 0, "invalid candidate trace")
        best = min(best, nll)
    expected = selected_metadata(trace, observations, prepared)
    require(report["checkpoint"] == expected, "inconsistent selected checkpoint")
    meta = file_meta(Path(path))
    require(meta["sha256"] == expected["sha256"] and meta["bytes"] == expected["bytes"],
            "selected checkpoint bytes mismatch")
    model = load_sft_checkpoint(path, make_binding(prepared, observations[epoch]),
                                tokenizer_path=ROOT / cfg["references"]["tokenizer"]["path"])
    require(model_sha(model) == expected["model_sha256"], "loaded weight digest mismatch")
    return model, report, prepared

def execute_run(prepared, output):
    cfg, model = prepared["cfg"], prepared["base_model"]
    h, lr, budget = cfg["optimizer"], cfg["lr"], cfg["budget"]
    profile = prepared["profile"]
    require(sum(p.numel() for p in model.parameters()) == 147776, "unexpected parameter count")
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    optimizer = ReferenceAdamW(model.parameters(), lr=lr["peak_lr"], betas=tuple(h["betas"]),
                               eps=h["eps"], weight_decay=h["weight_decay"])
    initial_optimizer_states = len(optimizer.state)
    require(initial_optimizer_states == 0, "SFT optimizer state is not fresh")
    schedule = WarmupCosineSchedule(total_steps=budget["total_attempted_windows"],
                                    warmup_steps=h["warmup_steps"], **lr)
    trainer = SFTTrainer(model, optimizer, schedule,
                         accumulation_steps=cfg["batching"]["accumulation_steps"],
                         max_grad_norm=cfg["max_grad_norm"])
    history, observations, trace = [], [], []
    def observe(epoch):
        return {"epoch": epoch, "attempted_windows": trainer.attempted_windows,
                "successful_updates": trainer.completed_updates,
                "skipped_windows": trainer.attempted_windows - trainer.completed_updates,
                "consumed_targets": sum(w["target_count"] for w in history),
                "updated_targets": sum(w["target_count"] for w in history if not w["skipped"]),
                **fixed_eval(model, prepared)}
    observations.append(observe(0))
    gen_before = generation_records(model, prepared)
    require(model_sha(model) == prepared["base_sha"], "diagnostics mutated base weights")
    best = math.inf
    with TemporaryDirectory(prefix="ch25-candidate-", dir=output) as scratch:
        candidate = Path(scratch) / CHECKPOINT
        for ep, (plan, windows) in enumerate(zip(prepared["data_plan"], prepared["plan_batches"]), 1):
            for spec, batches in zip(plan["windows"], windows):
                result = trainer.train_window(batches)
                require(result.target_count == spec["target_count"], "target count drift")
                # we use up the tail window and the skipped window without retrying.
                history.append({"epoch": ep, "window": spec["window"],
                    "microbatch_record_ids": json.dumps(spec["microbatch_record_ids"], separators=(",", ":")),
                    "microbatch_target_counts": json.dumps(spec["microbatch_target_counts"], separators=(",", ":")),
                    **asdict(result), "successful_updates_after": trainer.completed_updates,
                    "attempted_windows_after": trainer.attempted_windows})
            o = observe(ep)
            observations.append(o)
            require(o["attempted_windows"] == budget["windows_per_epoch"] * ep and
                    o["consumed_targets"] == budget["train_targets_per_epoch"] * ep, "epoch coverage")
            save_sft_checkpoint(candidate, model, make_binding(prepared, o))
            candidate_meta = file_meta(candidate)
            nll = o["val"]["mean_nll"]
            improves = nll < best
            trace.append({"epoch": ep, "val_nll": nll, "selected_at_epoch": improves,
                "attempted_windows": trainer.attempted_windows,
                "successful_updates": trainer.completed_updates, "model_sha256": model_sha(model),
                "candidate_sha256": candidate_meta["sha256"], "candidate_bytes": candidate_meta["bytes"]})
            if improves:
                best = nll
                copyfile(candidate, output / CHECKPOINT)
            candidate.unlink()
            print(f"epoch={ep:02d} train_nll={o['train']['mean_nll']:.6f} val_nll={nll:.6f} updates={trainer.completed_updates}", flush=True)
    selected = selected_metadata(trace, observations, prepared)
    terminal_sha = model_sha(model)
    winning = observations[selected["selected_epoch"]]
    # generation from the winning weight only, after all epochs are over, and not for selection.
    selected_model = load_sft_checkpoint(output / CHECKPOINT, make_binding(prepared, winning),
                                         tokenizer_path=ROOT / cfg["references"]["tokenizer"]["path"])
    require(model_sha(selected_model) == selected["model_sha256"], "wrong selected weights")
    metrics = fixed_eval(selected_model, prepared)
    require(all(metrics[s] == winning[s] for s in ("train", "val")), "reloaded metrics differ")
    selected_generation = generation_records(selected_model, prepared)
    require(model_sha(selected_model) == selected["model_sha256"], "generation mutated weights")
    write_csv(output / HISTORY, history)
    write_csv(output / EPOCHS, [epoch_csv_row(o) for o in observations])
    write_json(output / GENERATIONS, {
        "chapter": 25, "selection_scope": "minimum validation NLL; generation not a selection metric",
        "config": cfg["generation"], "base_model_sha256": prepared["base_sha"],
        "selected_model_sha256": selected["model_sha256"], "selected_epoch": selected["selected_epoch"],
        "before": gen_before, "selected": selected_generation,
        "limitations": "raw completions, including malformed UTF-8 if flagged; no capability claim"})
    terminal = observations[-1]
    report = {
        "chapter": 25, "status": "PASS", "config_sha256": CONFIG_SHA256, "config": cfg,
        "model": profile.to_dict(), "parameters": sum(p.numel() for p in model.parameters()),
        "environment": {"torch": str(torch.__version__), "device": "cpu", "precision": "fp32",
                        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
        "frozen_data": prepared["frozen"], "initial_model_sha256": prepared["base_sha"],
        "base": {"selected_epoch": prepared["base_report"]["checkpoint"]["selected_epoch"],
                 "model_sha256": prepared["base_sha"],
                 "checkpoint_sha256": cfg["references"]["base_checkpoint"]["sha256"],
                 "discarded_pretraining_optimizer_states": prepared["prior_optimizer_states"],
                 "new_optimizer_initial_state_count": initial_optimizer_states},
        "run": {"data_plan": prepared["data_plan"], "observations": observations, "selection_trace": trace,
            "planned_windows": budget["total_attempted_windows"],
            "attempted_windows": terminal["attempted_windows"],
            "successful_updates": terminal["successful_updates"],
            "skipped_windows": terminal["skipped_windows"],
            "consumed_targets": terminal["consumed_targets"],
            "updated_targets": terminal["updated_targets"], "terminal_model_sha256": terminal_sha,
            "optimizer_final_state_count": len(optimizer.state), "selected_reload_metrics_exact": True},
        "checkpoint": selected,
        "outputs": {name: file_meta(output / name) for name in (HISTORY, EPOCHS, GENERATIONS)},
        "limitations": ["Tiny Frozen educational model and only 28 train/6 val instruction records.",
                        "Assistant-only NLL/PPL must not be compared directly with CH23 pretraining PPL.",
                        "Validation used for selection, not an untouched estimate of generalization.",
                        "No test model evaluation here; no capability or deployment claim.",
                        "Checkpoint is weights-only, not a resumable optimizer/RNG state."]}
    write_json(output / REPORT, report)
    print(f"PASS CH25 selected epoch={selected['selected_epoch']} val_nll={selected['val_nll']:.6f}", flush=True)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--generate-from", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=202625)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.generate_from is not None:
        model, report, prepared = open_sft_selected_checkpoint(
            args.generate_from, args.report or args.generate_from.parent / REPORT)
        if args.prompt is None:
            generated = generation_records(model, prepared)
        else:
            generated = [asdict(generate_chat(model, prepared["tokenizer"], (Message("user", args.prompt),),
                max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k,
                seed=args.seed, tokenizer_path=ROOT / prepared["cfg"]["references"]["tokenizer"]["path"]))]
        print(json.dumps({"selected_epoch": report["checkpoint"]["selected_epoch"],
                          "checkpoint": file_meta(args.generate_from), "generated": generated},
                         ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
        return
    if (args.prompt is not None or args.report is not None or args.temperature != 0.0 or
            args.top_k is not None or args.seed != 202625 or args.max_new_tokens != 16):
        parser.error("generation options require --generate-from")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    require(not any((output / name).exists() for name in FILES),
            "CH25 artifacts already exist; use a fresh --output-dir")
    execute_run(prepare(), output)

if __name__ == "__main__":
    main()
