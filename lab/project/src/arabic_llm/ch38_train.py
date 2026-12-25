"""CH38: practical pretraining from a new initialization; it restores no historical weight.

Each epoch uses train once, with no checkpoint selection by val.
The main metric is the NLL weighted by the number of targets (including EOS; PAD masked),
and BPB for the content alone when checking the documents' bytes. The saved state
is of the CH21 kind, not pickle; the link is rebuilt from the trusted data and plan.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path
import random
from time import perf_counter
from typing import Callable
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch

from .accumulation import AccumulationEngine
from .adamw import ReferenceAdamW
from .lr_schedule import WarmupCosineSchedule
from .model_budget import parameter_counts, fp32_static_bytes
from .packed_data import (
    PackedBatch, PackedDataset, build_packed_dataset, make_packed_loader,
)
from .packed_decoder import PackedDecoderLM
from .sft_checkpoint import model_digest
from .training_checkpoint import (
    CheckpointBinding, DataCursor, RestoredTraining, fingerprint_windows,
    load_training_checkpoint, save_training_checkpoint,
)
from .training_diagnostics import evaluate_split

if TYPE_CHECKING:
    from .ch38_data import PreparedData

OPTIMIZER = {"betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01}
ARCH = {"base": 10000.0, "eps": 1e-5, "backend": "sdpa_math"}
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = "configs/capstone/ch38_training.json"
FORMAT = "arabic_llm.ch38_practical_pretrain.v1"
PILOTS = ("pilot_practical_128.json", "pilot_reference_128.json", "pilot_practical_256.json")
SPLITS = ("train", "val")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(raw).hexdigest()


def _file_sha(path: str | Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class TrainingPlan:
    prepared: PreparedData
    train: PackedDataset
    val: PackedDataset
    # epoch -> accumulation window -> micro-batch
    windows: tuple[tuple[tuple[PackedBatch, ...], ...], ...]
    binding: CheckpointBinding
    epoch_stats: tuple[dict, ...]
    run_contract: dict
    root: Path


@dataclass(frozen=True)
class TrainingRun:
    model: PackedDecoderLM
    report: dict
    timing: dict


def _settings(prepared: PreparedData, root: Path) -> dict:
    raw = (root / CONFIG_PATH).read_bytes()
    cfg = json.loads(raw)
    t, b, c = cfg["training"], cfg["batching"], prepared.profile
    _require(cfg["format"] == FORMAT and cfg["chapter"] == 38 and cfg["version"] == 1,
             "invalid CH38 training config")
    _require(cfg["device"] == "cpu" and cfg["threads"] == 1 and t["precision"] == "fp32",
             "CH38 CPU contract")
    _require(cfg["architecture"] == ARCH and cfg["optimizer"] == OPTIMIZER,
             "CH38 optimizer/architecture contract")
    _require(cfg["selection"] == "terminal epoch only; validation for description, not selection",
             "CH38 checkpoint selection contract")
    _require(cfg["prepared_config_sha256"] == prepared.config_sha256 and
             cfg["data_manifest_sha256"] == _file_sha(prepared.manifest_path),
             "CH38 data contract changed")
    for name in PILOTS:
        _require(cfg["pilot_sha256"][name] == _file_sha(root / "artifacts/ch38" / name),
                 "CH38 pilot evidence differs: " + name)
    _require(c.binding_mode == "frozen" and c.tie_embeddings and
             (c.d_model,c.n_layers,c.n_q_heads,c.n_kv_heads,c.head_dim,c.ffn_hidden_dim)
             == (128,4,4,2,32,384), "CH38 practical model profile")
    _require(b["context_length"] == c.context_length == 256 and
             b["chunk_length"] == 256 and b["pack"] is True, "CH38 packing geometry")
    _require(t["accumulation_steps"] == t["batch_size"] == 2 and
             t["seed"] == 3801 and t["data_order_seed"] == 3802 and
             type(t["epochs"]) is int and t["epochs"] >= 2 and t["max_grad_norm"] == 1.0 and
             type(t["resume_after_epoch"]) is int and 1 <= t["resume_after_epoch"] < t["epochs"],
             "CH38 training contract")
    return {"format": FORMAT, "config_sha256": sha256(raw).hexdigest(),
            "config": cfg, "device": "cpu", "architecture": ARCH.copy(),
            "optimizer": OPTIMIZER.copy(), "selection": cfg["selection"]}


def _loader(ds: PackedDataset, t: dict, *, epoch=0, shuffle=False):
    return make_packed_loader(
        ds, max_slots=t["batch_size"] * ds.context_length,
        max_batch_size=t["batch_size"], seed=t["data_order_seed"],
        epoch=epoch, shuffle=shuffle, num_workers=0,
    )


def _group_batches(batches, accumulation_steps):
    it = iter(batches)
    while window := tuple(islice(it, accumulation_steps)):
        yield window


def _row_key(row):
    return tuple((s.doc_id, s.offset, s.length) for s in row.segments)


def build_plan(prepared: PreparedData, *, root: Path = ROOT) -> TrainingPlan:
    """A closed plan: no model, and no encoding of the test split."""
    root = Path(root)
    contract = _settings(prepared, root)
    profile, data = prepared.profile, prepared.frozen_data
    t, b = contract["config"]["training"], contract["config"]["batching"]
    tokenizer_from_disk = profile.validate_tokenizer(prepared.tokenizer_path)
    _require(data.tokenizer.merges == prepared.tokenizer.merges
             == tokenizer_from_disk.merges, "tokenizer in memory differs from bound bytes")
    train, val = (
        build_packed_dataset(data, split, context_length=b["context_length"],
                             chunk_length=b["chunk_length"], pack=b["pack"])
        for split in SPLITS
    )
    expected = Counter(_row_key(row) for row in train.rows)
    windows = tuple(tuple(_group_batches(_loader(train, t, epoch=e, shuffle=True),
                                         t["accumulation_steps"]))
                    for e in range(t["epochs"]))
    stats = []
    for e, epoch_windows in enumerate(windows, start=1):
        batches = tuple(batch for window in epoch_windows for batch in window)
        _require(bool(epoch_windows) and Counter(_row_key(row)
                 for batch in batches for row in batch.rows) == expected,
                 "train row omitted or duplicated")
        count = sum(batch.target_count for batch in batches)
        _require(count == train.target_count, "train target coverage")
        stats.append({
            "epoch": e, "windows": len(epoch_windows), "micro_batches": len(batches),
            "targets": count, "tail_micro_batches": len(epoch_windows[-1]),
            "tail_targets": sum(batch.target_count for batch in epoch_windows[-1]),
        })
    order_sha, counts = fingerprint_windows(windows)
    _require(sum(counts) > t["warmup_steps"], "schedule too short")
    budget = contract["config"]["budget"]
    _require(budget == {"train_targets_per_epoch": train.target_count,
                         "val_targets_per_pass": val.target_count,
                         "train_rows": len(train), "val_rows": len(val),
                         "planned_updates": sum(counts),
                         "planned_seen_targets": t["epochs"] * train.target_count,
                         "unique_train_target_positions": train.target_count},
             "frozen budget differs from actual plan")
    manifest_sha = _file_sha(prepared.manifest_path)
    binding = CheckpointBinding(profile, manifest_sha, order_sha, counts,
                                _digest(contract))
    # separate the copy of the run contract from the caller's mutable dictionary.
    contract = json.loads(json.dumps(contract, ensure_ascii=False, allow_nan=False))
    return TrainingPlan(prepared, train, val, windows, binding, tuple(stats), contract, root)


def _validate_plan(plan: TrainingPlan) -> None:
    _require(type(plan) is TrainingPlan, "expected TrainingPlan")
    order, counts = fingerprint_windows(plan.windows)
    _require((order, counts) == (plan.binding.order_sha256, plan.binding.windows_per_epoch),
             "window order or content changed")
    _require(_digest(_settings(plan.prepared, plan.root)) == plan.binding.run_sha256
             and _digest(plan.run_contract) == plan.binding.run_sha256,
             "run contract changed")
    _require(_file_sha(plan.prepared.manifest_path) == plan.binding.data_sha256,
             "data manifest changed")
    # an independent rebuild from the inputs, not relying on the checkpoint's description or the link it carries.
    rebuilt = build_plan(plan.prepared, root=plan.root)
    _require(rebuilt.binding == plan.binding and rebuilt.epoch_stats == plan.epoch_stats
             and rebuilt.train == plan.train and rebuilt.val == plan.val,
             "plan differs from independently rebuilt binding")


def _make_engine(plan: TrainingPlan) -> AccumulationEngine:
    t = plan.run_contract["config"]["training"]
    random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    model = PackedDecoderLM(plan.binding.config, seed=t["seed"], dtype=torch.float32,
                            device="cpu", **ARCH)
    optimizer = ReferenceAdamW(model.parameters(), lr=t["peak_lr"],
                               betas=tuple(OPTIMIZER["betas"]),
                               eps=OPTIMIZER["eps"], weight_decay=OPTIMIZER["weight_decay"])
    schedule = WarmupCosineSchedule(
        total_steps=sum(plan.binding.windows_per_epoch), warmup_steps=t["warmup_steps"],
        peak_lr=t["peak_lr"], min_lr=t["min_lr"],
    )
    return AccumulationEngine(model, optimizer, schedule,
                              accumulation_steps=t["accumulation_steps"],
                              max_grad_norm=t["max_grad_norm"], precision=t["precision"])


def _evaluate(model: PackedDecoderLM, plan: TrainingPlan) -> dict:
    t, data = plan.run_contract["config"]["training"], plan.prepared.frozen_data
    metrics = {}
    for split, ds in zip(SPLITS, (plan.train, plan.val)):
        m = evaluate_split(model, _loader(ds, t), split,
                           doc_languages={d.id: d.language for d in data.splits[split]},
                           doc_texts={d.id: d.text for d in data.splits[split]},
                           tokenizer=data.tokenizer)
        _require(m.target_count == ds.target_count and math.isfinite(m.mean_nll)
                 and math.isfinite(m.perplexity), "unexpected evaluation metrics")
        metrics[split] = asdict(m)
    return metrics


def _optimizer_digest(engine: AccumulationEngine) -> str:
    """The fingerprint of the two moments for each parameter and the optimizer step, not the object IDs."""
    h = sha256()
    for name, p in sorted(engine.model.named_parameters()):
        state = engine.optimizer.state[p]
        h.update(name.encode("utf-8"))
        h.update(state["step"].to_bytes(8, "big"))
        for key in ("exp_avg", "exp_avg_sq"):
            val = state[key].detach().contiguous().view(torch.uint8).reshape(-1)
            h.update(bytes(val.tolist()))
    return h.hexdigest()


def _resume_step(engine, plan, cursor, window):
    """Run the window from the continuous engine and from a checkpoint, then continue with the second."""
    engine.optimizer.zero_grad(set_to_none=True)
    engine.model.eval()
    before_sha = model_digest(engine.model)
    opt_before = _optimizer_digest(engine)
    with TemporaryDirectory(prefix="ch38_resume_") as folder:
        path = Path(folder) / "midpoint.ckpt"
        save_training_checkpoint(path, engine, plan.binding, cursor)
        checkpoint_sha = _file_sha(path)
        w0 = engine.train_window(window)
        _require(not w0.skipped, "baseline resume update skipped")
        expected_sha = model_digest(engine.model)
        expected_opt = _optimizer_digest(engine)
        restored = load_training_checkpoint(path, plan.binding, restore_rng=True)
        other = restored.engine
        _require(restored.cursor == cursor and model_digest(other.model) == before_sha
                 and _optimizer_digest(other) == opt_before, "midpoint restoration mismatch")
        w1 = other.train_window(window)
        _require(w0 == w1 and model_digest(other.model) == expected_sha
                 and _optimizer_digest(other) == expected_opt, "resume next update differs")
    return other, w1, {"status":"PASS","midpoint_sha256": checkpoint_sha,
                       "cursor_before": asdict(cursor), "update": w1.update,
                       "model_sha_before":before_sha,"model_sha_after":expected_sha,
                       "optimizer_sha_before":opt_before,"optimizer_sha_after":expected_opt,
                       "exact_metrics":True,"exact_model_and_optimizer":True,
                       "continued_from_restored_engine":True,
                       "midpoint_saved_in_temporary_directory_not_delivered":True}


def train_model(plan: TrainingPlan, checkpoint_path: str | Path, *,
                progress: Callable[[dict], None] | None = None) -> TrainingRun:
    """A new random initialization; one window/one update; no file if training fails."""
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.exists():
        raise FileExistsError(str(checkpoint_path))
    _require(torch.get_num_threads() == 1 and torch.are_deterministic_algorithms_enabled()
             and not torch.is_deterministic_algorithms_warn_only_enabled(),
             "configure CPU 1 thread and strict deterministic algorithms before training")
    start = perf_counter()
    _validate_plan(plan)
    engine = _make_engine(plan)
    model = engine.model
    initial_sha = model_digest(model)
    param_count = sum(p.numel() for p in model.parameters())
    _require(param_count == parameter_counts(plan.binding.config)["total"] and
             model.lm_head_weight is model.token_embedding.weight, "parameter accounting")
    baseline = _evaluate(model, plan)
    observations = [{"epoch": 0, "model_sha256": initial_sha, **baseline}]
    if progress:
        progress(observations[-1])
    cursor = DataCursor(0, 0)
    ledger, times = [], []
    resume = None
    t = plan.run_contract["config"]["training"]
    for e, epoch_windows in enumerate(plan.windows, start=1):
        epoch_start = perf_counter()
        for window in epoch_windows:
            _require(cursor.consumed(plan.binding) == engine.attempted_windows,
                     "cursor before update")
            lr = engine.schedule.lr_at(engine.completed_updates + 1)
            if cursor == DataCursor(t["resume_after_epoch"], 0):
                engine, w, resume = _resume_step(engine, plan, cursor, window)
                model = engine.model
            else:
                w = engine.train_window(window)
            n = sum(batch.target_count for batch in window)
            _require(not w.skipped and w.skip_reason is None and w.update == w.attempt
                     == engine.completed_updates == engine.attempted_windows,
                     "training window failed: do not publish checkpoint")
            _require(w.target_count == n and w.micro_batches == len(window)
                     == w.processed_micro_batches and w.lr == lr and
                     all(x is not None and math.isfinite(x) and x >= 0 for x in
                         (w.sum_nll, w.mean_nll, w.grad_norm, w.clipped_grad_norm)) and
                     math.isclose(w.mean_nll, w.sum_nll / n, rel_tol=1e-12)
                     and w.clipped_grad_norm <= plan.run_contract["config"]["training"]["max_grad_norm"] * (1 + 1e-6),
                     "invalid update evidence")
            after = cursor.advance(plan.binding)
            ledger.append({"epoch": e, "cursor_before": asdict(cursor),
                           "cursor_after": asdict(after), **asdict(w)})
            cursor = after
        observations.append({"epoch": e, "model_sha256": model_digest(model),
                             **_evaluate(model, plan)})
        times.append({"epoch": e, "seconds_train_and_evaluate": perf_counter()-epoch_start})
        if progress:
            progress(observations[-1])
    terminal_sha = observations[-1]["model_sha256"]
    total_windows = sum(plan.binding.windows_per_epoch)
    _require(resume is not None and cursor == DataCursor(len(plan.windows), 0) and
             engine.completed_updates == engine.attempted_windows == total_windows
             and sum(w["target_count"] for w in ledger)
             == len(plan.windows) * plan.train.target_count and initial_sha != terminal_sha,
             "incomplete training or unchanged weights")
    # we do not save old gradients; the CH21 checkpoint holds the model, the optimizer, the schedule and RNG.
    engine.optimizer.zero_grad(set_to_none=True)
    model.eval()
    _require(all(p.grad is None for p in model.parameters())
             and model_digest(model) == terminal_sha, "gradients or weights changed before save")
    save_training_checkpoint(checkpoint_path, engine, plan.binding, cursor)
    report = {
        "format": FORMAT,
        "binding": plan.binding.to_dict(),
        "run_contract": plan.run_contract,
        "model": plan.binding.config.to_dict(),
        "parameters": param_count,
        "static_fp32_bytes": fp32_static_bytes(plan.binding.config),
        "initialization": "random; no historical weights loaded",
        "initial_model_sha256": initial_sha,
        "final_model_sha256": terminal_sha,
        "checkpoint_sha256": _file_sha(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "cursor": asdict(cursor),
        "successful_updates": engine.completed_updates,
        "attempted_windows": engine.attempted_windows,
        "skipped_windows": 0,
        "resume_verification": resume,
        "windows_per_epoch": list(plan.binding.windows_per_epoch),
        "epoch_stats": list(plan.epoch_stats),
        "train_rows": len(plan.train),
        "val_rows": len(plan.val),
        "train_segments": plan.train.segment_count,
        "val_segments": plan.val.segment_count,
        "train_targets_per_epoch": plan.train.target_count,
        "val_targets_per_pass": plan.val.target_count,
        "trained_targets": sum(w["target_count"] for w in ledger),
        "unique_train_target_positions": plan.train.target_count,
        "repeat_factor": len(plan.windows),
        "test_tokens_encoded": 0,
        "test_model_forwards": 0,
        "historical_weights_loaded": 0,
        "observations": observations,
        "windows": ledger,
        "status": "PASS",
    }
    report["learning_observation"] = (
        "terminal validation NLL lower than random initialization"
        if observations[-1]["val"]["mean_nll"] < observations[0]["val"]["mean_nll"]
        else "terminal validation NLL not lower than random initialization")
    return TrainingRun(model, report,
        {"seconds_total_including_plan_validation": perf_counter()-start, "epochs": times})


def restore_model(plan: TrainingPlan, checkpoint_path: str | Path, *,
                  expected_sha256: str | None = None) -> RestoredTraining:
    """Restoring the end point only, by a link not derived from the weight file."""
    _validate_plan(plan)
    if expected_sha256 is not None:
        # we load the same copy of the bytes whose fingerprint we checked; we do not open the original twice.
        raw = Path(checkpoint_path).read_bytes()
        _require(sha256(raw).hexdigest() == expected_sha256, "checkpoint file SHA mismatch")
        with TemporaryDirectory(prefix="ch38_verified_checkpoint_") as folder:
            snapshot = Path(folder) / "checkpoint.ckpt"
            snapshot.write_bytes(raw)
            restored = load_training_checkpoint(snapshot, plan.binding, restore_rng=False)
    else:
        restored = load_training_checkpoint(checkpoint_path, plan.binding, restore_rng=False)
    t = plan.run_contract["config"]["training"]
    engine, model = restored.engine, restored.engine.model
    total = sum(plan.binding.windows_per_epoch)
    _require(restored.cursor == DataCursor(len(plan.windows), 0)
             and engine.attempted_windows == engine.completed_updates == total,
             "CH38 requires complete terminal checkpoint")
    schedule = WarmupCosineSchedule(total, t["warmup_steps"], t["peak_lr"], t["min_lr"])
    _require(engine.schedule == schedule and engine.accumulation_steps == t["accumulation_steps"]
             and engine.max_grad_norm == t["max_grad_norm"] and engine.precision.mode == "fp32"
             and engine.scaler is None and model.backend == ARCH["backend"]
             and model.base == ARCH["base"] and model.eps == ARCH["eps"],
             "checkpoint training settings differ from bound run")
    _require(len(engine.optimizer.param_groups) == 1
             and all(engine.optimizer.param_groups[0][key] == value for key, value in
                     {"lr": schedule.lr_at(total), "betas": tuple(OPTIMIZER["betas"]),
                      "eps": OPTIMIZER["eps"], "weight_decay": OPTIMIZER["weight_decay"]}.items())
             and all(p.requires_grad and p.grad is None for p in model.parameters())
             and all(not m.training for m in model.modules())
             and model.lm_head_weight is model.token_embedding.weight,
             "restored optimizer or model state violates CH38 contract")
    return restored
