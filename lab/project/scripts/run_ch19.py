"""CH19: comparing the teaching AdamW engine with PyTorch on the same path."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from torch.nn import functional as F
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import build_packed_dataset, make_packed_loader
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.pretrain_steps import PretrainEngine, evaluate_packed
from arabic_llm.tensor_batch import IGNORE_INDEX

CONFIG = ROOT / "configs/tensor/ch19.json"
CONFIG_SHA256 = "3b54d45034e9fffeeda9c11441e12891e6356191756886996de09460d886eaea"
REPORT_NAME = "ch19_report.json"
HISTORY_NAME = "ch19_history.csv"
ERROR_FIELDS = ("parameter_max_abs_error", "gradient_max_abs_error",
                "moment1_max_abs_error", "moment2_max_abs_error",
                "mean_nll_abs_error", "grad_norm_abs_error")


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_config():
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH19 config SHA-256 mismatch")
    cfg = json.loads(raw)
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return cfg


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def make_loader(dataset, cfg, seed, epoch=0):
    batch = cfg["batching"]
    return make_packed_loader(dataset, max_slots=batch["max_slots"],
                              max_batch_size=batch["max_batch_size"], seed=seed,
                              epoch=epoch, shuffle=dataset.split == "train",
                              num_workers=batch["num_workers"])


def row_key(row):
    return tuple((s.doc_id, s.offset, s.length) for s in row.segments)


def state_digest(model):
    """The fingerprint of the weight bytes in state_dict order; we do not save the weights themselves."""
    h = sha256()
    for name, value in model.state_dict().items():
        h.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        h.update(bytes(value.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()))
    return h.hexdigest()


def compare_states(models, optimizers, update, tol):
    a, b = models
    oa, ob = optimizers
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    require(list(pa) == list(pb), "parameter order/name mismatch")
    errors = {k: 0.0 for k in ERROR_FIELDS[:4]}
    require(len(oa.state) == len(ob.state) == len(pa), "optimizer state count mismatch")
    for name, p in pa.items():
        q = pb[name]
        require(p.grad is not None and q.grad is not None, f"missing grad: {name}")
        sa, sb = oa.state[p], ob.state[q]
        require(int(sa["step"]) == int(sb["step"].item()) == update,
                f"moment step mismatch for {name}")
        tensors = (("parameter_max_abs_error", p, q, "parameter_atol"),
                   ("gradient_max_abs_error", p.grad, q.grad, "gradient_atol"),
                   ("moment1_max_abs_error", sa["exp_avg"], sb["exp_avg"], "moment1_atol"),
                   ("moment2_max_abs_error", sa["exp_avg_sq"], sb["exp_avg_sq"], "moment2_atol"))
        # we check every element; the mean difference could hide a real deviation.
        for key, x, y, atol_key in tensors:
            x, y = x.detach(), y.detach()
            torch.testing.assert_close(x, y, atol=tol[atol_key], rtol=tol["rtol"],
                                       msg=f"update={update} {name} {key}")
            errors[key] = max(errors[key], float((x-y).abs().max().item()))
    return errors


def explicit_lr(k, n, w, peak, floor):
    if k <= w:
        return peak*k/w
    if w == 0 and n == 1:
        return peak
    p = (k-w)/(n-w) if w else (k-1)/(n-1)
    return floor + 0.5*(peak-floor)*(1+math.cos(math.pi*p))


def independent_eval(model, batches):
    """We sum NLL over the valid positions directly, then divide by the total number of targets."""
    mode = model.training
    model.eval()
    counts, sums, means = [], [], []
    try:
        with torch.no_grad():
            for batch in batches:
                require(batch.split == "val", "independent eval outside val")
                mask = batch.labels != IGNORE_INDEX
                z = model.forward_batch(batch)[mask]
                count = int(mask.sum().item())
                nll = float(F.cross_entropy(z, batch.labels[mask], reduction="sum").item())
                counts.append(count)
                sums.append(nll)
                means.append(nll/count)
    finally:
        model.train(mode)
    return {"target_count": sum(counts), "batch_target_counts": counts,
            "mean_nll": math.fsum(sums)/sum(counts), "sum_nll": math.fsum(sums),
            "incorrect_unweighted_batch_mean_nll": math.fsum(means)/len(means)}


def compare_eval(models, loader, targets, tol, label):
    modes = [m.training for m in models]
    a,b = [evaluate_packed(model, loader) for model in models]
    require(modes == [m.training for m in models], "evaluation did not restore mode")
    independent = independent_eval(models[0], loader)
    require(a.target_count == b.target_count == independent["target_count"] == targets,
            "validation target count mismatch")
    for effect in (a,b):
        require(math.isclose(effect.mean_nll, effect.sum_nll/effect.target_count,
                             rel_tol=1e-12, abs_tol=1e-12), "incorrect weighted validation")
        require(math.isclose(effect.perplexity, math.exp(effect.mean_nll),
                             rel_tol=1e-12, abs_tol=1e-12), "incorrect perplexity")
    err = abs(a.mean_nll-b.mean_nll)
    own_error = abs(a.mean_nll-independent["mean_nll"])
    require(err <= tol["mean_nll_atol"] and own_error <= tol["mean_nll_atol"],
            "validation mean NLL mismatch")
    return {"label": label, "reference": asdict(a), "torch_adamw": asdict(b),
            "mean_nll_abs_error": err, "independent": independent,
            "independent_mean_nll_abs_error": own_error}


def run_pair(cfg, profile, train, val, *, seed, dtype_name, epochs, steps_limit, warmup, history):
    dtype = torch.float32 if dtype_name == "fp32" else torch.float64
    tol = cfg["tolerances"][dtype_name]
    # the schedule length from the real batches, not an approximate document count.
    loaders = [make_loader(train, cfg, seed, epoch) for epoch in range(epochs)]
    val_loader = make_loader(val, cfg, seed=0)
    n_steps = sum(len(loader) for loader in loaders) if steps_limit is None else steps_limit
    h = cfg["optimizer"]
    schedule = WarmupCosineSchedule(total_steps=n_steps, warmup_steps=warmup,
                                    peak_lr=h["peak_lr"], min_lr=h["min_lr"])
    models = [PackedDecoderLM(profile, seed=seed, dtype=dtype, device=cfg["device"],
                             backend="sdpa_math") for _ in range(2)]
    a, b = models
    require(list(a.state_dict()) == list(b.state_dict()), "initial keys differ")
    require(all(torch.equal(x, b.state_dict()[name]) for name,x in a.state_dict().items()),
            "initial states differ")
    require(all(m.lm_head_weight is m.token_embedding.weight for m in models), "weight tie lost")
    require(all(x.data_ptr() != y.data_ptr() for x,y in zip(a.parameters(), b.parameters())),
            "paired arms share live storage")
    initial_sha = state_digest(a)
    require(initial_sha == state_digest(b), "initial state digest mismatch")
    hyper = dict(lr=h["peak_lr"], betas=tuple(h["betas"]), eps=h["eps"],
                 weight_decay=h["weight_decay"])
    optimizers = [ReferenceAdamW(a.parameters(), **hyper),
                  torch.optim.AdamW(b.parameters(), **hyper, foreach=False, fused=False)]
    engines = [PretrainEngine(model, optimizer, schedule) for model,optimizer in zip(models, optimizers)]
    val_targets = sum(row.length for row in val.rows)
    train_targets = sum(row.length for row in train.rows)
    evaluations = [compare_eval(models, val_loader, val_targets, tol, "before")]
    epoch_records = []
    row_index = {row_key(row): i for i,row in enumerate(train.rows)}
    require(len(row_index) == len(train), "duplicate packed train row")
    run_rows = []
    for epoch, loader in enumerate(loaders):
        rows, indices = [], []
        batches = islice(loader, n_steps) if steps_limit is not None else loader
        for batch in batches:
            k = engines[0].completed_updates+1
            selected = [row_index[row_key(row)] for row in batch.rows]
            indices.extend(selected)
            count = int(batch.valid_mask.sum().item())
            bsz, timesteps = batch.input_ids.shape
            require(batch.split == "train" and count == int((batch.labels != IGNORE_INDEX).sum()),
                    "train batch split/target count mismatch")
            # the very same object for both arms: identical data, order and shapes.
            step_a, step_b = (engine.train_step(batch) for engine in engines)
            require(step_a.update == step_b.update == k, "update index mismatch")
            require(step_a.target_count == step_b.target_count == count, "update target count mismatch")
            lr = schedule.lr_at(k)
            require(step_a.lr == step_b.lr == lr, "update LR mismatch")
            require(math.isclose(lr, explicit_lr(k,n_steps,warmup,h["peak_lr"],h["min_lr"]),
                                 rel_tol=1e-14, abs_tol=1e-15), "schedule formula mismatch")
            require(all(g["lr"] == lr for optimizer in optimizers for g in optimizer.param_groups),
                    "optimizer LR mismatch")
            errors = compare_states(models, optimizers, k, tol)
            errors["mean_nll_abs_error"] = abs(step_a.mean_nll-step_b.mean_nll)
            errors["grad_norm_abs_error"] = abs(step_a.grad_norm-step_b.grad_norm)
            require(errors["mean_nll_abs_error"] <= tol["mean_nll_atol"], "train NLL mismatch")
            require(errors["grad_norm_abs_error"] <= tol["gradient_atol"] +
                    tol["rtol"]*abs(step_b.grad_norm), "global grad norm mismatch")
            for step in (step_a,step_b):
                require(math.isclose(step.mean_nll, step.sum_nll/count,
                                     rel_tol=1e-12, abs_tol=1e-12), "train NLL normalization mismatch")
            row = {"dtype": dtype_name, "seed": seed, "epoch": epoch, "update": k,
                   "batch_rows": bsz, "batch_time": timesteps,
                   "batch_row_indices": ";".join(map(str, selected)),
                   "batch_sha256": digest({"row_indices": selected, "inputs": batch.input_ids.tolist(),
                                           "labels": batch.labels.tolist(),
                                           "segment_ids": batch.segment_ids.tolist(),
                                           "position_ids": batch.position_ids.tolist()}),
                   "target_count": count, "lr": lr,
                   "reference_sum_nll": step_a.sum_nll, "torch_sum_nll": step_b.sum_nll,
                   "reference_mean_nll": step_a.mean_nll, "torch_mean_nll": step_b.mean_nll,
                   "reference_grad_norm": step_a.grad_norm, "torch_grad_norm": step_b.grad_norm,
                   **errors}
            rows.append(row)
        total = sum(r["target_count"] for r in rows)
        complete = steps_limit is None
        if complete:
            require(Counter(indices) == Counter(range(len(train))) and total == train_targets,
                    "training epoch does not cover each row/target exactly once")
        else:
            require(len(indices) == len(set(indices)), "probe repeats row")
        first = math.fsum(r["reference_sum_nll"] for r in rows)
        second = math.fsum(r["torch_sum_nll"] for r in rows)
        summary = {"epoch": epoch, "complete_epoch": complete,
                   "steps": len(rows), "first_update": rows[0]["update"], "last_update": rows[-1]["update"],
                   "target_count": total, "rows_visited": len(indices), "row_order_sha256": digest(indices),
                   "ordered_batches_sha256": digest([r["batch_sha256"] for r in rows]),
                   "reference_online_sum_nll": first, "torch_online_sum_nll": second,
                   "reference_online_mean_nll": first/total, "torch_online_mean_nll": second/total}
        epoch_records.append(summary)
        run_rows.extend(rows)
        evaluations.append(compare_eval(models, val_loader, val_targets, tol,
                                        f"after_epoch_{epoch}" if complete else "after_probe"))
        print(f"PASS {dtype_name} seed={seed} epoch={epoch} updates={len(rows)} "
              f"targets={total} val_nll={evaluations[-1]['reference']['mean_nll']:.7f}", flush=True)
    require(all(e.completed_updates == n_steps for e in engines), "step budget mismatch")
    if steps_limit is None:
        require(sum(r["target_count"] for r in run_rows) == train_targets*epochs,
                "incorrect total training target count")
    final_shas = [state_digest(m) for m in models]
    require(all(s != initial_sha for s in final_shas), "model weight hash unchanged")
    require(all(m.lm_head_weight is m.token_embedding.weight for m in models), "weight tie lost")
    maxima = {key: max(r[key] for r in run_rows) for key in ERROR_FIELDS}
    history.extend(run_rows)
    return {"dtype": dtype_name, "seed": seed, "complete_data_epochs": epochs if steps_limit is None else 0,
            "steps": n_steps, "warmup_steps": warmup, "target_count_per_arm": sum(r["target_count"] for r in run_rows),
            "initial_state_sha256": initial_sha, "initial_state_bit_equal": True, "independent_storage": True,
            "final_state_sha256": {"reference": final_shas[0], "torch_adamw": final_shas[1]},
            "final_state_bit_equal": final_shas[0] == final_shas[1],
            "weights_tied": True, "parameter_count": sum(p.numel() for p in a.parameters()),
            "unique_parameter_tensors": len(list(a.parameters())), "state_dict_keys": len(a.state_dict()),
            "optimizer_state_tensors_checked_each_update": len(optimizers[0].state),
            "lr_trace": [r["lr"] for r in run_rows], "exact_lr_trace_match": True,
            "epochs": epoch_records, "evaluations": evaluations, "max_abs_errors": maxima,
            "all_parameter_gradient_moments_within_tolerance": True, "tolerances": tol}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"artifacts")
    args = parser.parse_args()
    cfg = read_config()
    data = load_frozen_data(ROOT)
    ids = {split: {d.id for d in docs} for split,docs in data.splits.items()}
    groups = {split: {d.group_id for d in docs} for split,docs in data.splits.items()}
    for a,b in (("train","val"),("train","test"),("val","test")):
        require(not (ids[a] & ids[b] or groups[a] & groups[b]), "frozen split overlap")
    profile = load_model_config(ROOT/cfg["profile"], tokenizer_path=ROOT/"artifacts/tokenizer_ch02.json")
    batch = cfg["batching"]
    train,val = [build_packed_dataset(data, split, context_length=batch["context_length"],
                                    chunk_length=batch["chunk_length"], pack=batch["pack"])
                 for split in ("train","val")]
    history, runs = [], []
    fp32 = cfg["fp32_runs"]
    for seed in fp32["seeds"]:
        runs.append(run_pair(cfg, profile, train, val, seed=seed, dtype_name="fp32",
                             epochs=fp32["epochs"], steps_limit=None,
                             warmup=fp32["warmup_steps"], history=history))
    probe = cfg["fp64_probe"]
    fp64 = run_pair(cfg, profile, train, val, seed=probe["seed"], dtype_name="fp64",
                    epochs=1, steps_limit=probe["steps"], warmup=probe["warmup_steps"], history=history)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir/HISTORY_NAME
    with csv_path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(history[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    report = {
        "chapter": 19, "status": "PASS", "config": cfg, "config_sha256": CONFIG_SHA256,
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "device": cfg["device"], "backend": "sdpa_math",
                        "torch_threads": torch.get_num_threads(),
                        "torch_interop_threads": torch.get_num_interop_threads()},
        "frozen_data": {
            "contract_sha256": CONTRACT_SHA256, "artifact_hashes": dict(data.hashes),
            "split_document_counts": {k:len(v) for k,v in ids.items()},
            "split_id_sha256": {k:digest(sorted(v)) for k,v in ids.items()},
            "split_group_counts": {k:len(v) for k,v in groups.items()},
            "disjoint_document_and_group_ids": True,
            "test_policy": cfg["policies"]["test"], "test_model_evaluations": 0,
            "training_targets_per_epoch": sum(r.length for r in train.rows),
            "validation_targets_per_pass": sum(r.length for r in val.rows),
            "packed_train_rows": len(train), "packed_val_rows": len(val),
        },
        "model_profile_sha256": sha256((ROOT/cfg["profile"]).read_bytes()).hexdigest(),
        "model": asdict(profile), "fp32_runs": runs, "fp64_probe": fp64,
        "history": {"filename": HISTORY_NAME, "rows": len(history),
                    "sha256": sha256(csv_path.read_bytes()).hexdigest()},
        "notes": [
            "One CSV row = one paired optimizer update (not one update total across both arms).",
            "Train epoch NLL is online, measured BEFORE each update with changing weights.",
            "Val NLL is a fixed-weight, target-weighted measurement over all val batches.",
            "FP64 is a four-update partial-epoch diagnostic, not a complete data epoch.",
            "Tensor agreement is bounded by tolerances, not required to be bit-identical.",
            "No test tokenization, scoring, checkpoint, selected model or speed/quality claims.",
        ],
    }
    out = args.output_dir/REPORT_NAME
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True,
                              allow_nan=False)+"\n", encoding="utf-8")
    print(f"PASS deterministic CH19 report SHA-256={sha256(out.read_bytes()).hexdigest()}")
    print(f"PASS paired history rows={len(history)} SHA-256={report['history']['sha256']}")


if __name__ == "__main__":
    main()
