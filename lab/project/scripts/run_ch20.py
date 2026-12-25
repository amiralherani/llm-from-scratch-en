"""CH20: target-weighted gradient accumulation, mixed precision and a stability check."""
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
from arabic_llm.accumulation import AccumulationEngine
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.amp_packed import mixed_packed_logits
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import build_packed_dataset, collate_packed_rows, make_packed_loader
from arabic_llm.packed_decoder import PackedDecoderLM, packed_batch_nll
from arabic_llm.pretrain_steps import evaluate_packed
from arabic_llm.precision import PrecisionPolicy, LossScaler

CONFIG = ROOT/"configs/tensor/ch20.json"
CONFIG_SHA256 = "0c8a797dcc2af5a34a4b125fef16cd50eab1bf8df4bcd98c7efc17f830928be3"
REPORT = "ch20_report.json"
HISTORY = "ch20_history.csv"


def require(condition, name):
    if not condition:
        raise RuntimeError(name)


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def state_digest(model, optimizer=None):
    # fingerprints for measurement only: we do not save the weights or the optimizer state.
    h = sha256()
    def add(value):
        h.update(json.dumps([str(value.dtype), list(value.shape)]).encode())
        h.update(bytes(value.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()))
    for name, p in model.named_parameters():
        h.update(name.encode())
        add(p)
        if optimizer is not None:
            state = optimizer.state.get(p)
            if state:
                h.update(str(state["step"]).encode())
                add(state["exp_avg"])
                add(state["exp_avg_sq"])
            else:
                h.update(b"empty_optimizer_state")
    return h.hexdigest()


def make_model(profile, seed, dtype=torch.float32):
    return PackedDecoderLM(profile, seed=seed, dtype=dtype, device="cpu", backend="sdpa_math")


def make_optimizer(model, cfg):
    h = cfg["optimizer"]
    return ReferenceAdamW(model.parameters(), lr=h["peak_lr"], betas=tuple(h["betas"]),
                          eps=h["eps"], weight_decay=h["weight_decay"])


def make_loader(dataset, cfg, seed=0, epoch=0):
    kw = cfg["batching"]
    return make_packed_loader(dataset, max_slots=kw["max_slots"], max_batch_size=kw["max_batch_size"],
                              seed=seed, epoch=epoch, shuffle=dataset.split == "train",
                              num_workers=kw["num_workers"])


def window_batches(batches, n):
    it = iter(batches)
    while True:
        group = list(islice(it, n))
        if not group:
            return
        yield group


def norm(pairs):
    return math.sqrt(math.fsum(float(x.detach().double().square().sum().item()) for x in pairs))


def parameter_delta(a, b):
    diffs = [x.detach().double()-y.detach().double()
             for x,y in zip(a.parameters(), b.parameters())]
    return {"max_abs": max(float(x.abs().max()) for x in diffs), "l2": norm(diffs)}


def check_grads(model, measured_norm, limit):
    grads = [p.grad for p in model.parameters()]
    require(all(g is not None and torch.isfinite(g).all().item() for g in grads), "nonfinite/absent gradient")
    measured = norm(grads)
    require(math.isclose(measured, measured_norm, rel_tol=1e-6, abs_tol=1e-9),
            "recorded clipped norm mismatch")
    require(measured <= limit*(1+1e-6), "gradient clip bound exceeded")
    return measured


def evaluate_both(arms, loader, targets, label):
    out = {"label": label}
    for name, model, opt, engine in arms:
        before = state_digest(model, opt)
        mode = model.training
        e = evaluate_packed(model, loader)
        require(model.training == mode and state_digest(model, opt) == before,
                "validation modified model/moments or mode")
        require(e.target_count == targets and e.mean_nll == e.sum_nll/e.target_count,
                "weighted validation coverage or NLL mismatch")
        require(math.isclose(e.perplexity, math.exp(e.mean_nll), rel_tol=1e-12), "invalid perplexity")
        out[name] = asdict(e)
    return out


def row_key(row):
    return tuple((s.doc_id,s.offset,s.length) for s in row.segments)


def micro_trace(batches, index):
    return [{"rows":[index[row_key(r)] for r in b.rows], "shape":list(b.input_ids.shape),
             "targets":b.target_count, "input_sha256":digest(b.input_ids.tolist()),
             "label_sha256":digest(b.labels.tolist())} for b in batches]


def main_pair(cfg, profile, train, val):
    seed, epochs, accum = cfg["seed"], cfg["epochs"], cfg["accumulation_steps"]
    loaders = [make_loader(train, cfg, seed, epoch) for epoch in range(epochs)]
    n_steps = sum(math.ceil(len(loader)/accum) for loader in loaders)
    h = cfg["optimizer"]
    schedule = WarmupCosineSchedule(total_steps=n_steps, warmup_steps=h["warmup_steps"],
                                    peak_lr=h["peak_lr"], min_lr=h["min_lr"])
    baseline, mixed = (make_model(profile, seed) for _ in range(2))
    initial_sha = state_digest(baseline)
    require(initial_sha == state_digest(mixed), "initial weights mismatch")
    require(all(a.data_ptr() != b.data_ptr() for a,b in zip(baseline.parameters(),mixed.parameters())),
            "paired arms must not share storage")
    # direct evidence that BF16 reaches the output of the new path; not just an outer autocast context.
    first = next(iter(loaders[0]))
    with torch.no_grad():
        z0 = baseline.forward_batch(first)
        z1 = mixed_packed_logits(mixed, first, PrecisionPolicy("bf16"))
    require(z0.dtype == torch.float32 and z1.dtype == torch.bfloat16,
            "mixed path did not produce BF16 logits")
    require(z0.shape == z1.shape, "logit shape mismatch")
    proof = {"fp32_logits_dtype":str(z0.dtype), "bf16_logits_dtype":str(z1.dtype),
             "shape":list(z0.shape), "same_initial_weights":True,
             "initial_logits_max_abs_difference":float((z0-z1.float()).abs().max()),
             "fp32_master_weight_dtype":str(next(mixed.parameters()).dtype)}
    require(proof["initial_logits_max_abs_difference"] > 0, "BF16 probe lacks numerical difference")
    arms = []
    for name, model in (("fp32",baseline), ("bf16",mixed)):
        opt = make_optimizer(model, cfg)
        engine = AccumulationEngine(model, opt, schedule, accumulation_steps=accum,
                                    max_grad_norm=cfg["max_grad_norm"], precision=PrecisionPolicy(name))
        arms.append((name, model, opt, engine))
    val_loader = make_loader(val, cfg)
    val_targets = sum(row.length for row in val.rows)
    train_targets = sum(row.length for row in train.rows)
    evaluations = [evaluate_both(arms, val_loader, val_targets, "before")]
    row_idx = {row_key(row):i for i,row in enumerate(train.rows)}
    require(len(row_idx) == len(train), "duplicate train row")
    records, history = [], []
    for epoch, loader in enumerate(loaders):
        full_indices, trace, epoch_rows = [], [], []
        for window in window_batches(loader, accum):
            t = micro_trace(window, row_idx)
            trace.extend(t)
            full_indices.extend(i for x in t for i in x["rows"])
            count = sum(x["targets"] for x in t)
            # the same batches pass in order for both arms; each window is one update.
            result = [engine.train_window(window) for _,_,_,engine in arms]
            a,b = result
            k = len(history)+1
            require(not a.skipped and not b.skipped and a.update == b.update == k,
                    "unexpected skipped update or mismatched counter")
            require(a.target_count == b.target_count == count and a.micro_batches == b.micro_batches == len(window),
                    "window target/micro count mismatch")
            require(a.lr == b.lr == schedule.lr_at(k), "LR mismatch")
            for (name,model,opt,engine),metric in zip(arms,result):
                require(metric.scale_before == metric.scale_after == 1., "BF16/FP32 arm unexpectedly scaled")
                require(metric.mean_nll == metric.sum_nll/count, "window NLL not target-weighted")
                check_grads(model, metric.clipped_grad_norm, cfg["max_grad_norm"])
                require(all(p.dtype == torch.float32 and p.grad.dtype == torch.float32
                            for p in model.parameters()), "master weights/grad dtype mismatch")
                require(all(s["exp_avg"].dtype == s["exp_avg_sq"].dtype == torch.float32
                            and s["step"] == k for s in opt.state.values()),
                        "moment dtype or step mismatch")
                require(engine.completed_updates == engine.attempted_windows == k, "window clock mismatch")
            delta = parameter_delta(baseline,mixed)
            row = {"seed":seed, "epoch":epoch, "update":k, "lr":a.lr,
                   "micro_batches":len(window), "tail":len(window)<accum,
                   "micro_batch_target_counts":";".join(str(x["targets"]) for x in t),
                   "target_count":count, "window_sha256":digest(t),
                   "paired_parameter_max_abs_difference":delta["max_abs"],
                   "paired_parameter_l2_difference":delta["l2"]}
            for (name,_,_,_), metric in zip(arms,result):
                for key in ("sum_nll","mean_nll","grad_norm","clipped_grad_norm","scale_before","scale_after"):
                    row[name+"_"+key] = getattr(metric,key)
            history.append(row)
            epoch_rows.append(row)
        require(Counter(full_indices)==Counter(range(len(train))), "epoch row coverage mismatch")
        total = sum(r["target_count"] for r in epoch_rows)
        require(total == train_targets, "epoch target coverage mismatch")
        summary = {"epoch":epoch, "micro_batches":len(trace), "updates":len(epoch_rows),
                   "targets_per_arm":total, "tail_micro_batches":epoch_rows[-1]["micro_batches"],
                   "tail_targets":epoch_rows[-1]["target_count"],
                   "order_sha256":digest(trace)}
        for name,_,_,_ in arms:
            summary[name] = {
                "online_mean_nll":math.fsum(r[name+"_sum_nll"] for r in epoch_rows)/total,
                "clipped_windows":sum(r[name+"_grad_norm"]>cfg["max_grad_norm"] for r in epoch_rows),
                "max_preclip_gradient_norm":max(r[name+"_grad_norm"] for r in epoch_rows),
                "max_postclip_gradient_norm":max(r[name+"_clipped_grad_norm"] for r in epoch_rows)}
        records.append(summary)
        evaluations.append(evaluate_both(arms,val_loader,val_targets,f"after_epoch_{epoch}"))
        print(f"PASS epoch {epoch} micro_batches={len(trace)} updates={len(epoch_rows)} "
              f"targets={total} fp32_val_nll={evaluations[-1]['fp32']['mean_nll']:.7f} "
              f"bf16_val_nll={evaluations[-1]['bf16']['mean_nll']:.7f}",flush=True)
    require(all(e.completed_updates == n_steps for _,_,_,e in arms), "step budget mismatch")
    require(all(state_digest(m) != initial_sha for _,m,_,_ in arms), "model unchanged")
    require(all(m.lm_head_weight is m.token_embedding.weight for _,m,_,_ in arms), "weight tie lost")
    return {"seed":seed,"steps_per_arm":n_steps, "micro_batches_per_arm":sum(len(l) for l in loaders),
            "targets_per_arm":sum(r["target_count"] for r in history),
            "parameter_count":sum(p.numel() for p in baseline.parameters()),
            "trainable_parameter_tensors":len(list(baseline.parameters())),
            "master_weights_gradients_moments_fp32":True,"weights_tied":True,
            "initial_state_sha256":initial_sha,"initial_state_bit_equal":True,
            "final_state_sha256":{name:state_digest(m) for name,m,_,_ in arms},
            "final_parameter_delta":parameter_delta(baseline,mixed),
            "final_state_bit_equal":state_digest(baseline)==state_digest(mixed),
            "bf16_active_logits_probe":proof, "epochs":records,"evaluations":evaluations,
            "lr_trace":[r["lr"] for r in history],"skipped_windows":0},history


def fp64_probe(cfg, profile, train):
    p = cfg["fp64_probe"]
    batches = list(islice(make_loader(train,cfg,p["seed"]),p["micro_batches"]))
    ns = [b.target_count for b in batches]
    require(len(set(ns))>1, "diagnostic needs unequal valid target counts")
    full = collate_packed_rows([r for b in batches for r in b.rows],
                              vocab_size=train.vocab_size, max_context=train.context_length, split="train")
    require(full.target_count == sum(ns), "combined batch target mismatch")
    # an independent reference: one batch with the same local targets, without re-chunking.
    reference, unclipped, clipped, wrong = [make_model(profile,p["seed"],torch.float64) for _ in range(4)]
    require(len({state_digest(m) for m in (reference,unclipped,clipped,wrong)})==1,
            "FP64 probe initial weights differ")
    h = cfg["optimizer"]
    schedule = WarmupCosineSchedule(total_steps=1,warmup_steps=0,peak_lr=h["peak_lr"],min_lr=h["min_lr"])
    lr = schedule.lr_at(1)
    ref_opt = make_optimizer(reference,cfg)
    ref_opt.param_groups[0]["lr"] = lr
    s,n = packed_batch_nll(reference,full)
    (s/n).backward()
    ref_grad_norm = norm(p.grad for p in reference.parameters())
    ref_raw = {name:x.grad.detach().clone() for name,x in reference.named_parameters()}
    opt_raw,opt_clip = make_optimizer(unclipped,cfg),make_optimizer(clipped,cfg)
    a = AccumulationEngine(unclipped,opt_raw,schedule,accumulation_steps=len(batches),
                           precision=PrecisionPolicy("fp64")).train_window(batches)
    b = AccumulationEngine(clipped,opt_clip,schedule,accumulation_steps=len(batches),
                           precision=PrecisionPolicy("fp64"),
                           max_grad_norm=p["max_grad_norm"]).train_window(batches)
    require(not a.skipped and not b.skipped and a.update==b.update==1 and a.target_count==b.target_count==n,
            "FP64 probe update/count mismatch")
    require(math.isclose(a.mean_nll,float(s.detach())/n,abs_tol=1e-11,rel_tol=1e-11),
            "full batch and accumulation NLL differ")
    require(math.isclose(a.grad_norm,ref_grad_norm,rel_tol=1e-10,abs_tol=1e-10),
            "unclipped full batch norm mismatch")
    raw_delta = []
    for name,param in unclipped.named_parameters():
        expected = ref_raw[name]
        torch.testing.assert_close(param.grad,expected,atol=p["gradient_atol"],rtol=p["gradient_rtol"])
        raw_delta.append(float((param.grad-expected).abs().max()))
    # the independent derivation of clipping; PyTorch AdamW is not needed for this check.
    require(ref_grad_norm>p["max_grad_norm"],"FP64 clipping threshold was not activated")
    coeff = p["max_grad_norm"]/ref_grad_norm
    with torch.no_grad():
        for param in reference.parameters():
            param.grad.mul_(coeff)
    clip_delta = []
    for param,q in zip(clipped.parameters(),reference.parameters()):
        torch.testing.assert_close(param.grad,q.grad,atol=p["gradient_atol"],rtol=p["gradient_rtol"])
        clip_delta.append(float((param.grad-q.grad).abs().max()))
    ref_opt.step()
    update_err, m1_err, m2_err = [],[],[]
    for param,q in zip(clipped.parameters(),reference.parameters()):
        torch.testing.assert_close(param,q,atol=p["parameter_atol"],rtol=p["parameter_rtol"])
        update_err.append(float((param.detach()-q.detach()).abs().max()))
        for key, errors in (("exp_avg",m1_err),("exp_avg_sq",m2_err)):
            x,y = opt_clip.state[param][key],ref_opt.state[q][key]
            torch.testing.assert_close(x,y,atol=p["gradient_atol"],rtol=p["gradient_rtol"])
            errors.append(float((x-y).abs().max()))
    # a common mistake: the mean of micro-batch losses without weighting by the number of targets.
    for batch in batches:
        sum_loss,valid = packed_batch_nll(wrong,batch)
        (sum_loss/valid/len(batches)).backward()
    wrong_error = max(float((param.grad-ref_raw[name]).abs().max())
                      for name,param in wrong.named_parameters())
    require(wrong_error>p["gradient_atol"],"incorrect mean-of-means example did not differ")
    return {"seed":p["seed"],"dtype":"torch.float64","micro_batch_shapes":[list(b.input_ids.shape) for b in batches],
            "micro_batch_targets":ns,"full_batch_shape":list(full.input_ids.shape),"target_count":n,
            "combined_mean_nll":float(s.detach())/n,"accumulated_mean_nll":a.mean_nll,
            "unclipped_grad_norm":a.grad_norm,"reference_grad_norm":ref_grad_norm,
            "clipped_grad_norm":b.clipped_grad_norm,"clip_coefficient":coeff,
            "unclipped_gradient_max_abs_error":max(raw_delta),
            "clipped_gradient_max_abs_error":max(clip_delta),
            "incorrect_equal_micro_mean_gradient_max_abs_error":wrong_error,
            "updated_parameter_max_abs_error":max(update_err),"moment1_max_abs_error":max(m1_err),
            "moment2_max_abs_error":max(m2_err),"status":"PASS"}


def overflow_probe(cfg, profile, train):
    p = cfg["overflow_probe"]
    batches = list(islice(make_loader(train,cfg,p["seed"]),2*p["micro_batches"]))
    windows = list(window_batches(batches,p["micro_batches"]))
    require(len(windows)==2,"overflow probe missing window")
    model = make_model(profile,p["seed"])
    reference = make_model(profile,p["seed"])
    h = cfg["optimizer"]
    schedule = WarmupCosineSchedule(total_steps=2,warmup_steps=1,peak_lr=h["peak_lr"],min_lr=h["min_lr"])
    opt = make_optimizer(model,cfg)
    ref_opt = make_optimizer(reference,cfg)
    scaler = LossScaler(init_scale=p["initial_scale"],growth_interval=p["growth_interval"],
                        growth_factor=p["growth_factor"],backoff_factor=p["backoff_factor"])
    engine = AccumulationEngine(model,opt,schedule,accumulation_steps=p["micro_batches"],
                                precision=PrecisionPolicy("fp32"),max_grad_norm=cfg["max_grad_norm"],
                                scaler=scaler)
    unscaled = AccumulationEngine(reference,ref_opt,schedule,accumulation_steps=p["micro_batches"],
                                  precision=PrecisionPolicy("fp32"),max_grad_norm=cfg["max_grad_norm"])
    warm = engine.train_window(windows[0])
    unscaled.train_window(windows[0])
    require(not warm.skipped and len(opt.state)==len(list(model.parameters())), "warmup state missing")
    before = state_digest(model,opt)
    prior_lr = opt.param_groups[0]["lr"]
    prior_scale = scaler.scale
    hook_calls = 0
    def inject(grad):
        nonlocal hook_calls
        hook_calls += 1
        return torch.full_like(grad, float("inf"))
    hook = next(model.parameters()).register_hook(inject)
    try:
        bad = engine.train_window(windows[1])
    finally:
        hook.remove()
    after = state_digest(model,opt)
    require(bad.skipped and bad.update is None and hook_calls>0, "injected overflow was not skipped")
    require(before==after and opt.param_groups[0]["lr"]==prior_lr,
            "failed attempt mutated weights/moments/LR")
    require(engine.completed_updates==1 and engine.attempted_windows==2, "failed attempt advanced update clock")
    require(all(param.grad is None for param in model.parameters()), "overflow gradients not cleared")
    require(scaler.scale==prior_scale*p["backoff_factor"], "scale did not back off")
    recovered = engine.train_window(windows[1])
    reference_recovered = unscaled.train_window(windows[1])
    require(not recovered.skipped and recovered.update==2 and recovered.lr==bad.lr==reference_recovered.lr,
            "retry did not use same next update/LR")
    require(engine.completed_updates==2 and engine.attempted_windows==3, "retry counters mismatch")
    require(state_digest(model,opt)!=before and scaler.scale==prior_scale, "retry did not update/grow scale")
    delta = parameter_delta(model,reference)
    require(delta["max_abs"]<=1e-6,"recovered scaled-FP32 diverges from plain FP32")
    return {"label":"Synthetic CPU FP32 scaling and injected gradient overflow; not CUDA/FP16",
            "seed":p["seed"],"hook_calls":hook_calls,"warmup":asdict(warm),
            "skipped":asdict(bad),"recovered":asdict(recovered),
            "state_sha256_before_skip":before,"state_sha256_after_skip":after,
            "weights_moments_lr_unchanged_on_skip":True,"grads_cleared":True,
            "completed_updates":engine.completed_updates,"attempted_windows":engine.attempted_windows,
            "recovered_vs_unscaled_parameter_delta":delta,
            "recovered_vs_unscaled_exact_state_match":state_digest(model,opt)==state_digest(reference,ref_opt),
            "status":"PASS"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest()==CONFIG_SHA256,"frozen CH20 config SHA-256 mismatch")
    cfg = json.loads(raw)
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_frozen_data(ROOT)
    ids = {split:{d.id for d in docs} for split,docs in data.splits.items()}
    groups = {split:{d.group_id for d in docs} for split,docs in data.splits.items()}
    for a,b in (("train","val"),("train","test"),("val","test")):
        require(not(ids[a]&ids[b] or groups[a]&groups[b]),"frozen split overlap")
    profile = load_model_config(ROOT/cfg["profile"],tokenizer_path=ROOT/"artifacts/tokenizer_ch02.json")
    batch = cfg["batching"]
    train,val = [build_packed_dataset(data,split,context_length=batch["context_length"],
                                    chunk_length=batch["chunk_length"],pack=batch["pack"])
                 for split in ("train","val")]
    paired,history = main_pair(cfg,profile,train,val)
    fp64 = fp64_probe(cfg,profile,train)
    print("PASS FP64 unequal micro-batches",fp64["micro_batch_targets"],
          f"raw grad delta={fp64['unclipped_gradient_max_abs_error']:.3g}",flush=True)
    overflow = overflow_probe(cfg,profile,train)
    print("PASS synthetic scaled CPU FP32 overflow: skipped=yes; same LR on retry; attempts=3 updates=2",flush=True)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    csv_path = args.output_dir/HISTORY
    with csv_path.open("w",encoding="utf-8",newline="") as sink:
        writer = csv.DictWriter(sink,fieldnames=list(history[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    report = {"chapter":20,"status":"PASS","config":cfg,"config_sha256":CONFIG_SHA256,
              "environment":{"python":sys.version.split()[0],"torch":torch.__version__,
                             "device":"cpu","threads":torch.get_num_threads(),
                             "inter_op_threads":torch.get_num_interop_threads(),"backend":"sdpa_math"},
              "frozen_data":{"contract_sha256":CONTRACT_SHA256,"artifact_hashes":dict(data.hashes),
                             "split_document_counts":{k:len(v) for k,v in ids.items()},
                             "split_id_sha256":{k:digest(sorted(v)) for k,v in ids.items()},
                             "disjoint_document_and_group_ids":True,
                             "train_rows":len(train),"val_rows":len(val),
                             "train_targets_per_epoch":sum(r.length for r in train.rows),
                             "val_targets_per_pass":sum(r.length for r in val.rows),
                             "test_model_evaluations":0,"test_policy":cfg["policies"]["test"]},
              "model":asdict(profile),"model_profile_sha256":sha256((ROOT/cfg["profile"]).read_bytes()).hexdigest(),
              "paired_precision":paired,"fp64_equivalence":fp64,"synthetic_overflow":overflow,
              "history":{"filename":HISTORY,"rows":len(history),"sha256":sha256(csv_path.read_bytes()).hexdigest()},
              "notes":["One row in CSV corresponds to one paired accumulation-window update, not a micro-batch.",
                       "Both arms evaluated in FP32 at identical points; no validation-driven selection.",
                       "The full batch FP64 diagnostic retains packed row/segment identities; it may exceed one microbatch budget.",
                       "CPU BF16 refers to active BF16 autocast of selected matmuls, retaining FP32 model/gradients/moments.",
                       "Loss scaling test emulates overflow with a hook on CPU FP32; no CUDA or actual FP16 experiment.",
                       "No test scoring, trained checkpoint, benchmark, or language-quality claim."]}
    out = args.output_dir/REPORT
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print(f"PASS deterministic CH20 report SHA-256={sha256(out.read_bytes()).hexdigest()}")
    print(f"PASS paired history rows={len(history)} SHA-256={report['history']['sha256']}")


if __name__ == "__main__":
    main()
