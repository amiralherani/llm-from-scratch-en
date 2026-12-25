"""CH17: repeatable check gates and separate CPU timing measurements, without a GPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch

from arabic_llm.efficient_attention import efficient_grouped_causal_attention
from arabic_llm.efficient_decoder import EfficientDecoderLM
from arabic_llm.gqa_attention import grouped_causal_scaled_dot_product_attention
from arabic_llm.modern_decoder import ModernDecoderLM
from arabic_llm.model_config import load_model_config
from arabic_llm.model_budget import parameter_counts
from arabic_llm.classical_training import masked_next_token_nll
from arabic_llm.tensor_batch import validate_batch
from arabic_llm.data_contract import load_frozen_data
from run_ch11 import make_batches

CONFIG = ROOT / "configs/tensor/ch17.json"
CONFIG_SHA256 = "22234c0039e778c6612d0dd203179283d0bde52359dfa7cb546df828713de9f0"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def check_config():
    if digest(CONFIG) != CONFIG_SHA256:
        raise ValueError("CH17 experiment config hash mismatch")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if cfg["device"] != "cpu" or cfg["torch_threads"] != 1:
        raise ValueError("this measured experiment is pinned to CPU single-thread")
    torch.set_num_threads(cfg["torch_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return cfg


def base_environment(cfg):
    return {"python": sys.version.split()[0], "torch": torch.__version__,
            "device": cfg["device"], "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def compare(ref, cand, tolerance):
    torch.testing.assert_close(cand, ref, **tolerance)
    if not torch.isfinite(ref).all() or not torch.isfinite(cand).all():
        raise RuntimeError("nonfinite comparison")
    d = (cand.detach().double() - ref.detach().double()).abs()
    return {"max_abs_error": float(d.max()), "shape": list(ref.shape),
            "dtype": str(ref.dtype), **tolerance, "allclose": True}


def mk_qkv(shape, length, dtype, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    b, hq, hkv, dh = (shape[k] for k in ("batch", "query_heads", "kv_heads", "head_dim"))
    dv = shape.get("value_dim", dh)
    q = torch.randn((b, hq, length, dh), generator=gen, dtype=dtype)
    k = torch.randn((b, hkv, length, dh), generator=gen, dtype=dtype)
    v = torch.randn((b, hkv, length, dv), generator=gen, dtype=dtype)
    upstream = torch.randn((b, hq, length, dv), generator=gen, dtype=dtype)
    upstream = upstream / math.sqrt(upstream.numel())
    return (q, k, v), upstream


def attention(qkv, backend, mask, cfg):
    # we go back to the CH14 implementation directly, not to a new path that might repeat the same mistake.
    if backend == "reference":
        return grouped_causal_scaled_dot_product_attention(*qkv, valid_mask=mask)[0]
    return efficient_grouped_causal_attention(*qkv, valid_mask=mask, backend=backend,
                                              block_size=cfg["block_size"])


def forward_and_grad(qkv, upstream, mask, backend, cfg):
    leaves = tuple(x.detach().clone().requires_grad_(True) for x in qkv)
    out = attention(leaves, backend, mask, cfg)
    if out.shape != upstream.shape or not torch.isfinite(out).all():
        raise RuntimeError("invalid attention shape or nonfinite output")
    gradients = torch.autograd.grad((out * upstream).sum(), leaves)
    if any(not torch.isfinite(g).all() for g in gradients):
        raise RuntimeError("nonfinite gradient")
    if mask is not None:
        if torch.count_nonzero(out.masked_select(~mask[:, None, :, None])):
            raise RuntimeError("nonzero masked query output")
        if any(torch.count_nonzero(g.masked_select(~mask[:, None, :, None])) for g in gradients):
            raise RuntimeError("nonzero masked q/k/v gradient")
    return out.detach(), tuple(g.detach() for g in gradients)


def parity_case(cfg, shape, length, dtype, mask=None):
    cfg = {**cfg, "block_size":shape.get("block_size",cfg["block_size"])}
    dtype_name = str(dtype).split(".")[-1]
    tolerance = cfg["attention_tolerances"][dtype_name]
    qkv, upstream = mk_qkv(shape, length, dtype, cfg["seed"] + length)
    ref, gref = forward_and_grad(qkv, upstream, mask, "reference", cfg)
    pivot = length // 2
    changed = tuple(x.clone() for x in qkv)
    changed[1][:, :, pivot:, :] += 9.0
    changed[2][:, :, pivot:, :] -= 5.0
    backends = {}
    for backend in cfg["backends"]:
        out, gradients = (ref, gref) if backend == "reference" else forward_and_grad(qkv, upstream, mask, backend, cfg)
        with torch.inference_mode():
            prefix = attention(changed, backend, mask, cfg)[:, :, :pivot]
        record = {"output": compare(ref, out, tolerance),
                  "gradients": {n: compare(g, h, tolerance) for n, g, h in zip(("q", "k", "v"), gref, gradients)},
                  "causal_prefix": compare(out[:, :, :pivot], prefix, tolerance),
                  "all_finite": True, "masked_rows_and_gradients_exact_zero": mask is not None}
        backends[backend] = record
    out_max = max(r["output"]["max_abs_error"] for r in backends.values())
    grad_max = max(g["max_abs_error"] for r in backends.values() for g in r["gradients"].values())
    print(f"PASS parity dtype={dtype_name} T={length} masked={mask is not None} max_output={out_max:.9g} max_gradient={grad_max:.9g}", flush=True)
    return {"input_shapes": {n: list(x.shape) for n, x in zip(("q", "k", "v"), qkv)},
            "dtype": dtype_name, "length": length, "block_size":cfg["block_size"], "mask": mask.tolist() if mask is not None else None,
            "max_output_error": out_max, "max_gradient_error": grad_max, "backends": backends}


def analytical_budget(cfg):
    shape = cfg["attention_shape"]
    b, hq, hkv, dh = (shape[k] for k in ("batch", "query_heads", "kv_heads", "head_dim"))
    block = cfg["block_size"]
    records = []
    for t in cfg["lengths"]:
        dense = b * hq * t * t
        online = b * hq * min(t, block) ** 2
        # the budget of one score tensor, not the sum of all the live matrices.
        records.append({"length": t, "dense_score_elements": dense,
                        "dense_score_mib_fp32": dense * 4 / 2**20,
                        "online_largest_score_tile_elements_upper_bound": online,
                        "online_score_tile_mib_fp32_upper_bound": online * 4 / 2**20,
                        "dense_to_tile_element_ratio": dense / online,
                        "gqa_original_kv_elements": 2*b*hkv*t*dh,
                        "sdpa_repeated_kv_elements": 2*b*hq*t*dh,
                        "sdpa_repeated_kv_extra_elements_vs_compact": 2*b*(hq-hkv)*t*dh})
    return {"policy": "Analytic logical score tensor / largest tile only. Not allocator peak, not RSS or CUDA memory. Online autograd may retain tensors from many tiles; no linear-memory training claim. Repeated KV counts logical elements, not allocation peak. SDPA scores internal and not inferred unless backend measured.",
            "dtype": "float32", "records": records}


def profile_sdpa(cfg):
    # the observed implementation evidence from PyTorch's operation names, not from the name of the auto option.
    qkv, _ = mk_qkv(cfg["attention_shape"], 128, torch.float32, cfg["seed"])
    mask = torch.ones((1, 128), dtype=torch.bool)
    mask[:, 91:] = False
    records = {}
    for label, m in (("causal_no_padding", None), ("causal_padding", mask)):
        records[label] = {}
        for backend in ("sdpa_math", "sdpa_auto"):
            with torch.inference_mode():
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    attention(qkv, backend, m, cfg)
            names = sorted({e.key for e in prof.key_averages()
                            if "scaled_dot_product" in e.key or "flash_attention" in e.key or "efficient_attention" in e.key})
            if not any("scaled_dot_product" in n for n in names):
                raise RuntimeError("profiler did not capture the SDPA API")
            records[label][backend] = names
            print(f"PASS profiler {label} {backend}: {', '.join(names)}", flush=True)
    return {"scope": "Observed aten operator names in CPU-only inference at T=128 and dtype=float32. A name containing flash_attention_for_cpu is a CPU operator, not a GPU FlashAttention benchmark. Operator selection can vary with masks, dtype, layout, torch version and device.",
            "records": records}


def parameter_comparisons(refs, candidates, tolerance):
    if refs.keys() != candidates.keys():
        raise RuntimeError("parameter keys mismatch")
    records = {name: compare(refs[name], candidates[name], tolerance) for name in refs}
    return {"max_abs_error": max(r["max_abs_error"] for r in records.values()), "tensors": records}


def real_batch_probe(cfg):
    data = load_frozen_data(ROOT)
    if data.hashes["artifacts/tokenizer_ch02.json"] != cfg["tokenizer_sha256"]:
        raise RuntimeError("tokenizer bytes changed")
    path = ROOT / cfg["model_profile"]
    if digest(path) != cfg["model_profile_sha256"]:
        raise RuntimeError("model config bytes changed")
    model_cfg = load_model_config(path, tokenizer_path=ROOT/"artifacts/tokenizer_ch02.json")
    # the first frozen training batch only. No tokenizing or evaluation of Test or Val.
    texts = [doc.text for doc in data.splits["train"][:cfg["model_batch_size"]]]
    encoded = [data.tokenizer.encode(text) for text in texts]
    batch = next(make_batches(encoded, vocab_size=model_cfg.vocab_size,
                              batch_size=cfg["model_batch_size"], max_context=model_cfg.context_length))
    validate_batch(batch, max_context=model_cfg.context_length)
    count = int(batch.valid_mask.sum())
    if list(batch.input_ids.shape) != [4, 108] or count != 403:
        raise RuntimeError("real frozen batch shape changed")
    dtype = getattr(torch, cfg["model_dtype"])
    tol = cfg["model_tolerance"]
    settings = {"seed": cfg["seed"], "dtype": dtype, "device": "cpu"}
    baseline = ModernDecoderLM(model_cfg, **settings)
    initial = {name: p.detach().clone() for name, p in baseline.state_dict().items()}
    expected = parameter_counts(model_cfg)["total"]
    opt_cfg = cfg["optimizer"]

    def model_step(model):
        count_observed = sum(p.numel() for p in model.parameters())
        if count_observed != expected or not model.config.tie_embeddings or model.lm_head_weight is not model.token_embedding.weight:
            raise RuntimeError("parameter count or tie contract violation")
        state = model.state_dict()
        if state.keys() != initial.keys() or any(not torch.equal(state[n],ref) for n,ref in initial.items()):
            raise RuntimeError("CH16 state_dict values/keys changed")
        params = dict(model.named_parameters())
        if len({id(p) for p in params.values()}) != len(params):
            raise RuntimeError("duplicate registered parameter")
        opt = torch.optim.AdamW(params.values(), lr=opt_cfg["learning_rate"], betas=tuple(opt_cfg["betas"]),
                                eps=opt_cfg["eps"], weight_decay=opt_cfg["weight_decay"], foreach=False, fused=False)
        logits = model(batch.input_ids, valid_mask=batch.valid_mask)
        if list(logits.shape) != [4,108,768] or torch.count_nonzero(logits[~batch.valid_mask]):
            raise RuntimeError("invalid model output shape or masked logits")
        nll_sum, n = masked_next_token_nll(logits, batch.labels)
        if n != count:
            raise RuntimeError("target denominator mismatch")
        loss = nll_sum / n
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params.values()):
            raise RuntimeError("missing/nonfinite model gradients")
        # we save the gradients before the update for an audit independent of the optimizer's state.
        grads = {n: p.grad.detach().clone() for n,p in params.items()}
        opt.step()
        weights = {n:p.detach().clone() for n,p in params.items()}
        changed = sum(int(torch.count_nonzero(weights[n] != initial[n])) for n in weights)
        if not changed or len(opt.state) != len(params) or model.lm_head_weight is not model.token_embedding.weight:
            raise RuntimeError("update or tying failed")
        occurrences = sum(p is model.lm_head_weight for group in opt.param_groups for p in group["params"])
        if occurrences != 1 or any(opt.state[p]["step"].item() != 1 for p in params.values()):
            raise RuntimeError("optimizer step count or weight tie duplicated")
        first_moment = {n: opt.state[p]["exp_avg"].detach().clone() for n,p in params.items()}
        second_moment = {n: opt.state[p]["exp_avg_sq"].detach().clone() for n,p in params.items()}
        with torch.no_grad():
            after = model(batch.input_ids, valid_mask=batch.valid_mask)
        return {"logits": logits.detach(), "loss": loss.detach(), "grads": grads, "weights": weights,
                "first_moment": first_moment, "second_moment": second_moment, "post_logits": after,
                "state_count": len(opt.state), "changed_elements": changed,
                "shared_occurrences": occurrences}

    ref = model_step(baseline)
    records = {}
    for backend in cfg["backends"]:
        candidate = EfficientDecoderLM(model_cfg, backend=backend,
                                      block_size=cfg["block_size"], **settings)
        out = model_step(candidate)
        records[backend] = {"initial_weights_bit_identical": True, "parameter_count": expected,
                            "initial_logits": compare(ref["logits"], out["logits"], tol),
                            "initial_nll": float(out["loss"]), "loss": compare(ref["loss"],out["loss"],tol),
                            "gradients":parameter_comparisons(ref["grads"],out["grads"],tol),
                            "updated_weights":parameter_comparisons(ref["weights"],out["weights"],tol),
                            "first_moment":parameter_comparisons(ref["first_moment"],out["first_moment"],tol),
                            "second_moment":parameter_comparisons(ref["second_moment"],out["second_moment"],tol),
                            "post_update_logits":compare(ref["post_logits"],out["post_logits"],tol),
                            "optimizer_states": out["state_count"], "changed_parameter_elements": out["changed_elements"],
                            "tied_parameter_optimizer_occurrences": out["shared_occurrences"], "steps": 1}
        r = records[backend]
        print(f"PASS CH16 parity {backend} logits={r['initial_logits']['max_abs_error']:.9g} grads={r['gradients']['max_abs_error']:.9g} updated={r['updated_weights']['max_abs_error']:.9g}", flush=True)
    return {"batch_shape": list(batch.input_ids.shape), "logits_shape": list(ref["logits"].shape),
            "valid_targets": count, "pad_targets": int((~batch.valid_mask).sum()), "dtype": str(dtype),
            "reference": "ModernDecoderLM CH16 instantiated independently from frozen ModelConfig",
            "reference_nll": float(ref["loss"]), "parameter_count": expected,
            "state_dict_keys": sorted(initial), "state_dict_tensors": len(initial), "data_hashes": dict(data.hashes),
            "policy": "Five isolated fresh instances (original CH16 + four integrated CH17 modes), one AdamW step each, no clipping or saved checkpoint; diagnostic not training run.",
            "backends": records}


def reference_context_probe(cfg):
    # a test of the CH16 reference model at its full context size, without training or synthetic tokens posing as text.
    probe = cfg["reference_full_context_probe"]
    path = ROOT / probe["profile"]
    if digest(path) != probe["sha256"]:
        raise RuntimeError("reference_frozen config bytes changed")
    profile = load_model_config(path, tokenizer_path=ROOT/"artifacts/tokenizer_ch02.json")
    dtype = getattr(torch,probe["dtype"])
    if profile.context_length != probe["length"]:
        raise RuntimeError("reference context changed")
    reference = ModernDecoderLM(profile, seed=cfg["seed"],dtype=dtype,device="cpu")
    optimized = EfficientDecoderLM(profile, seed=cfg["seed"],dtype=dtype,device="cpu",
                                   backend=probe["backend"],block_size=cfg["block_size"])
    original, new = reference.state_dict(),optimized.state_dict()
    if original.keys()!=new.keys() or not all(torch.equal(original[n],new[n]) for n in original):
        raise RuntimeError("reference profile weight mismatch")
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    ids = torch.randint(0,profile.vocab_size,(1,profile.context_length),generator=gen)
    ids[ids==reference.pad_id] = 0
    with torch.inference_mode():
        outref, outnew = reference(ids), optimized(ids)
    if list(outref.shape) != [1,1024,768]:
        raise RuntimeError("reference profile output shape mismatch")
    result=compare(outref,outnew,probe["tolerance"])
    count=sum(p.numel() for p in optimized.parameters())
    if count != probe["expected_parameters"] or optimized.lm_head_weight is not optimized.token_embedding.weight:
        raise RuntimeError("reference profile parameter count changed")
    print(f"PASS Reference Frozen full-context T=1024 SDPA auto logits max={result['max_abs_error']:.9g}",flush=True)
    return {"input_shape":list(ids.shape),"logits_shape":list(outref.shape),"parameter_count":count,
            "initial_weights_bit_identical":True,"backend":"sdpa_auto","logits":result,
            "policy":"Full-context synthetic valid token IDs, CPU FP32 inference, no optimizer, no checkpoint, no language-quality claim."}


def correctness(cfg):
    cases = [parity_case(cfg, cfg["attention_shape"], t, torch.float32) for t in cfg["lengths"]]
    probe = cfg["masked_probe_shape"]
    t = probe["length"]
    # the second row is fully masked, and the first has a gap and padding at its start and end.
    mask = torch.ones((probe["batch"],t),dtype=torch.bool)
    mask[0,0] = False
    mask[0,7:9] = False
    mask[0,25:] = False
    mask[1,:] = False
    for dtype in (torch.float32,torch.float64):
        cases.append(parity_case(cfg,probe,t,dtype,mask))
    return {"format":"arabic_llm.ch17_report", "version":1,"status":"PASS",
            "config":cfg,"config_sha256":CONFIG_SHA256,"environment":base_environment(cfg),
            "attention_parity":cases,"logical_memory_budget":analytical_budget(cfg),
            "profiler":profile_sdpa(cfg),"model_probe":real_batch_probe(cfg),
            "reference_full_context_probe":reference_context_probe(cfg),
            "disclaimer":"Measured runtime is separate (ch17_timing.json / ch17_timing.csv). Exact correctness replay is scoped to the tested environment and does not promise cross-device bitwise equality."}


def benchmark(cfg):
    settings = cfg["benchmark"]
    rng = random.Random(settings["order_seed"])
    methods = cfg["backends"]
    raw, rows, schedules = [], [], []
    for t in cfg["lengths"]:
        qkv, _ = mk_qkv(cfg["attention_shape"],t,torch.float32,cfg["seed"]+t)
        durations = {m: [] for m in methods}
        with torch.inference_mode():
            for round_index in range(settings["warmups_per_method"]):
                order = methods.copy()
                rng.shuffle(order)
                for method in order:
                    attention(qkv, method, None, cfg)
            for round_index in range(settings["repeats_per_method"]):
                order = methods.copy()
                rng.shuffle(order)
                schedules.append({"length":t,"round":round_index,"order":order})
                for method in order:
                    start = time.perf_counter_ns()
                    result = attention(qkv, method, None, cfg)
                    elapsed = time.perf_counter_ns()-start
                    del result
                    if elapsed <= 0:
                        raise RuntimeError("invalid timer duration")
                    durations[method].append(elapsed / 1e6)
                    raw.append({"length":t,"round":round_index,"backend":method,"ms":elapsed / 1e6})
        ref = statistics.median(durations["reference"])
        for method in methods:
            xs = durations[method]
            median = statistics.median(xs)
            quartiles = statistics.quantiles(xs,n=4,method="inclusive")
            row = {"length": t, "backend": method, "samples":len(xs), "median_ms":median,
                   "min_ms": min(xs), "max_ms": max(xs), "q1_ms":quartiles[0], "q3_ms":quartiles[2],
                   "speedup_vs_reference_median":ref / median}
            rows.append(row)
            print(f"TIMING T={t} {method} median={median:.6f} ms (n={len(xs)}) min={min(xs):.6f} max={max(xs):.6f}",flush=True)
    cpu = "unavailable"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":",1)[1].strip()
                break
    environment = {**base_environment(cfg), "platform":platform.platform(), "machine":platform.machine(),
                   "cpu_model":cpu, "logical_cpu_count":os.cpu_count(),
                   "timer":"time.perf_counter_ns", "clock_resolution_sec":time.get_clock_info("perf_counter").resolution,
                   "affinity_logical_cpu_count":len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None}
    return {"format":"arabic_llm.ch17_timing","version":1,"config_sha256":CONFIG_SHA256,
            "environment":environment,"protocol":settings,"shape":cfg["attention_shape"],
            "dtype":"float32", "block_size":cfg["block_size"], "mask":None,
            "records":rows,"samples_ms":raw,"timed_schedule":schedules,
            "interpretation":"One CPU process, no isolation or pinning requested. Includes public functions and their validation/allocations, no projections, no backward or training. Not a pure GPU kernel benchmark. Timing naturally varies and is excluded from exact replay; speedup is descriptive, not asserted."}


def run(output_dir, *, skip_timing=False,timing_only=False):
    cfg=check_config()
    output_dir.mkdir(parents=True,exist_ok=True)
    if not timing_only:
        dump_json(output_dir/"ch17_report.json",correctness(cfg))
        print("PASS deterministic CH17 correctness gates",flush=True)
    if not skip_timing:
        observed=benchmark(cfg)
        dump_json(output_dir/"ch17_timing.json",observed)
        with (output_dir/"ch17_timing.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(observed["records"][0].keys()),lineterminator="\n")
            writer.writeheader()
            writer.writerows(observed["records"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--skip-timing",action="store_true",help="deterministic correctness only")
    modes.add_argument("--timing-only",action="store_true",help="fresh non-deterministic latency sample only")
    args=parser.parse_args()
    run(args.output_dir,skip_timing=args.skip_timing,timing_only=args.timing_only)
