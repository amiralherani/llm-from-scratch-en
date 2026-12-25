"""CH08: a deterministic experiment for causal multi-head attention on CPU."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.nn import functional as F

from arabic_llm.causal_attention import CausalMultiHeadAttention, causal_scaled_dot_product_attention
from arabic_llm.data_contract import CONTRACT_SHA256, iter_document_batches, load_frozen_data
from arabic_llm.embedding import TokenEmbedding
from arabic_llm.normalization import LayerNorm
from arabic_llm.tensor_batch import validate_batch
from arabic_llm.attention import scaled_dot_product_attention

CONFIG = ROOT / "configs/tensor/ch08.json"
CONFIG_SHA256 = "3305d93c778323806b07579efaea824deb8563b1e2fbe0322db603e1baab09ca"


def compare(actual: torch.Tensor, reference: torch.Tensor, *, atol: float, rtol: float) -> dict:
    """We check the closeness and record the largest real differences in FP64."""
    if not torch.isfinite(actual).all().item() or not torch.isfinite(reference).all().item():
        raise RuntimeError("nonfinite comparison")
    torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
    a, r = actual.detach().double(), reference.detach().double()
    err = (a-r).abs()
    return {"shape": list(a.shape), "dtype": str(actual.dtype).removeprefix("torch."),
            "max_abs_error": err.max().item(), "max_reference_abs": r.abs().max().item(),
            "max_error_over_tolerance": (err/(atol+rtol*r.abs())).max().item(),
            "atol": atol, "rtol": rtol, "allclose": True}


def max_change(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.detach().double()-b.detach().double()).abs().max().item()


def allowed_pairs(valid: torch.Tensor) -> torch.Tensor:
    """The row is the query and the column the key. Validity covers both positions and the present."""
    t = valid.shape[1]
    index = torch.arange(t, device=valid.device)
    causal = index[:, None] >= index[None, :]
    return causal[None, None] & valid[:, None, :, None] & valid[:, None, None, :]


def reference_attention(q, k, v, valid):
    """The reference SDPA; we avoid empty mask rows, then zero their output exactly."""
    if valid is None:
        valid = torch.ones((q.shape[0], q.shape[2]), dtype=torch.bool, device=q.device)
    allowed = allowed_pairs(valid)
    # a temporary synthetic key for the empty row prevents softmax(-inf...-inf).
    # this key contributes nothing to the final output or its gradients.
    safe = allowed.clone()
    safe[..., 0] |= ~valid[:, None, :]
    context = F.scaled_dot_product_attention(q, k, v, attn_mask=safe,
                                            dropout_p=0.0, is_causal=False)
    context = context.masked_fill(~valid[:, None, :, None], 0)
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    weights = torch.softmax(scores.masked_fill(~safe, float("-inf")), dim=-1)
    weights = weights.masked_fill(~allowed, 0)
    return context, weights


def hand_example() -> dict:
    """Right values with zero keys and queries: the mean of the past and the present."""
    q = torch.zeros((1, 2, 3, 1), dtype=torch.float64)
    k = q.clone()
    v = torch.tensor([[[[2.], [4.], [6.]], [[-2.], [6.], [8.]]]], dtype=q.dtype)
    expected_w = torch.tensor([[[[1., 0., 0.], [.5, .5, 0.], [1/3, 1/3, 1/3]]]],
                              dtype=q.dtype).expand(1, 2, 3, 3)
    expected_c = torch.tensor([[[[2.], [3.], [4.]], [[-2.], [2.], [4.]]]], dtype=q.dtype)
    got, weights = causal_scaled_dot_product_attention(q, k, v)
    checks = {"context": compare(got, expected_c, atol=1e-12, rtol=1e-12),
              "weights": compare(weights, expected_w, atol=1e-12, rtol=1e-12)}
    print("PASS hand example (causal prefix averages, two heads)")
    return {"expected_weights": expected_w.tolist(), "actual_weights": weights.tolist(),
            "expected_context": expected_c.tolist(), "actual_context": got.tolist(), "checks": checks}


def split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    b, t, d = x.shape
    return x.reshape(b, t, heads, d//heads).transpose(1, 2)


def invariants(context, weights, valid):
    b, h, t, _ = weights.shape
    if valid is None:
        valid = torch.ones((b, t), dtype=torch.bool)
    allowed = allowed_pairs(valid).expand_as(weights)
    upper = torch.ones(t, t, dtype=torch.bool).triu(diagonal=1)
    pad_q = (~valid[:, None, :, None]).expand_as(weights)
    pad_k = (~valid[:, None, None, :]).expand_as(weights)
    result = {
        "forbidden_nonzero_count": int(torch.count_nonzero(weights[~allowed])),
        "upper_triangle_nonzero_count": int(torch.count_nonzero(weights[..., upper])),
        "pad_query_nonzero_count": int(torch.count_nonzero(weights[pad_q])),
        "pad_key_nonzero_count": int(torch.count_nonzero(weights[pad_k])),
        "all_padding_items": int((~valid.any(-1)).sum()),
    }
    if context.ndim == 4:
        result["pad_context_nonzero_count"] = int(torch.count_nonzero(
            context.masked_select((~valid[:, None, :, None]).expand_as(context))))
    else:
        result["pad_context_nonzero_count"] = int(torch.count_nonzero(context[~valid]))
    if any(v for k,v in result.items() if k.endswith("nonzero_count")):
        raise RuntimeError(f"causal or padding invariant failed: {result}")
    return result


def parity_probe(cfg: dict) -> dict:
    gen = torch.Generator().manual_seed(cfg["seed"]+17)
    raw = [torch.randn(cfg["parity_shapes"][key], generator=gen, dtype=torch.float64)
           for key in ("q", "k", "v")]
    # the mask mixes left, inner and right padding, and an item with no valid token.
    mask = torch.tensor([[False, True, False, True, True], [True, True, False, False, False],
                         [False, False, False, False, False]])
    upstream = torch.randn(raw[2].shape, generator=gen, dtype=torch.float64)
    results = {}
    for dtype_name in ("float64", "float32"):
        dtype = getattr(torch, dtype_name)
        tol = cfg["parity_tolerances"][dtype_name]
        for mode, valid in (("unmasked", None), ("masked", mask)):
            q,k,v = [r.to(dtype).detach().clone().requires_grad_() for r in raw]
            rq,rk,rv = [r.detach().clone().requires_grad_() for r in (q,k,v)]
            actual, weights = causal_scaled_dot_product_attention(q,k,v,valid_mask=valid)
            expected, ref_weights = reference_attention(rq,rk,rv,valid)
            ag = torch.autograd.grad(actual, (q,k,v), grad_outputs=upstream.to(dtype))
            rg = torch.autograd.grad(expected, (rq,rk,rv), grad_outputs=upstream.to(dtype))
            checks = {"context": compare(actual,expected,**tol),
                      "weights": compare(weights,ref_weights,**tol)}
            for label,a,r in zip(("q_grad","k_grad","v_grad"),ag,rg):
                checks[label] = compare(a,r,**tol)
                if not torch.count_nonzero(a).item():
                    raise RuntimeError(f"unexpected zero gradients: {label}")
            mask_checks = invariants(actual,weights,valid)
            if valid is not None:
                for label, a in zip(("q_grad","k_grad","v_grad"),ag):
                    z = int(torch.count_nonzero(a.masked_select((~valid[:,None,:,None]).expand_as(a))))
                    if z:
                        raise RuntimeError(f"masked {label} not zero")
                    mask_checks["padded_"+label+"_nonzero_count"] = z
            print(f"PASS SDPA {dtype_name}/{mode}: output={checks['context']['max_abs_error']:.9g}")
            results[f"{dtype_name}_{mode}"] = {"status":"PASS", "checks":checks,
                                               "mask_checks":mask_checks}
    return results


def full_mha_parity(cfg: dict) -> dict:
    gen = torch.Generator().manual_seed(cfg["seed"]+23)
    raw = torch.randn(cfg["mha_parity_shape"], generator=gen, dtype=torch.float64)
    dy = torch.randn(raw.shape, generator=gen, dtype=torch.float64)
    mask = torch.tensor([[False, True, False,True,True],[True,True,True,False,False],
                         [False,False,False,False,False]])
    heads = cfg["mha_parity_heads"]
    d = raw.shape[-1]
    results = {}
    for dtype_name in ("float64","float32"):
        dtype = getattr(torch,dtype_name)
        tol = cfg["parity_tolerances"][dtype_name]
        for mode,valid in (("unmasked",None),("masked",mask)):
            model = CausalMultiHeadAttention(d, heads, seed=cfg["seed"], dtype=dtype)
            x = raw.to(dtype).detach().clone().requires_grad_()
            xr = x.detach().clone().requires_grad_()
            parameters = dict(model.named_parameters())
            ref = {name:p.detach().clone().requires_grad_() for name,p in parameters.items()}
            y,w = model(x,valid_mask=valid)
            # a reference independent of the CH07 projections: F.linear, then SDPA.
            q,k,v = (split_heads(F.linear(xr,ref["qkv."+name+"_weight"]),heads)
                     for name in ("q","k","v"))
            c,rw = reference_attention(q,k,v,valid)
            yr = F.linear(c.transpose(1,2).reshape(*raw.shape),ref["out_weight"])
            ag = torch.autograd.grad(y,(x,*parameters.values()),grad_outputs=dy.to(dtype))
            rg = torch.autograd.grad(yr,(xr,*ref.values()),grad_outputs=dy.to(dtype))
            checks = {"output":compare(y,yr,**tol),"weights":compare(w,rw,**tol)}
            for label,a,r in zip(("input",*parameters),ag,rg):
                checks[label+"_grad"] = compare(a,r,**tol)
            mask_checks = invariants(y,w,valid)
            if valid is not None:
                mask_checks["pad_input_grad_nonzero_count"] = int(torch.count_nonzero(ag[0][~valid]))
                if mask_checks["pad_input_grad_nonzero_count"]:
                    raise RuntimeError("nonzero padded input gradient")
            results[f"{dtype_name}_{mode}"] = {"status":"PASS","checks":checks,
                                               "mask_checks":mask_checks}
            print(f"PASS MHA {dtype_name}/{mode}: output={checks['output']['max_abs_error']:.9g}")
    return results


def train_probe(cfg: dict) -> tuple[dict, dict]:
    data = load_frozen_data(ROOT)
    if CONTRACT_SHA256 != cfg["data_contract_sha256"] or (
        data.hashes["artifacts/tokenizer_ch02.json"] != cfg["tokenizer_sha256"] or
        data.hashes["data/ch02/prepared/train.jsonl"] != cfg["train_split_sha256"] or
        data.tokenizer.vocab_size != cfg["actual_vocab_size"]):
        raise RuntimeError("unexpected frozen data provenance")
    batch = next(iter_document_batches(data.tokenizer,data.splits["train"],
                                      batch_size=cfg["batch_size"],max_context=cfg["max_context"]))
    validate_batch(batch,max_context=cfg["max_context"])
    valid = batch.valid_mask
    d,h = cfg["embedding_dim"],cfg["num_heads"]
    emb = TokenEmbedding(cfg["actual_vocab_size"],d,pad_id=data.tokenizer.PAD_ID,
                         seed=cfg["seed"],init_std=cfg["embedding_init_std"])
    norm = LayerNorm(d,eps=cfg["eps"],dtype=torch.float32,device="cpu")
    model = CausalMultiHeadAttention(d,h,seed=cfg["seed"])
    x = emb(batch.input_ids)
    normalized = norm(x)
    out,weights = model(normalized,valid_mask=valid)
    q,k,v = model.qkv(normalized)
    heads = [split_heads(z,h) for z in (q,k,v)]
    raw_context,raw_weights = causal_scaled_dot_product_attention(*heads,valid_mask=valid)
    shapes = {"ids":list(batch.input_ids.shape),"embedding":list(x.shape),
              "normalized":list(normalized.shape),"qkv_projected":list(q.shape),
              "q_heads":list(heads[0].shape),"k_heads":list(heads[1].shape),
              "v_heads":list(heads[2].shape),"context_heads":list(raw_context.shape),
              "weights":list(weights.shape),"output":list(out.shape)}
    expected = {"ids":[4,108],"embedding":[4,108,64],"normalized":[4,108,64],
                "qkv_projected":[4,108,64],"q_heads":[4,4,108,16],"k_heads":[4,4,108,16],
                "v_heads":[4,4,108,16],"context_heads":[4,4,108,16],
                "weights":[4,4,108,108],"output":[4,108,64]}
    valid_count,pad_count = int(valid.sum()),int((~valid).sum())
    if shapes != expected or (valid_count,pad_count)!=(403,29):
        raise RuntimeError(f"unexpected actual shapes or counts: {shapes}")
    tol = cfg["real_probe_tolerances"]
    padding = invariants(out,weights,valid)
    sums = weights.sum(-1)
    padding["row_sum_check"] = compare(sums,valid[:,None,:].expand_as(sums).to(sums.dtype),**tol)
    # changing the padding representations after normalization: the output and the weights stay unchanged.
    with torch.no_grad():
        bad = normalized.detach().clone()
        bad[~valid] += torch.arange(1,d+1,dtype=bad.dtype)
        bad_out,bad_weights = model(bad,valid_mask=valid)
        padding["perturbation_output"] = compare(bad_out,out,**tol)
        padding["perturbation_weights"] = compare(bad_weights,weights,**tol)
        future = cfg["prefix_probe_future_index"]
        if not valid[0,:future+1].all().item():
            raise RuntimeError("future perturbation requires valid prefix")
        changed = batch.input_ids.clone()
        old_id = int(changed[0,future])
        changed[0,future] = 0 if old_id != 0 else 1
        changed_norm = norm(emb(changed))
        altered,altered_weights = model(changed_norm,valid_mask=valid)
        prefix_output_error = max_change(out[0,:future],altered[0,:future])
        prefix_weights_error = max_change(weights[0,:,:future,:],altered_weights[0,:,:future,:])
        target_change = max_change(out[0,future],altered[0,future])
        if prefix_output_error != 0 or prefix_weights_error != 0 or target_change <= tol["atol"]:
            raise RuntimeError("failed exact future isolation or perturbation ineffective")
        # the same model with the later tokens removed: the multiplication kernel may differ with the shape.
        truncated,truncated_w = model(normalized[:,:future],valid_mask=valid[:,:future])
        truncation = {"output":compare(truncated,out[:,:future],**tol),
                      "weights":compare(truncated_w,weights[:,:,:future,:future],**tol)}
        # the same projections and first head, but without causality, to show why the mask is needed.
        q2,k2,v2 = model.qkv(changed_norm)
        nc,ncw = scaled_dot_product_attention(heads[0][:,0],heads[1][:,0],heads[2][:,0],
                                              key_valid_mask=valid,query_valid_mask=valid)
        hh2=[split_heads(z,h) for z in (q2,k2,v2)]
        nc2,ncw2=scaled_dot_product_attention(hh2[0][:,0],hh2[1][:,0],hh2[2][:,0],
                                              key_valid_mask=valid,query_valid_mask=valid)
        nc_change=max_change(nc[0,:future],nc2[0,:future])
        if nc_change <= tol["atol"]:
            raise RuntimeError("noncausal contrast did not respond")
    # a jacobian-vector product on the first position only: no gradient for future positions.
    first_grad = torch.autograd.grad(out[0,0].sum(),normalized,retain_graph=True)[0]
    if torch.count_nonzero(first_grad[0,1:]) or torch.count_nonzero(first_grad[1:]):
        raise RuntimeError("future or other-example gradient leakage")
    if not torch.isfinite(first_grad).all() or torch.count_nonzero(first_grad[0,0])==0:
        raise RuntimeError("invalid first-position gradient")
    gen = torch.Generator().manual_seed(cfg["seed"]+1)
    dy = torch.randn(out.shape,generator=gen,dtype=out.dtype)
    leaves = (("normalized",normalized),("embedding.weight",emb.weight),
              ("layernorm.weight",norm.weight),("layernorm.bias",norm.bias))
    leaves += tuple(("attention."+k,p) for k,p in model.named_parameters())
    grads = torch.autograd.grad(out,tuple(p for _,p in leaves),grad_outputs=dy)
    summaries = {}
    for (name,_),g in zip(leaves,grads):
        if not torch.isfinite(g).all().item() or not torch.count_nonzero(g).item():
            raise RuntimeError(f"invalid whole-batch gradient for {name}")
        summaries[name] = {"shape":list(g.shape),"all_finite":True,"max_abs":g.abs().max().item()}
    padding["pad_normalized_gradient_nonzero_count"]=int(torch.count_nonzero(grads[0][~valid]))
    padding["pad_embedding_row_gradient_nonzero_count"]=int(torch.count_nonzero(grads[1][data.tokenizer.PAD_ID]))
    if padding["pad_normalized_gradient_nonzero_count"] or padding["pad_embedding_row_gradient_nonzero_count"]:
        raise RuntimeError("padding gradient leakage")
    params = {name:list(p.shape) for name,p in model.named_parameters()}
    count = sum(p.numel() for p in model.parameters())
    if count!=4*d*d:
        raise RuntimeError("unexpected MHA parameter count")
    weight_bytes=weights.numel()*weights.element_size()
    report = {"shapes":shapes,"valid_rows":valid_count,"padded_rows":pad_count,
              "lengths":batch.lengths.tolist(),"head_dim":d//h,
              "parameter_shapes":params,"trainable_parameters_mha":count,
              "allowed_query_key_pairs_per_head":int(allowed_pairs(valid).sum()),
              "allowed_query_key_pairs_all_heads":int(allowed_pairs(valid).sum())*h,
              "padding_and_causality":padding,
              "future_token_probe":{"example":0,"changed_index":future,"old_id":old_id,
                  "new_id":int(changed[0,future]),"earlier_output_max_abs_change":prefix_output_error,
                  "earlier_weights_max_abs_change":prefix_weights_error,
                  "changed_position_output_max_abs_change":target_change,
                  "noncausal_first_head_earlier_context_max_abs_change":nc_change,
                  "noncausal_first_head_earlier_weights_max_abs_change":max_change(ncw[0,:future],ncw2[0,:future]),
                  "truncation":truncation,"first_position_future_gradient_nonzero_count":0,
                  "first_position_other_examples_gradient_nonzero_count":0,
                  "first_position_own_gradient_max_abs":first_grad[0,0].abs().max().item()},
              "gradient_summary_no_optimizer":summaries,
              "raw_memory":{"score_elements":weights.numel(),"score_bytes_fp32":weights.numel()*4,
                            "weights_bytes":weight_bytes,"score_plus_weights_bytes_fp32":2*weight_bytes,
                            "note":"Raw score/weight payload only, not allocator peak or total training memory."}}
    provenance={"artifact_sha256":dict(data.hashes),"data_contract_sha256":CONTRACT_SHA256,
                "split_used_for_probe":"train","optimizer":None,"checkpoint":None,
                "validation_and_test_policy":"Structural verification only; not tokenized/evaluated/trained in CH08."}
    print(f"PASS real train batch {shapes['output']}; {valid_count} valid + {pad_count} padding; {count} MHA parameters")
    print(f"PASS causal mutation prefix output={prefix_output_error}, weights={prefix_weights_error}, target={target_change:.9g}; noncausal contrast={nc_change:.9g}")
    return report,provenance


def run(output_dir: Path) -> dict:
    raw=CONFIG.read_bytes()
    if sha256(raw).hexdigest()!=CONFIG_SHA256:
        raise RuntimeError("CH08 fixed configuration SHA-256 mismatch")
    cfg=json.loads(raw)
    torch.set_num_threads(cfg["torch_threads"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    hand=hand_example()
    parity=parity_probe(cfg)
    full_parity=full_mha_parity(cfg)
    train,provenance=train_probe(cfg)
    report={"format":"arabic_llm.ch08_report","version":1,"chapter":"CH08","status":"PASS",
            "environment":{"python":sys.version.split()[0],"torch":str(torch.__version__),
                           "device":"cpu","torch_threads":torch.get_num_threads(),
                           "deterministic_algorithms":torch.are_deterministic_algorithms_enabled()},
            "config_sha256":CONFIG_SHA256,"config":cfg,"hand_example":hand,
            "sdpa_parity":parity,"mha_parity":full_parity,"train_attention":train,
            "data_contract":provenance,
            "limitations":["Causal MHA module, not a complete language model; randomly initialized, no optimizer.",
                           "CPU FP32/FP64 tests only; no CUDA or mixed-precision performance claim.",
                           "Prefix isolation exact for fixed shape and test case; prefix truncation uses numerical tolerances.",
                           "Raw tensor payload is not peak memory or whole-model training memory.",
                           "Attention weights are not evidence of learned semantics."]}
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/"ch08_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,
                                                       sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS CH08 causal MHA experiment; report written")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    run(parser.parse_args().output_dir)
