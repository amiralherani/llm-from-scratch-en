"""CH09: a deterministic experiment for the feed-forward network and the GELU activation on CPU."""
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

from arabic_llm.causal_attention import CausalMultiHeadAttention
from arabic_llm.data_contract import CONTRACT_SHA256, iter_document_batches, load_frozen_data
from arabic_llm.embedding import TokenEmbedding
from arabic_llm.normalization import LayerNorm
from arabic_llm.tensor_batch import validate_batch
from arabic_llm.feedforward import FeedForward, gelu

CONFIG = ROOT / "configs/tensor/ch09.json"
CONFIG_SHA256 = "f1fe312c53b6f47d9dc4a0f36d0b4062b87e794e49712251791391c69b4b6825"


def compare(actual: torch.Tensor, reference: torch.Tensor, *, atol: float, rtol: float) -> dict:
    """The numeric check, recording the largest error after widening the computation to FP64."""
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


def exact_gelu_scalar(x: float) -> float:
    return 0.5*x*math.erfc(-x/math.sqrt(2))


def exact_derivative_scalar(x: float) -> float:
    return 0.5*math.erfc(-x/math.sqrt(2)) + x*math.exp(-x*x/2)/math.sqrt(2*math.pi)


def hand_example() -> dict:
    """A scalar reference independent of PyTorch; GELU is not a linear function."""
    values = [-3., -2., -1., 0., 1., 2., 3.]
    x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    y = gelu(x)
    derivative = torch.autograd.grad(y.sum(), x)[0]
    expected = torch.tensor([exact_gelu_scalar(t) for t in values], dtype=x.dtype)
    expected_d = torch.tensor([exact_derivative_scalar(t) for t in values], dtype=x.dtype)
    checks = {"output": compare(y, expected, atol=1e-12, rtol=1e-12),
              "derivative": compare(derivative, expected_d, atol=1e-12, rtol=1e-12)}
    # a linear function satisfies g(1) + g(-1) = g(0) = 0, but GELU does not.
    nonadditivity = (y[4] + y[2] - y[3]).item()
    if abs(nonadditivity) <= 0.5 or abs(derivative[3].item()-0.5) > 1e-12:
        raise RuntimeError("nonlinearity or derivative-at-zero check failed")
    print(f"PASS GELU independent scalar example; g(1)+g(-1)-g(0)={nonadditivity:.12g}")
    return {"input": values, "actual": y.detach().tolist(), "expected": expected.tolist(),
            "autograd_derivative": derivative.tolist(), "expected_derivative": expected_d.tolist(),
            "checks": checks, "derivative_at_zero": derivative[3].item(), "nonadditivity": nonadditivity}


def gelu_parity(cfg: dict) -> dict:
    results = {}
    for dtype_name in ("float64", "float32"):
        dtype = getattr(torch, dtype_name)
        base = torch.linspace(cfg["gelu_grid_min"],cfg["gelu_grid_max"],
                              cfg["gelu_grid_points"], dtype=dtype)
        tol = cfg["parity_tolerances"][dtype_name]
        measured = {}
        for approx in ("none", "tanh"):
            x, xr = [base.clone().requires_grad_() for _ in range(2)]
            y, yr = gelu(x, approximate=approx), F.gelu(xr, approximate=approx)
            dy = torch.autograd.grad(y.sum(),x)[0]
            dyr = torch.autograd.grad(yr.sum(),xr)[0]
            checks = {"output": compare(y,yr,**tol), "input_grad": compare(dy,dyr,**tol)}
            measured[approx] = (y.detach(),dy.detach())
            results[f"{dtype_name}_{approx}"] = {"status":"PASS", "checks":checks}
            print(f"PASS GELU {dtype_name}/{approx}: max output error={checks['output']['max_abs_error']:.9g}")
        results[f"{dtype_name}_tanh_vs_exact"] = {
            "max_abs_output_difference":max_change(measured["none"][0],measured["tanh"][0]),
            "max_abs_derivative_difference":max_change(measured["none"][1],measured["tanh"][1]),
            "grid_points":base.numel(),"range":[base[0].item(),base[-1].item()],
            "note":"Different functions; approximation error, not an implementation failure."}
    return results


def set_nonzero_biases(model: FeedForward) -> None:
    """A change for testing only, so that the padding and bias test is not trivially zero."""
    if model.up_bias is None:
        return
    with torch.no_grad():
        model.up_bias.copy_(torch.linspace(-0.25,0.35,model.up_bias.numel(),dtype=model.up_bias.dtype))
        model.down_bias.copy_(torch.linspace(0.1,0.4,model.down_bias.numel(),dtype=model.down_bias.dtype))


def ffn_parity(cfg: dict) -> dict:
    gen = torch.Generator().manual_seed(cfg["seed"]+23)
    raw = torch.randn(cfg["ffn_parity_shape"], generator=gen, dtype=torch.float64)
    dy = torch.randn(raw.shape, generator=gen, dtype=torch.float64)
    # left, inner and right padding, and an example with no valid token.
    mask = torch.tensor([[False,True,False,True,True],[True,True,True,False,False],
                         [False,False,False,False,False]])
    results = {}
    for dtype_name in ("float64","float32"):
        dtype = getattr(torch,dtype_name)
        tol = cfg["parity_tolerances"][dtype_name]
        for approx in ("none","tanh"):
            for bias in (False,True):
                for mode,valid in (("unmasked",None),("masked",mask)):
                    model = FeedForward(raw.shape[-1],cfg["ffn_parity_hidden_dim"],
                                        bias=bias,approximate=approx,seed=cfg["seed"],dtype=dtype)
                    set_nonzero_biases(model)
                    x = raw.to(dtype).detach().clone().requires_grad_()
                    xr = x.detach().clone().requires_grad_()
                    params = dict(model.named_parameters())
                    ref = {name:p.detach().clone().requires_grad_() for name,p in params.items()}
                    y = model(x,valid_mask=valid)
                    zr = F.linear(xr,ref["up_weight"],ref.get("up_bias"))
                    yr = F.linear(F.gelu(zr,approximate=approx),ref["down_weight"],ref.get("down_bias"))
                    if valid is not None:
                        yr = yr.masked_fill(~valid[...,None],0)
                    ag = torch.autograd.grad(y,(x,*params.values()),grad_outputs=dy.to(dtype))
                    rg = torch.autograd.grad(yr,(xr,*ref.values()),grad_outputs=dy.to(dtype))
                    checks = {"output":compare(y,yr,**tol)}
                    for label,a,r in zip(("input",*params),ag,rg):
                        checks[label+"_grad"] = compare(a,r,**tol)
                        if not torch.count_nonzero(a).item():
                            raise RuntimeError(f"unexpected all-zero gradients for {label}")
                    mask_checks = {}
                    if valid is not None:
                        mask_checks = {"padded_output_nonzero_count":int(torch.count_nonzero(y[~valid])),
                                       "padded_input_grad_nonzero_count":int(torch.count_nonzero(ag[0][~valid]))}
                        if any(mask_checks.values()):
                            raise RuntimeError("nonzero pad output or gradient")
                    label=f"{dtype_name}_{approx}_{'bias' if bias else 'no_bias'}_{mode}"
                    results[label] = {"status":"PASS","checks":checks,"mask_checks":mask_checks}
                    print(f"PASS FFN {label}: output={checks['output']['max_abs_error']:.9g}")
    return results


def payload(tensor: torch.Tensor) -> dict:
    return {"shape": list(tensor.shape), "elements": tensor.numel(),
            "bytes": tensor.numel()*tensor.element_size()}


def train_probe(cfg: dict) -> tuple[dict,dict]:
    data = load_frozen_data(ROOT)
    if CONTRACT_SHA256!=cfg["data_contract_sha256"] or (
        data.hashes["artifacts/tokenizer_ch02.json"]!=cfg["tokenizer_sha256"] or
        data.hashes["data/ch02/prepared/train.jsonl"]!=cfg["train_split_sha256"] or
        data.tokenizer.vocab_size!=cfg["actual_vocab_size"]):
        raise RuntimeError("unexpected frozen data provenance")
    batch = next(iter_document_batches(data.tokenizer,data.splits["train"],
                                       batch_size=cfg["batch_size"],max_context=cfg["max_context"]))
    validate_batch(batch,max_context=cfg["max_context"])
    valid = batch.valid_mask
    d,f,h=cfg["embedding_dim"],cfg["hidden_dim"],cfg["num_heads"]
    emb=TokenEmbedding(cfg["actual_vocab_size"],d,pad_id=data.tokenizer.PAD_ID,
                       seed=cfg["seed"],init_std=cfg["embedding_init_std"])
    norm=LayerNorm(d,eps=cfg["eps"],dtype=torch.float32,device="cpu")
    attention=CausalMultiHeadAttention(d,h,seed=cfg["seed"])
    ffn=FeedForward(d,f,bias=cfg["bias"],approximate=cfg["approximate"],seed=cfg["seed"])
    # just a sequential integration path, not a full Transformer block.
    x=emb(batch.input_ids)
    xn=norm(x)
    a,weights=attention(xn,valid_mask=valid)
    z=a @ ffn.up_weight.T + ffn.up_bias
    g=gelu(z,approximate=cfg["approximate"])
    y=ffn(a,valid_mask=valid)
    tol=cfg["real_probe_tolerances"]
    ref=(g @ ffn.down_weight.T + ffn.down_bias).masked_fill(~valid[...,None],0)
    explicit=compare(y,ref,**tol)
    valid_count,pad_count=int(valid.sum()),int((~valid).sum())
    expected_shape=(4,108,64)
    if any(t.shape!=expected_shape for t in (x,xn,a,y)) or z.shape!=(4,108,256) or g.shape!=z.shape:
        raise RuntimeError("unexpected intermediate shape")
    if weights.shape!=(4,4,108,108) or (valid_count,pad_count)!=(403,29):
        raise RuntimeError("unexpected actual shape or counts")
    params=dict(ffn.named_parameters())
    count=sum(p.numel() for p in params.values())
    if count != 2*d*f+f+d or count!=33088:
        raise RuntimeError(f"unexpected FFN parameter count: {count}")
    if torch.count_nonzero(y[~valid]):
        raise RuntimeError("nonzero padded output")
    future=cfg["prefix_probe_future_index"]
    if not valid[0,:future+1].all().item():
        raise RuntimeError("future perturbation requires valid prefix")
    # FFN separation by position: changing one row cannot change any other row.
    with torch.no_grad():
        changed_a=a.detach().clone()
        changed_a[0,future]+=torch.arange(1,d+1,dtype=a.dtype)/d
        local_changed=ffn(changed_a,valid_mask=valid)
        others=torch.ones_like(valid)
        others[0,future]=False
        local_other_error=max_change(local_changed[others],y[others])
        local_target_change=max_change(local_changed[0,future],y[0,future])
        if local_other_error!=0 or local_target_change<=tol["atol"]:
            raise RuntimeError("failed FFN token isolation or ineffective local perturbation")
        # changing only the padding in the FFN input.
        dirty=a.detach().clone()
        dirty[~valid]+=torch.arange(1,d+1,dtype=a.dtype)
        dirty_y=ffn(dirty,valid_mask=valid)
        pad_error=max_change(dirty_y,y)
        if pad_error!=0:
            raise RuntimeError("padding perturbation changed FFN output")
        # changing a future token's ID, then rerunning the whole path.
        changed=batch.input_ids.clone()
        old_id=int(changed[0,future])
        changed[0,future]=0 if old_id!=0 else 1
        a2,w2=attention(norm(emb(changed)),valid_mask=valid)
        y2=ffn(a2,valid_mask=valid)
        prefix_y=max_change(y2[0,:future],y[0,:future])
        prefix_attn=max_change(a2[0,:future],a[0,:future])
        prefix_weights=max_change(w2[0,:,:future],weights[0,:,:future])
        target_y=max_change(y2[0,future],y[0,future])
        if prefix_y!=0 or prefix_attn!=0 or prefix_weights!=0 or target_y<=tol["atol"]:
            raise RuntimeError("failed pipeline prefix isolation or ineffective future perturbation")
        at,_=attention(xn[:,:future], valid_mask=valid[:,:future])
        yt=ffn(at,valid_mask=valid[:,:future])
        truncation=compare(yt,y[:,:future],**tol)
        # a non-zero bias in a layer whose parameters we copied: masking after the second projection is needed.
        biased=FeedForward(d,f,bias=True,approximate=cfg["approximate"],seed=cfg["seed"])
        biased.load_state_dict(ffn.state_dict())
        set_nonzero_biases(biased)
        raw_biased=biased(a)
        masked_biased=biased(a,valid_mask=valid)
        raw_nonzero=int(torch.count_nonzero(raw_biased[~valid]))
        masked_nonzero=int(torch.count_nonzero(masked_biased[~valid]))
        if raw_nonzero==0 or masked_nonzero!=0:
            raise RuntimeError("ineffective nonzero-bias masking probe")
        valid_bias_error=max_change(raw_biased[valid],masked_biased[valid])
        if valid_bias_error!=0:
            raise RuntimeError("mask altered valid biased outputs")
    locgrad=torch.autograd.grad(y[0,0].sum(),a,retain_graph=True)[0]
    causalgrad=torch.autograd.grad(y[0,0].sum(),xn,retain_graph=True)[0]
    for name,grad in (("ffn",locgrad),("pipeline",causalgrad)):
        if (torch.count_nonzero(grad[0,1:]) or torch.count_nonzero(grad[1:]) or
            torch.count_nonzero(grad[0,0])==0 or not torch.isfinite(grad).all()):
            raise RuntimeError(f"failed {name} token or causal gradient invariant")
    generator=torch.Generator().manual_seed(cfg["seed"]+1)
    dy=torch.randn(y.shape,generator=generator,dtype=y.dtype)
    leaves=(("attention_output",a),("normalized",xn),("embedding.weight",emb.weight),
            ("layernorm.weight",norm.weight),("layernorm.bias",norm.bias))
    leaves+=tuple(("attention."+k,p) for k,p in attention.named_parameters())
    leaves+=tuple(("ffn."+k,p) for k,p in ffn.named_parameters())
    grads=torch.autograd.grad(y,tuple(p for _,p in leaves),grad_outputs=dy)
    summaries={}
    for (name,_),grad in zip(leaves,grads):
        if not torch.isfinite(grad).all().item() or not torch.count_nonzero(grad).item():
            raise RuntimeError(f"invalid whole-batch gradient for {name}")
        summaries[name]={"shape":list(grad.shape),"all_finite":True,"max_abs":grad.abs().max().item()}
    padding_grad={"attention_output":int(torch.count_nonzero(grads[0][~valid])),
                  "normalized":int(torch.count_nonzero(grads[1][~valid])),
                  "pad_embedding_row":int(torch.count_nonzero(grads[2][data.tokenizer.PAD_ID]))}
    if any(padding_grad.values()):
        raise RuntimeError("padding gradient leakage")
    b,t,_=a.shape
    report={"shapes":{k:list(v.shape) for k,v in
                      (("ids",batch.input_ids),("embedding",x),("normalized",xn),
                       ("attention_weights",weights),("attention_output",a),
                       ("ffn_up",z),("ffn_gelu",g),("ffn_output",y))},
            "valid_rows":valid_count,"padded_rows":pad_count,"lengths":batch.lengths.tolist(),
            "parameter_shapes":{k:list(p.shape) for k,p in params.items()},
            "trainable_parameters_ffn":count,"explicit_formula_check":explicit,
            "token_locality":{"changed_index":future,"other_tokens_max_abs_change":local_other_error,
                              "changed_token_max_abs_change":local_target_change,
                              "first_position_other_tokens_gradient_nonzero_count":0,
                              "first_position_own_gradient_max_abs":locgrad[0,0].abs().max().item()},
            "causal_pipeline":{"changed_index":future,"example":0,"old_id":old_id,
                               "new_id":int(changed[0,future]),"earlier_attention_max_abs_change":prefix_attn,
                               "earlier_attention_weights_max_abs_change":prefix_weights,
                               "earlier_ffn_output_max_abs_change":prefix_y,
                               "changed_position_ffn_output_max_abs_change":target_y,
                               "first_position_future_gradient_nonzero_count":0,
                               "first_position_other_examples_gradient_nonzero_count":0,
                               "first_position_own_gradient_max_abs":causalgrad[0,0].abs().max().item(),
                               "truncation":truncation},
            "padding":{"padded_output_nonzero_count":int(torch.count_nonzero(y[~valid])),
                       "perturbation_max_abs_change":pad_error,"padded_gradient_nonzero_counts":padding_grad,
                       "bias_probe":{"unmasked_padded_output_nonzero_count":raw_nonzero,
                                     "masked_padded_output_nonzero_count":masked_nonzero,
                                     "valid_output_max_abs_change":valid_bias_error}},
            "gradient_summary_no_optimizer":summaries,
            "raw_memory":{"ffn_input":payload(a),"up_projection":payload(z),"activation":payload(g),
                          "ffn_output":payload(y),"parameters_bytes":sum(p.numel()*p.element_size() for p in params.values()),
                          "note":"Raw FP32 tensor payloads; not peak memory or total training memory."},
            "dense_cost":{"multiply_accumulate":2*b*t*d*f,"multiply_add_flops":4*b*t*d*f,
                          "bias_additions":b*t*(f+d),"gelu_elements":b*t*f,
                          "note":"Matmul GEMM convention 2 FLOPs/MAC. Excludes GELU/other work; pad rows still computed."}}
    provenance={"artifact_sha256":dict(data.hashes),"data_contract_sha256":CONTRACT_SHA256,
                "split_used_for_probe":"train","optimizer":None,"checkpoint":None,
                "validation_and_test_policy":"Structural verification only; not tokenized/evaluated/trained in CH09."}
    print(f"PASS actual FFN {list(a.shape)} -> {list(z.shape)} -> {list(y.shape)}; {valid_count} valid + {pad_count} padding; {count} parameters")
    print(f"PASS fixed-shape token-local other outputs={local_other_error}; causal prefix={prefix_y}; changed position={target_y:.9g}")
    print(f"PASS bias probe: unmasked padded outputs nonzero={raw_nonzero}; masked={masked_nonzero}")
    return report,provenance


def run(output_dir: Path) -> dict:
    raw=CONFIG.read_bytes()
    if sha256(raw).hexdigest()!=CONFIG_SHA256:
        raise RuntimeError("CH09 fixed configuration SHA-256 mismatch")
    cfg=json.loads(raw)
    torch.set_num_threads(cfg["torch_threads"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    hand=hand_example()
    activation=gelu_parity(cfg)
    parity=ffn_parity(cfg)
    train,provenance=train_probe(cfg)
    report={"format":"arabic_llm.ch09_report","version":1,"chapter":"CH09","status":"PASS",
            "environment":{"python":sys.version.split()[0],"torch":str(torch.__version__),
                           "device":"cpu","torch_threads":torch.get_num_threads(),
                           "deterministic_algorithms":torch.are_deterministic_algorithms_enabled()},
            "config_sha256":CONFIG_SHA256,"config":cfg,"gelu_scalar_example":hand,
            "gelu_parity":activation,"ffn_parity":parity,"train_ffn":train,"data_contract":provenance,
            "limitations":["Sequential CH09 module integration probe, not a complete residual Transformer or trained language model.",
                           "CPU FP32/FP64 report; no CUDA performance claim.",
                           "Fixed-shape locality and causal equality verified in this test; prefix truncation uses numerical tolerances.",
                           "Raw tensor payload is not peak memory or training memory.",
                           "No optimizer, fitting, checkpoint, or validation/test quality evaluation."]}
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/"ch09_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,
                                                         sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS CH09 feed-forward experiment; report written")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    run(parser.parse_args().output_dir)
