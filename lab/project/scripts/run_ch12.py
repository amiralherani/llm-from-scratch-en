"""CH12: RMSNorm parity + paired, train-only, fixed-budget normalization probe."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from torch.nn import functional as F

from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM
from arabic_llm.classical_training import evaluate_classical, train_classical_epoch
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from arabic_llm.normalization import LayerNorm
from arabic_llm.rmsnorm import RMSNorm
from arabic_llm.rmsnorm_ablation import RMSNormAblation
from run_ch11 import make_batches

CONFIG = ROOT / "configs/tensor/ch12.json"
CONFIG_SHA256 = "9753c3e344c5d3f75dabacea51801b8d891e9a5f2185b09c80b0b8119cf711aa"


def compare(a, b, *, atol, rtol):
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    ad,bd = a.detach().double(),b.detach().double()
    if not (torch.isfinite(ad).all() and torch.isfinite(bd).all()):
        raise RuntimeError("nonfinite comparison")
    return {"shape":list(a.shape),"dtype":str(a.dtype),"atol":atol,"rtol":rtol,
            "max_abs_error":(ad-bd).abs().max().item(),"allclose":True}


def parity(cfg):
    rng = torch.Generator().manual_seed(12345)
    x0 = torch.randn(cfg["parity_shape"],generator=rng,dtype=torch.float64)*2+0.75
    x0[0,0]=0
    x0[0,1]=3
    dy0 = torch.randn(x0.shape,generator=rng,dtype=torch.float64)
    weights0=torch.linspace(0.4,1.6,x0.shape[-1],dtype=torch.float64)
    out={}
    for dn in ("float64","float32"):
        dt=getattr(torch,dn)
        tol=cfg["parity_tolerances"][dn]
        for affine in (True,False):
            x=x0.to(dt).detach().clone().requires_grad_()
            xr=x.detach().clone().requires_grad_()
            norm=RMSNorm(x.shape[-1],eps=cfg["norm_epsilon"],affine=affine,dtype=dt)
            weight=None
            if affine:
                with torch.no_grad():
                    norm.weight.copy_(weights0.to(dt))
                weight=norm.weight.detach().clone().requires_grad_()
            y=norm(x)
            yr=F.rms_norm(xr,(x.shape[-1],),weight,eps=cfg["norm_epsilon"])
            ag=torch.autograd.grad(y,(x,norm.weight) if affine else (x,),dy0.to(dt))
            rg=torch.autograd.grad(yr,(xr,weight) if affine else (xr,),dy0.to(dt))
            checks={"output":compare(y,yr,**tol),"input_gradient":compare(ag[0],rg[0],**tol)}
            if affine:
                checks["weight_gradient"]=compare(ag[1],rg[1],**tol)
            out[f"{dn}_{'affine' if affine else 'nonaffine'}"]=checks
            print(f"PASS RMSNorm {dn} affine={affine}: output={checks['output']['max_abs_error']:.9g}, input_grad={checks['input_gradient']['max_abs_error']:.9g}",flush=True)
    return out


def properties(cfg):
    eps=cfg["norm_epsilon"]
    dtype=torch.float64
    x=torch.tensor([[1.,2.,3.,4.],[3.,3.,3.,3.],[0.,0.,0.,0.]],dtype=dtype)
    norm=RMSNorm(4,eps=eps,affine=False,dtype=dtype)
    layer=LayerNorm(4,eps=eps,affine=False,dtype=dtype)
    y=norm(x)
    # the scale condition is positive; epsilon means near-invariance, not exact mathematical invariance.
    z=norm(3*x)
    expected_ratio=torch.sqrt((x.square().mean(-1,keepdim=True)+eps)/
                             (x.square().mean(-1,keepdim=True)+eps/9))
    res=compare(z,y*expected_ratio,atol=1e-12,rtol=1e-12)
    shifted=norm(x[:1]+5)
    delta=(shifted-y[:1]).abs().max().item()
    layer_delta=(layer(x[:1]+5)-layer(x[:1])).abs().max().item()
    if delta<=0.1 or layer_delta>1e-12 or torch.count_nonzero(y[2]).item():
        raise RuntimeError("scale/shift/zero property failure")
    if not torch.equal(layer(x[1]),torch.zeros_like(x[1])):
        raise RuntimeError("constant LayerNorm reference not zero")
    return {"input":x.tolist(),"rmsnorm_output":y.tolist(),"layernorm_output":layer(x).tolist(),
            "positive_scaling_factor":3,"positive_scaling_max_abs_difference":(z-y).abs().max().item(),
            "epsilon_aware_scale_check":res,"offset":5,"rmsnorm_offset_max_abs_difference":delta,
            "layernorm_offset_max_abs_difference":layer_delta,"zero_row_output_zero":True,
            "constant_row_rmsnorm_mean":y[1].mean().item(),"constant_row_layernorm_mean":layer(x[1]).mean().item()}


def first_probe(cfg, train, config):
    batch=next(make_batches(train,vocab_size=config.vocab_size,batch_size=cfg["probe_batch_size"],max_context=config.max_context))
    model=ClassicalDecoderLM(config,seed=cfg["seeds"][0],dtype=torch.float32,device="cpu")
    with torch.no_grad():
        emb=model.token_embedding(batch.input_ids)
        x=(emb+model.position_weight[:emb.shape[1],:]).masked_fill(~batch.valid_mask[...,None],0)
    if list(x.shape)!=[4,108,64] or int(batch.valid_mask.sum())!=403 or int((~batch.valid_mask).sum())!=29:
        raise RuntimeError("unexpected first frozen batch")
    norm=RMSNorm(config.embedding_dim,eps=cfg["norm_epsilon"],dtype=torch.float32)
    x=x.detach().requires_grad_()
    xr=x.detach().clone().requires_grad_()
    w=norm.weight.detach().clone().requires_grad_()
    y=norm(x)
    yr=F.rms_norm(xr,(config.embedding_dim,),w,eps=cfg["norm_epsilon"])
    # only valid positions go into the test function; the gradient at PAD stays zero.
    dy=torch.ones_like(y).masked_fill(~batch.valid_mask[...,None],0)
    ag=torch.autograd.grad(y,(x,norm.weight),dy)
    rg=torch.autograd.grad(yr,(xr,w),dy)
    checks={k:compare(a,b,**cfg["parity_tolerances"]["float32"]) for k,a,b in (
        ("output",y,yr),("input_gradient",ag[0],rg[0]),("weight_gradient",ag[1],rg[1]))}
    pad_out=int(torch.count_nonzero(y[~batch.valid_mask]))
    pad_grad=int(torch.count_nonzero(ag[0][~batch.valid_mask]))
    if pad_out or pad_grad:
        raise RuntimeError("nonzero pad output or gradient")
    valid=x.detach()[batch.valid_mask]
    valid_y=y.detach()[batch.valid_mask]
    with torch.no_grad():
        expected=valid.square().mean(-1)/(valid.square().mean(-1)+cfg["norm_epsilon"])
        rms_sq_error=(valid_y.square().mean(-1)-expected).abs().max().item()
    print(f"PASS frozen batch [4,108,64] valid=403 pad=29; RMSNorm reference error={checks['output']['max_abs_error']:.9g}",flush=True)
    return {"shape":list(x.shape),"valid_targets":403,"padded":29,
            "checks":checks,"pad_output_nonzero_count":pad_out,"pad_gradient_nonzero_count":pad_grad,
            "valid_rms_squared_identity_max_abs_error":rms_sq_error,
            "valid_output_mean_of_row_rms":valid_y.square().mean(-1).sqrt().mean().item(),
            "note":"CH10 initial embedding plus position; PAD input explicitly zeroed; loss probe masks PAD."}


def train_pairs(cfg, train, val, config):
    steps_per_epoch=math.ceil(len(train)/cfg["batch_size"])
    if steps_per_epoch!=15:
        raise RuntimeError("unexpected epoch step budget")
    opts=dict(vocab_size=config.vocab_size,batch_size=cfg["batch_size"],max_context=config.max_context)

    def batches(split, seed=None):
        if split not in ("train","val") or (split=="val" and seed is not None):
            raise ValueError("only train and ordered validation allowed")
        return make_batches(train if split=="train" else val,seed=seed,**opts)

    runs=[]
    for seed in cfg["seeds"]:
        ln=ClassicalDecoderLM(config,seed=seed,dtype=torch.float32,device="cpu")
        rms=RMSNormAblation(config,seed=seed,dtype=torch.float32,device="cpu")
        ln_params=dict(ln.named_parameters())
        rms_params=dict(rms.named_parameters())
        ln_only=sorted(set(ln_params)-set(rms_params))
        rms_only=sorted(set(rms_params)-set(ln_params))
        expected_norm_bias=sorted(name for name in ln_params if name.endswith(
            (".norm1.bias",".norm2.bias","final_norm.bias")))
        shared=sorted(set(ln_params)&set(rms_params))
        if rms_only or ln_only!=expected_norm_bias or len(ln_only)!=5:
            raise RuntimeError("not an isolated normalization variant")
        if not all(torch.equal(ln_params[k],rms_params[k]) for k in shared):
            raise RuntimeError("common initial parameters differ")
        param_counts=[sum(p.numel() for p in m.parameters()) for m in (ln,rms)]
        if param_counts != [206080,205760]:
            raise RuntimeError("parameter budget mismatch")
        if ln.final_norm.eps!=cfg["norm_epsilon"] or rms.final_norm.eps!=cfg["norm_epsilon"]:
            raise RuntimeError("epsilon differs")
        pair={"seed":seed,"common_initial_tensors":len(shared),"common_initial_elements":param_counts[1],
              "shared_initial_parameters_bit_identical":True,"layernorm_only_parameter_names":ln_only,
              "arms":{}}
        for name,model in (("layernorm",ln),("rmsnorm",rms)):
            opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],betas=tuple(cfg["betas"]),
                                  eps=cfg["eps"],weight_decay=cfg["weight_decay"],foreach=False,fused=False)
            history=[{"epoch":0,"train_eval":evaluate_classical(model,batches("train")),
                      "val_eval":evaluate_classical(model,batches("val"))}]
            online=[]
            n=param_counts[0 if name=="layernorm" else 1]
            init={k:p.detach().clone() for k,p in model.named_parameters()}
            for epoch in range(1,cfg["epochs"]+1):
                stat=train_classical_epoch(model,batches("train",seed+epoch),opt,gradient_clip=cfg["gradient_clip"])
                if stat["optimizer_steps"]!=steps_per_epoch or stat["target_tokens"]!=cfg["train_targets_per_epoch"]:
                    raise RuntimeError("training budget mismatch")
                online.append({"epoch":epoch,**stat})
                history.append({"epoch":epoch,"train_eval":evaluate_classical(model,batches("train")),
                                "val_eval":evaluate_classical(model,batches("val"))})
                cur=history[-1]
                print(f"seed={seed} arm={name} epoch={epoch} train={cur['train_eval']['mean_nll']:.6f} val={cur['val_eval']['mean_nll']:.6f} grad_max={stat['gradient_norm_max']:.6f} clipped={stat['clipped_steps']}",flush=True)
            changes=sum(int(torch.count_nonzero(p.detach()!=init[k]).item()) for k,p in model.named_parameters())
            if not changes or not all(torch.isfinite(p).all() for p in model.parameters()):
                raise RuntimeError("no update or nonfinite weights")
            if not all(h["train_eval"]["target_tokens"]==cfg["train_targets_per_epoch"] and
                       h["val_eval"]["target_tokens"]==cfg["val_targets"] for h in history):
                raise RuntimeError("evaluation targets mismatch")
            steps=sum(r["optimizer_steps"] for r in online)
            pair["arms"][name]={"parameters":n,"weight_bytes":n*4,"optimizer_steps":steps,
                               "target_exposures":sum(r["target_tokens"] for r in online),
                               "changed_elements":changes,"all_parameters_finite":True,
                               "evaluations":history,"epoch_online_training":online,
                               "gradient_summary":{"mean_preclip_norm":math.fsum(r["gradient_norm_mean"]*r["optimizer_steps"] for r in online)/steps,
                               "max_preclip_norm":max(r["gradient_norm_max"] for r in online),
                               "clipped_steps":sum(r["clipped_steps"] for r in online)}}
        a,b=pair["arms"]["layernorm"],pair["arms"]["rmsnorm"]
        pair["final_delta_rmsnorm_minus_layernorm"]={
            "train_nll":b["evaluations"][-1]["train_eval"]["mean_nll"]-a["evaluations"][-1]["train_eval"]["mean_nll"],
            "val_nll":b["evaluations"][-1]["val_eval"]["mean_nll"]-a["evaluations"][-1]["val_eval"]["mean_nll"],
            "mean_preclip_norm":b["gradient_summary"]["mean_preclip_norm"]-a["gradient_summary"]["mean_preclip_norm"],
            "max_preclip_norm":b["gradient_summary"]["max_preclip_norm"]-a["gradient_summary"]["max_preclip_norm"],
            "clipped_steps":b["gradient_summary"]["clipped_steps"]-a["gradient_summary"]["clipped_steps"]}
        runs.append(pair)
    delta={k:[r["final_delta_rmsnorm_minus_layernorm"][k] for r in runs] for k in runs[0]["final_delta_rmsnorm_minus_layernorm"]}
    descriptive={k:{"values":v,"mean":statistics.mean(v),"sample_stdev":statistics.stdev(v),
                    "min":min(v),"max":max(v)} for k,v in delta.items()}
    arm_summary={}
    for name in ("layernorm","rmsnorm"):
        arm_summary[name]={
            "mean_initial_train_nll":statistics.mean(r["arms"][name]["evaluations"][0]["train_eval"]["mean_nll"] for r in runs),
            "mean_initial_val_nll":statistics.mean(r["arms"][name]["evaluations"][0]["val_eval"]["mean_nll"] for r in runs),
            "mean_final_train_nll":statistics.mean(r["arms"][name]["evaluations"][-1]["train_eval"]["mean_nll"] for r in runs),
            "mean_final_val_nll":statistics.mean(r["arms"][name]["evaluations"][-1]["val_eval"]["mean_nll"] for r in runs),
            "mean_preclip_norm":statistics.mean(r["arms"][name]["gradient_summary"]["mean_preclip_norm"] for r in runs),
            "max_preclip_norm_over_runs":max(r["arms"][name]["gradient_summary"]["max_preclip_norm"] for r in runs),
            "clipped_steps_total":sum(r["arms"][name]["gradient_summary"]["clipped_steps"] for r in runs)}
    total_steps=sum(arm["optimizer_steps"] for pair in runs for arm in pair["arms"].values())
    total_exposures=sum(arm["target_exposures"] for pair in runs for arm in pair["arms"].values())
    if total_steps!=180 or total_exposures!=138264:
        raise RuntimeError("total training budget mismatch")
    return {"pairs":runs,"arm_descriptive_summary":arm_summary,
            "paired_final_delta_rmsnorm_minus_layernorm":descriptive,"total_optimizer_steps":total_steps,
            "total_target_exposures":total_exposures,
            "caveat":"Only 3 seeds, 2 epochs/30 steps per arm, one tiny dataset and model; descriptive probe, not evidence of general superiority, no inferential statistic, no checkpoint or model selection."}


def run(output_dir: Path):
    raw=CONFIG.read_bytes()
    if sha256(raw).hexdigest()!=CONFIG_SHA256:
        raise ValueError("configuration changed; declare new experiment")
    cfg=json.loads(raw)
    if cfg["data_contract_sha256"]!=CONTRACT_SHA256 or sha256((ROOT/"configs/model/ch10_classical.json").read_bytes()).hexdigest()!=cfg["ch10_model_config_sha256"]:
        raise ValueError("frozen contract/model configuration mismatch")
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)
    data=load_frozen_data(ROOT)
    tok=data.tokenizer
    config=ClassicalConfig(**cfg["model"])
    if tok.vocab_size!=config.vocab_size or data.hashes["artifacts/tokenizer_ch02.json"]!=cfg["tokenizer_sha256"]:
        raise ValueError("tokenizer mismatch")
    # only the soundness and structure of Test through the loader; no tokenizing or evaluation.
    train=[tok.encode(doc.text) for doc in data.splits["train"]]
    val=[tok.encode(doc.text) for doc in data.splits["val"]]
    if (len(train),len(val),sum(len(ids)+1 for ids in train),sum(len(ids)+1 for ids in val))!=(
        cfg["train_documents"],cfg["val_documents"],cfg["train_targets_per_epoch"],cfg["val_targets"]):
        raise ValueError("data budget mismatch")
    report={"format":"arabic_llm.ch12_report","version":1,"status":"PASS","config":cfg,
            "config_sha256":CONFIG_SHA256,"artifact_sha256":dict(data.hashes),
            "environment":{"python":sys.version.split()[0],"torch":torch.__version__,"device":"cpu",
                           "training_dtype":"float32","torch_threads":cfg["torch_threads"],"deterministic_algorithms":True},
            "reference_parity":parity(cfg),"normalization_properties":properties(cfg),
            "actual_train_first_batch":first_probe(cfg,train,config),
            "matched_ablation":train_pairs(cfg,train,val,config)}
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/"ch12_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    fields=["seed","arm","epoch","parameters","train_nll","val_nll","train_perplexity","val_perplexity","train_accuracy","val_accuracy",
            "online_train_nll","optimizer_steps","target_exposures","gradient_norm_mean","gradient_norm_max","clipped_steps"]
    with (output_dir/"ch12_ablation_history.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for pair in report["matched_ablation"]["pairs"]:
            for name,arm in pair["arms"].items():
                for ev in arm["evaluations"]:
                    ep=ev["epoch"]
                    tr,va=ev["train_eval"],ev["val_eval"]
                    row={"seed":pair["seed"],"arm":name,"epoch":ep,"parameters":arm["parameters"],
                         "train_nll":tr["mean_nll"],"val_nll":va["mean_nll"],"train_perplexity":tr["perplexity"],
                         "val_perplexity":va["perplexity"],"train_accuracy":tr["top1_accuracy"],"val_accuracy":va["top1_accuracy"]}
                    if ep:
                        stat=arm["epoch_online_training"][ep-1]
                        row.update(online_train_nll=stat["mean_nll"],optimizer_steps=stat["optimizer_steps"],target_exposures=stat["target_tokens"],
                                   gradient_norm_mean=stat["gradient_norm_mean"],gradient_norm_max=stat["gradient_norm_max"],clipped_steps=stat["clipped_steps"])
                    writer.writerow(row)
    print("PASS matched normalization ablation 180 steps/6 runs; no checkpoint",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    run(parser.parse_args().output_dir)
