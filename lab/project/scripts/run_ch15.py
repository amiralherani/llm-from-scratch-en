"""CH15: independent SiLU/linear reference + paired near-budget FFN ablation."""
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

from arabic_llm.classical_decoder import ClassicalConfig
from arabic_llm.classical_training import evaluate_classical, train_classical_epoch
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from run_ch11 import make_batches
from arabic_llm.gqa_decoder import GQADecoderLM
from arabic_llm.swiglu import SwiGLUFeedForward, silu, matched_swiglu_hidden_dim
from arabic_llm.swiglu_decoder import SwiGLUDecoderLM
import torch.nn.functional as F

CONFIG = ROOT / "configs/tensor/ch15.json"
CONFIG_SHA256 = "76fe3351e64183ca8604a4ee09daa64f830ef8627ef3b7c544bdad248ac7b409"


def compare(a, b, *, atol, rtol):
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    ad,bd = a.detach().double(),b.detach().double()
    if not (torch.isfinite(ad).all() and torch.isfinite(bd).all()):
        raise RuntimeError("nonfinite comparison")
    return {"shape":list(a.shape),"dtype":str(a.dtype),"atol":atol,"rtol":rtol,
            "max_abs_error":(ad-bd).abs().max().item(),"allclose":True}


def reference_ffn(ffn,x,mask=None):
    """An independent reference: PyTorch linear and SiLU, not the chapter's function."""
    u=F.linear(x,ffn.up_weight,ffn.up_bias)
    g=F.linear(x,ffn.gate_weight,ffn.gate_bias)
    a=F.silu(g)*u
    y=F.linear(a,ffn.down_weight,ffn.down_bias)
    if mask is not None:
        y=y.masked_fill(~mask[...,None],0.0)
    return y,(u,g,a)


def parity(cfg):
    rng=torch.Generator().manual_seed(12345)
    b,t,d=cfg["parity_shape"]
    x0=torch.randn(b,t,d,generator=rng,dtype=torch.float64)
    dy0=torch.randn(b,t,d,generator=rng,dtype=torch.float64)
    mask=torch.tensor([[True,False,True,True,False,True,True],[False]*7])
    assert mask.shape==(b,t)
    out={}
    for dn in ("float64","float32"):
        dt=getattr(torch,dn)
        tol=cfg["parity_tolerances"][dn]
        xs=torch.tensor([-1000.,-100.,-20.,-5.,-1.,0.,1.,5.,20.,100.,1000.],dtype=dt,requires_grad=True)
        xsr=xs.detach().clone().requires_grad_()
        ys,rs=silu(xs),F.silu(xsr)
        dz=torch.arange(1,xs.numel()+1,dtype=dt)
        gs=torch.autograd.grad(ys,xs,dz)[0]
        gr=torch.autograd.grad(rs,xsr,dz)[0]
        out[f"{dn}_silu"]={"output":compare(ys,rs,**tol),"input_gradient":compare(gs,gr,**tol)}
        for bias in (True,False):
            ffn=SwiGLUFeedForward(d,cfg["probe_hidden_dim"],bias=bias,seed=2026,dtype=dt,device="cpu")
            pmap=dict(ffn.named_parameters())
            for masked in (True,False):
                m=mask if masked else None
                x=x0.to(dt).detach().clone().requires_grad_()
                xr=x.detach().clone().requires_grad_()
                y=ffn(x,valid_mask=m)
                yr,inter=reference_ffn(ffn,xr,m)
                dy=dy0.to(dt)
                ag=torch.autograd.grad(y,(x,*pmap.values()),dy)
                rg=torch.autograd.grad(yr,(xr,*pmap.values()),dy)
                grads={n:compare(a,r,**tol) for n,a,r in zip(["input",*pmap],ag,rg)}
                checks={"output":compare(y,yr,**tol),"gradients":grads,
                        "intermediate_shapes":[list(z.shape) for z in inter]}
                if list(y.shape)!=[b,t,d]:
                    raise RuntimeError("unexpected output shape")
                if masked and (torch.count_nonzero(y[~mask]) or torch.count_nonzero(ag[0][~mask])):
                    raise RuntimeError("pad output/input gradient violation")
                out[f"{dn}_bias{int(bias)}_mask{int(masked)}"]=checks
                err=max(v["max_abs_error"] for v in grads.values())
                print(f"PASS {dn} bias={bias} masked={masked}: output={checks['output']['max_abs_error']:.9g}, grad_max={err:.9g}",flush=True)
    return out


def paired_parameter_check(gelu,swiglu,seed,cfg):
    old,new=dict(gelu.named_parameters()),dict(swiglu.named_parameters())
    old_common={k:p for k,p in old.items() if ".ffn." not in k}
    new_common={k:p for k,p in new.items() if ".ffn." not in k}
    if old_common.keys()!=new_common.keys() or any(not torch.equal(p,old_common[k]) for k,p in new_common.items()):
        raise RuntimeError("non-FFN initial parameter mismatch")
    h=cfg["swiglu_hidden_dim"]
    checked=[]
    for i,(ob,nb) in enumerate(zip(gelu.blocks,swiglu.blocks)):
        if ob.ffn.up_weight.shape[0]!=cfg["model"]["hidden_dim"] or nb.ffn.up_weight.shape[0]!=h:
            raise RuntimeError("unexpected FFN width")
        if not torch.equal(nb.ffn.up_weight,ob.ffn.up_weight[:h]):
            raise RuntimeError("up initialization prefix mismatch")
        if any(torch.count_nonzero(getattr(nb.ffn,f"{n}_bias")) for n in ("up","gate","down")):
            raise RuntimeError("nonzero initial SwiGLU bias")
        checked.append(f"blocks.{i}.ffn.up_weight")
    return {"seed":seed,"common_initial_tensors":len(new_common),
            "common_initial_elements":sum(p.numel() for p in new_common.values()),
            "shared_non_ffn_parameters_bit_identical":True,
            "changed_ffn_old_parameter_names":sorted(set(old)-set(old_common)),
            "changed_ffn_new_parameter_names":sorted(set(new)-set(new_common)),
            "exact_up_prefix_parameter_names":checked,"exact_up_prefix_width":h,
            "swiglu_initial_biases_all_zero":True,
            "initialization_policy":"local same per-block FFN seed; draw up, gate, down in order; up is exact GELU prefix, gate is new, down shape/scale differs; no trained weight conversion"}

def budget(config,cfg):
    d,f,l=config.embedding_dim,config.hidden_dim,config.num_layers
    h=cfg["swiglu_hidden_dim"]
    if matched_swiglu_hidden_dim(d,f)!=h:
        raise RuntimeError("matched width mismatch")
    gelu=GQADecoderLM(config,num_kv_heads=cfg["num_kv_heads"])
    swiglu=SwiGLUDecoderLM(config,num_kv_heads=cfg["num_kv_heads"],swiglu_hidden_dim=h)
    c_g=sum(p.numel() for p in gelu.parameters())
    c_s=sum(p.numel() for p in swiglu.parameters())
    pg=2*d*f+f+d
    ps=3*d*h+2*h+d
    if (c_g,c_s,pg,ps)!=(189376,189288,33088,33044) or c_s-c_g!=l*(ps-pg):
        raise RuntimeError("budget mismatch")
    return {"gelu_hidden_dim":f,"swiglu_hidden_dim":h,"bias":True,
            "gelu_ffn_parameters_per_layer":pg,"swiglu_ffn_parameters_per_layer":ps,
            "gelu_parameters":c_g,"swiglu_parameters":c_s,
            "swiglu_minus_gelu_parameters":c_s-c_g,
            "swiglu_minus_gelu_parameters_percent":100*(c_s-c_g)/c_g,
            "gelu_fp32_weight_bytes":4*c_g,"swiglu_fp32_weight_bytes":4*c_s,
            "gelu_projection_mac_per_token_per_layer":2*d*f,
            "swiglu_projection_mac_per_token_per_layer":3*d*h,
            "note":"Theoretical parameter/weight/MAC counts only; activation cost and actual memory differ; no GPU, speed, peak memory or KV cache benchmark."}


def first_probe(cfg,train,config):
    batch=next(make_batches(train,vocab_size=config.vocab_size,batch_size=cfg["probe_batch_size"],max_context=config.max_context))
    model=SwiGLUDecoderLM(config,num_kv_heads=cfg["num_kv_heads"],swiglu_hidden_dim=cfg["swiglu_hidden_dim"],
                         seed=cfg["seeds"][0],base=cfg["rope_base"])
    mask=batch.valid_mask
    t=mask.shape[1]
    cut=t//2
    block=model.blocks[0]
    tol=cfg["parity_tolerances"]["float32"]
    with torch.no_grad():
        embedding=model.token_embedding(batch.input_ids).masked_fill(~mask[...,None],0.0)
        att,_=block.attention(block.norm1(embedding),valid_mask=mask)
        x=block.norm2((embedding+att).masked_fill(~mask[...,None],0.0))
        out=block.ffn(x,valid_mask=mask)
        yr,inter=reference_ffn(block.ffn,x,mask)
        # a position-wise FFN: a change to one time step does not pass to another.
        mutated=x.clone()
        mutated[:,cut:]+=0.7
        other=block.ffn(mutated,valid_mask=mask)
        prefix=block.ffn(x[:,:cut],valid_mask=mask[:,:cut])
        logits=model(batch.input_ids,valid_mask=mask)
        shorter=model(batch.input_ids[:,:cut],valid_mask=mask[:,:cut])
    if list(x.shape)!=[4,108,64] or int(mask.sum())!=403 or int((~mask).sum())!=29:
        raise RuntimeError("unexpected first frozen batch")
    if any(list(z.shape)!=[4,108,cfg["swiglu_hidden_dim"]] for z in inter):
        raise RuntimeError("unexpected FFN intermediate shape")
    if list(out.shape)!=list(x.shape) or list(logits.shape)!=[4,t,config.vocab_size]:
        raise RuntimeError("unexpected output/logit shape")
    if torch.count_nonzero(out[~mask]) or torch.count_nonzero(logits[~mask]):
        raise RuntimeError("padding leak")
    checks={"input_shape":list(x.shape),"up_gate_product_shapes":[list(z.shape) for z in inter],
            "ffn_output_shape":list(out.shape),"logits_shape":list(logits.shape),
            "valid_targets":int(mask.sum()),"padded":int((~mask).sum()),"pad_output_nonzero":0,"pad_logits_nonzero":0,
            "reference_output":compare(out,yr,**tol),
            "position_independence":compare(out[:,:cut],other[:,:cut],**tol),
            "prefix_ffn_output":compare(out[:,:cut],prefix,**tol),
            "prefix_logits":compare(logits[:,:cut],shorter,**tol)}
    print(f"PASS frozen train: X={x.shape}, SwiGLU hidden={inter[0].shape}, reference max error={checks['reference_output']['max_abs_error']:.9g}",flush=True)
    return checks

def train_pairs(cfg, train, val, config):
    steps_per_epoch=math.ceil(len(train)/cfg["batch_size"])
    if steps_per_epoch!=15:
        raise RuntimeError("unexpected epoch step budget")
    opts=dict(vocab_size=config.vocab_size,batch_size=cfg["batch_size"],max_context=config.max_context)

    def batches(split, seed=None):
        if split not in ("train","val") or (split=="val" and seed is not None):
            raise ValueError("only train and ordered validation allowed")
        return make_batches(train if split=="train" else val,seed=seed,**opts)

    old_path=ROOT/"artifacts/ch14_report.json"
    if sha256(old_path.read_bytes()).hexdigest()!=cfg["ch14_report_sha256"]:
        raise ValueError("frozen CH14 report mismatch")
    baseline_by_seed={p["seed"]:p["arms"]["rope_gqa"] for p in json.loads(old_path.read_text())["matched_ablation"]["pairs"]}
    runs=[]
    for seed in cfg["seeds"]:
        gelu_model=GQADecoderLM(config,num_kv_heads=cfg["num_kv_heads"],seed=seed,dtype=torch.float32,device="cpu",base=cfg["rope_base"])
        swiglu_model=SwiGLUDecoderLM(config,num_kv_heads=cfg["num_kv_heads"],swiglu_hidden_dim=cfg["swiglu_hidden_dim"],seed=seed,dtype=torch.float32,device="cpu",base=cfg["rope_base"])
        pair=paired_parameter_check(gelu_model,swiglu_model,seed,cfg)
        param_counts=[sum(p.numel() for p in m.parameters()) for m in (gelu_model,swiglu_model)]
        if param_counts != [189376,189288]:
            raise RuntimeError("parameter budget mismatch")
        if any(m.final_norm.eps!=cfg["norm_epsilon"] for m in (gelu_model,swiglu_model)):
            raise RuntimeError("epsilon differs")
        pair["arms"]={}
        for name,model in (("gqa_gelu",gelu_model),("gqa_swiglu",swiglu_model)):
            opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],betas=tuple(cfg["betas"]),
                                  eps=cfg["eps"],weight_decay=cfg["weight_decay"],foreach=False,fused=False)
            history=[{"epoch":0,"train_eval":evaluate_classical(model,batches("train")),
                      "val_eval":evaluate_classical(model,batches("val"))}]
            online=[]
            n=param_counts[0 if name=="gqa_gelu" else 1]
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
        if pair["arms"]["gqa_gelu"]!=baseline_by_seed[seed]:
            raise RuntimeError("CH14 GQA GELU baseline replay differs")
        pair["baseline_ch14_gqa_history_exact"]=True
        a,b=pair["arms"]["gqa_gelu"],pair["arms"]["gqa_swiglu"]
        pair["final_delta_swiglu_minus_gelu"]={
            "train_nll":b["evaluations"][-1]["train_eval"]["mean_nll"]-a["evaluations"][-1]["train_eval"]["mean_nll"],
            "val_nll":b["evaluations"][-1]["val_eval"]["mean_nll"]-a["evaluations"][-1]["val_eval"]["mean_nll"],
            "mean_preclip_norm":b["gradient_summary"]["mean_preclip_norm"]-a["gradient_summary"]["mean_preclip_norm"],
            "max_preclip_norm":b["gradient_summary"]["max_preclip_norm"]-a["gradient_summary"]["max_preclip_norm"],
            "clipped_steps":b["gradient_summary"]["clipped_steps"]-a["gradient_summary"]["clipped_steps"]}
        runs.append(pair)
    delta={k:[r["final_delta_swiglu_minus_gelu"][k] for r in runs] for k in runs[0]["final_delta_swiglu_minus_gelu"]}
    descriptive={k:{"values":v,"mean":statistics.mean(v),"sample_stdev":statistics.stdev(v),
                    "min":min(v),"max":max(v)} for k,v in delta.items()}
    arm_summary={}
    for name in ("gqa_gelu","gqa_swiglu"):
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
    return {"pairs":runs,"all_ch14_gqa_baseline_histories_exact":True,"arm_descriptive_summary":arm_summary,
            "paired_final_delta_swiglu_minus_gelu":descriptive,"total_optimizer_steps":total_steps,
            "total_target_exposures":total_exposures,
            "caveat":"Only 3 seeds, 2 epochs/30 steps per arm, one tiny dataset and model; descriptive probe, not evidence of general superiority, no inferential statistic, no checkpoint or model selection."}


def run(output_dir: Path):
    raw=CONFIG.read_bytes()
    if sha256(raw).hexdigest()!=CONFIG_SHA256:
        raise ValueError("configuration changed; declare new experiment")
    cfg=json.loads(raw)
    if cfg["data_contract_sha256"]!=CONTRACT_SHA256 or sha256((ROOT/"configs/model/ch10_classical.json").read_bytes()).hexdigest()!=cfg["ch10_model_config_sha256"]:
        raise ValueError("frozen contract/model configuration mismatch")
    if sha256((ROOT/"configs/tensor/ch14.json").read_bytes()).hexdigest()!=cfg["ch14_config_sha256"]:
        raise ValueError("frozen CH14 experiment configuration mismatch")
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
    report={"format":"arabic_llm.ch15_report","version":1,"status":"PASS","config":cfg,
            "config_sha256":CONFIG_SHA256,"artifact_sha256":dict(data.hashes),
            "environment":{"python":sys.version.split()[0],"torch":torch.__version__,"device":"cpu",
                           "training_dtype":"float32","torch_threads":cfg["torch_threads"],"deterministic_algorithms":True},
            "reference_parity":parity(cfg),"theoretical_budget":budget(config,cfg),
            "actual_train_first_batch":first_probe(cfg,train,config),
            "matched_ablation":train_pairs(cfg,train,val,config)}
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/"ch15_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    fields=["seed","arm","epoch","parameters","train_nll","val_nll","train_perplexity","val_perplexity","train_accuracy","val_accuracy",
            "online_train_nll","optimizer_steps","target_exposures","gradient_norm_mean","gradient_norm_max","clipped_steps"]
    with (output_dir/"ch15_ablation_history.csv").open("w",encoding="utf-8",newline="") as stream:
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
    print("PASS matched near-budget FFN ablation 180 steps/6 runs; no checkpoint",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    run(parser.parse_args().output_dir)
