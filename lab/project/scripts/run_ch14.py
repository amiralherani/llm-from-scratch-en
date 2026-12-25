"""CH14: explicit K/V repetition reference + paired K/V-head ablation."""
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
from arabic_llm.rope_decoder import RoPEDecoderLM
from run_ch11 import make_batches
from run_ch13 import scalar_rotation
from arabic_llm.gqa_attention import GQACausalAttention
from arabic_llm.gqa_decoder import GQADecoderLM

CONFIG = ROOT / "configs/tensor/ch14.json"
CONFIG_SHA256 = "aa5154b4dfed9adb641b125ed8070efba6eaa8c815f50bd9f9f894f430b75500"


def compare(a, b, *, atol, rtol):
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    ad,bd = a.detach().double(),b.detach().double()
    if not (torch.isfinite(ad).all() and torch.isfinite(bd).all()):
        raise RuntimeError("nonfinite comparison")
    return {"shape":list(a.shape),"dtype":str(a.dtype),"atol":atol,"rtol":rtol,
            "max_abs_error":(ad-bd).abs().max().item(),"allclose":True}


def reference_attention(attention, x, mask, offset, base):
    """An explicit reference: projections, scalar rotation, repeated K/V, then an independent softmax."""
    b,t,d=x.shape
    h,hk,dh=attention.num_heads,attention.num_kv_heads,attention.head_dim
    q=(x@attention.qkv.q_weight.T).reshape(b,t,h,dh).transpose(1,2)
    k=(x@attention.qkv.k_weight.T).reshape(b,t,hk,dh).transpose(1,2)
    v=(x@attention.qkv.v_weight.T).reshape(b,t,hk,dh).transpose(1,2)
    # the repetition here is a teaching reference only; it is not the main GQA path.
    qr=scalar_rotation(q,offset,base)
    kr=scalar_rotation(k,offset,base).repeat_interleave(h//hk,dim=1)
    vr=v.repeat_interleave(h//hk,dim=1)
    scores=(qr@kr.transpose(-2,-1))/math.sqrt(dh)
    pos=torch.arange(t,device=x.device)
    keep=(pos[:,None]>=pos[None,:])[None,None] & mask[:,None,:,None] & mask[:,None,None,:]
    masked=scores.masked_fill(~keep,float("-inf"))
    safe=torch.where(keep.any(-1,keepdim=True),masked,torch.zeros_like(masked))
    weights=torch.softmax(safe,dim=-1).masked_fill(~keep,0.0)
    out=(weights@vr).transpose(1,2).reshape(b,t,d)@attention.out_weight.T
    return out.masked_fill(~mask[:,:,None],0.0),weights,(q,k,v)


def parity(cfg):
    rng=torch.Generator().manual_seed(12345)
    b,t,d=cfg["parity_shape"]
    h=cfg["model"]["num_heads"]
    x0=torch.randn(b,t,d,generator=rng,dtype=torch.float64)
    dy0=torch.randn(b,t,d,generator=rng,dtype=torch.float64)
    dw0=torch.randn(b,h,t,t,generator=rng,dtype=torch.float64)
    # a fully padded row and an example with inner padding positions.
    mask=torch.tensor([[True,False,True,True,False,True,True],[False]*7])
    assert mask.shape==(b,t)
    out={}
    for dn in ("float64","float32"):
        dt=getattr(torch,dn)
        tol=cfg["parity_tolerances"][dn]
        for hk in cfg["probe_kv_heads"]:
            attention=GQACausalAttention(d,h,hk,cfg["model"]["max_context"],base=cfg["rope_base"],
                                         seed=2026,dtype=dt,device="cpu")
            pmap=dict(attention.named_parameters())
            for offset in (0,cfg["probe_offset"]):
                x=x0.to(dt).detach().clone().requires_grad_()
                xr=x.detach().clone().requires_grad_()
                y,w=attention(x,valid_mask=mask,offset=offset)
                yr,wr,qkv=reference_attention(attention,xr,mask,offset,cfg["rope_base"])
                dy,dw=dy0.to(dt),dw0.to(dt)
                # a VJP test on both the attention output and the weights.
                ag=torch.autograd.grad((y,w),(x,*pmap.values()),(dy,dw))
                rg=torch.autograd.grad((yr,wr),(xr,*pmap.values()),(dy,dw))
                grads={name:compare(a,r,**tol) for name,a,r in zip(["input",*pmap],ag,rg)}
                checks={"output":compare(y,yr,**tol),"weights":compare(w,wr,**tol),
                        "gradients":grads,"qkv_shapes":[list(v.shape) for v in qkv]}
                if list(y.shape)!=[b,t,d] or list(w.shape)!=[b,h,t,t]:
                    raise RuntimeError("unexpected attention shape")
                if torch.count_nonzero(y[~mask]) or torch.count_nonzero(w[1]):
                    raise RuntimeError("pad masking violated")
                out[f"{dn}_kv{hk}_offset{offset}"]=checks
                err=max(v["max_abs_error"] for v in grads.values())
                print(f"PASS {dn} Hkv={hk} offset={offset}: output={checks['output']['max_abs_error']:.9g} grad_max={err:.9g}",flush=True)
    return out


def paired_parameter_check(mha,gqa,seed,cfg):
    """All parameters with the same shapes match; the reduced K/V are the first heads of the groups."""
    old,new=dict(mha.named_parameters()),dict(gqa.named_parameters())
    if set(old)!=set(new):
        raise RuntimeError("parameter names differ")
    h,hk=mha.config.num_heads,cfg["num_kv_heads"]
    d=mha.config.embedding_dim; dh=d//h
    chosen=list(range(0,h,h//hk))
    idx=[j*dh+i for j in chosen for i in range(dh)]
    common,changed=[],[]
    for k,p in new.items():
        if p.shape==old[k].shape:
            if not torch.equal(p,old[k]):
                raise RuntimeError(f"common initial parameter differs: {k}")
            common.append(k)
        else:
            if not k.endswith((".qkv.k_weight",".qkv.v_weight")):
                raise RuntimeError(f"unexpected resized parameter: {k}")
            if not torch.equal(p,old[k][idx]):
                raise RuntimeError(f"incorrect reduced projection initialization: {k}")
            changed.append(k)
    if len(changed)!=2*mha.config.num_layers:
        raise RuntimeError("unexpected resized tensor count")
    return {"seed":seed,"common_initial_tensors":len(common),
            "common_initial_elements":sum(new[k].numel() for k in common),
            "shared_initial_parameters_bit_identical":True,
            "resized_parameter_names":sorted(changed),"retained_key_value_head_indices":chosen,
            "reduced_initial_parameters_exact_slices":True,
            "initialization_policy":"first MHA K/V head of each contiguous query group, not trained-weight conversion"}

def budget(config):
    d,h,l,dh=config.embedding_dim,config.num_heads,config.num_layers,config.embedding_dim//config.num_heads
    models=[]
    for hk,expected in ((4,197568),(2,189376),(1,185280)):
        model=GQADecoderLM(config,num_kv_heads=hk)
        count=sum(p.numel() for p in model.parameters())
        if count!=expected:
            raise RuntimeError("budget mismatch")
        models.append({"num_query_heads":h,"num_key_value_heads":hk,"group_size":h//hk,
                       "parameters":count,"fp32_weight_bytes":count*4,
                       "attention_parameters_per_layer":2*d*d+2*d*hk*dh,
                       "theoretical_kv_elements_per_token_all_layers":2*hk*dh*l,
                       "theoretical_kv_bytes_per_token_fp32":2*hk*dh*l*4,
                       "theoretical_kv_bytes_at_context_fp32_batch1":2*hk*dh*l*4*config.max_context,
                       "theoretical_kv_bytes_at_context_fp16_batch1":2*hk*dh*l*2*config.max_context})
    return {"models":models,"note":"KV Cache numbers are hypothetical dense storage only; no cache implemented. Attention score shape [B,Hq,T,T] unchanged. No runtime, peak memory or CUDA benchmark."}


def first_probe(cfg,train,config):
    batch=next(make_batches(train,vocab_size=config.vocab_size,batch_size=cfg["probe_batch_size"],max_context=config.max_context))
    mha=RoPEDecoderLM(config,base=cfg["rope_base"],seed=cfg["seeds"][0])
    mask=batch.valid_mask
    cut=mask.shape[1]//2
    offset=cfg["probe_offset"]
    tol={"atol":1e-5,"rtol":5e-5}
    results={}
    for hk in cfg["probe_kv_heads"]:
        model=GQADecoderLM(config,num_kv_heads=hk,base=cfg["rope_base"],seed=cfg["seeds"][0])
        attention=model.blocks[0].attention
        with torch.no_grad():
            embedding=model.token_embedding(batch.input_ids).masked_fill(~mask[...,None],0)
            x=model.blocks[0].norm1(embedding)
            out,w=attention(x,valid_mask=mask,offset=offset)
            yr,wr,qkv=reference_attention(attention,x,mask,offset,cfg["rope_base"])
            shifted,sw=attention(x,valid_mask=mask,offset=0)
            mutated=x.clone()
            mutated[:,cut:]=torch.where(mask[:,cut:,None],mutated[:,cut:]+0.7,mutated[:,cut:])
            future,fw=attention(mutated,valid_mask=mask,offset=offset)
            prefix,pw=attention(x[:,:cut],valid_mask=mask[:,:cut],offset=offset)
            logits=model(batch.input_ids,valid_mask=mask)
            shorter=model(batch.input_ids[:,:cut],valid_mask=mask[:,:cut])
        if list(x.shape)!=[4,108,64] or int(mask.sum())!=403 or int((~mask).sum())!=29:
            raise RuntimeError("unexpected first frozen batch")
        h,t,dh=config.num_heads,mask.size(1),config.embedding_dim//config.num_heads
        if any(list(a.shape)!=[4,heads,t,dh] for a,heads in zip(qkv,[h,hk,hk])):
            raise RuntimeError("unexpected Q/K/V shape")
        if list(w.shape)!=[4,h,t,t] or list(logits.shape)!=[4,t,768]:
            raise RuntimeError("unexpected attention/logits shape")
        forbidden=(~mask[:,None,:,None] | ~mask[:,None,None,:] |
                   torch.ones(t,t,dtype=torch.bool).triu(1)[None,None]).expand_as(w)
        wi=int(torch.count_nonzero(w.masked_select(forbidden)))
        oi=int(torch.count_nonzero(out[~mask]))
        li=int(torch.count_nonzero(logits[~mask]))
        if wi or oi or li:
            raise RuntimeError("mask violation")
        checks={"input_shape":list(x.shape),"qkv_shapes":[list(a.shape) for a in qkv],
                "weights_shape":list(w.shape),"logits_shape":list(logits.shape),
                "valid_targets":403,"padded":29,"offset":offset,
                "repeated_reference_output":compare(out,yr,**tol),
                "repeated_reference_weights":compare(w,wr,**tol),
                "common_offset_output":compare(out,shifted,**tol),
                "common_offset_weights":compare(w,sw,**tol),
                "future_mutation_prefix_output":compare(out[:,:cut],future[:,:cut],**tol),
                "future_mutation_prefix_weights":compare(w[:,:,:cut,:cut],fw[:,:,:cut,:cut],**tol),
                "prefix_attention_output":compare(out[:,:cut],prefix,**tol),
                "prefix_attention_weights":compare(w[:,:,:cut,:cut],pw,**tol),
                "prefix_logits":compare(logits[:,:cut],shorter,**tol),
                "forbidden_weights_nonzero":wi,"pad_output_nonzero":oi,"pad_logits_nonzero":li}
        if hk==h:
            with torch.no_grad():
                mha_logits=mha(batch.input_ids,valid_mask=mask)
                mo,mw=mha.blocks[0].attention(x,valid_mask=mask,offset=offset)
            if any(not torch.equal(p,dict(mha.named_parameters())[n]) for n,p in model.named_parameters()):
                raise RuntimeError("equal-head parameter parity failure")
            checks["ch13_mha_output"]=compare(out,mo,**tol)
            checks["ch13_mha_weights"]=compare(w,mw,**tol)
            checks["ch13_mha_logits"]=compare(logits,mha_logits,**tol)
            checks["ch13_mha_initial_params_exact"]=True
        results[f"kv{hk}"]=checks
        print(f"PASS frozen train Hkv={hk}: Q={qkv[0].shape}, K/V={qkv[1].shape}, max error={checks['repeated_reference_output']['max_abs_error']:.9g}",flush=True)
    return results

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
        mha_model=RoPEDecoderLM(config,seed=seed,dtype=torch.float32,device="cpu",base=cfg["rope_base"])
        gqa_model=GQADecoderLM(config,num_kv_heads=cfg["num_kv_heads"],seed=seed,dtype=torch.float32,device="cpu",base=cfg["rope_base"])
        pair=paired_parameter_check(mha_model,gqa_model,seed,cfg)
        param_counts=[sum(p.numel() for p in m.parameters()) for m in (mha_model,gqa_model)]
        if param_counts != [197568,189376]:
            raise RuntimeError("parameter budget mismatch")
        if any(m.final_norm.eps!=cfg["norm_epsilon"] for m in (mha_model,gqa_model)):
            raise RuntimeError("epsilon differs")
        pair["arms"]={}
        for name,model in (("rope_mha",mha_model),("rope_gqa",gqa_model)):
            opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],betas=tuple(cfg["betas"]),
                                  eps=cfg["eps"],weight_decay=cfg["weight_decay"],foreach=False,fused=False)
            history=[{"epoch":0,"train_eval":evaluate_classical(model,batches("train")),
                      "val_eval":evaluate_classical(model,batches("val"))}]
            online=[]
            n=param_counts[0 if name=="rope_mha" else 1]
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
        a,b=pair["arms"]["rope_mha"],pair["arms"]["rope_gqa"]
        pair["final_delta_gqa_minus_mha"]={
            "train_nll":b["evaluations"][-1]["train_eval"]["mean_nll"]-a["evaluations"][-1]["train_eval"]["mean_nll"],
            "val_nll":b["evaluations"][-1]["val_eval"]["mean_nll"]-a["evaluations"][-1]["val_eval"]["mean_nll"],
            "mean_preclip_norm":b["gradient_summary"]["mean_preclip_norm"]-a["gradient_summary"]["mean_preclip_norm"],
            "max_preclip_norm":b["gradient_summary"]["max_preclip_norm"]-a["gradient_summary"]["max_preclip_norm"],
            "clipped_steps":b["gradient_summary"]["clipped_steps"]-a["gradient_summary"]["clipped_steps"]}
        runs.append(pair)
    delta={k:[r["final_delta_gqa_minus_mha"][k] for r in runs] for k in runs[0]["final_delta_gqa_minus_mha"]}
    descriptive={k:{"values":v,"mean":statistics.mean(v),"sample_stdev":statistics.stdev(v),
                    "min":min(v),"max":max(v)} for k,v in delta.items()}
    arm_summary={}
    for name in ("rope_mha","rope_gqa"):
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
            "paired_final_delta_gqa_minus_mha":descriptive,"total_optimizer_steps":total_steps,
            "total_target_exposures":total_exposures,
            "caveat":"Only 3 seeds, 2 epochs/30 steps per arm, one tiny dataset and model; descriptive probe, not evidence of general superiority, no inferential statistic, no checkpoint or model selection."}


def run(output_dir: Path):
    raw=CONFIG.read_bytes()
    if sha256(raw).hexdigest()!=CONFIG_SHA256:
        raise ValueError("configuration changed; declare new experiment")
    cfg=json.loads(raw)
    if cfg["data_contract_sha256"]!=CONTRACT_SHA256 or sha256((ROOT/"configs/model/ch10_classical.json").read_bytes()).hexdigest()!=cfg["ch10_model_config_sha256"]:
        raise ValueError("frozen contract/model configuration mismatch")
    if sha256((ROOT/"configs/tensor/ch13.json").read_bytes()).hexdigest()!=cfg["ch13_config_sha256"]:
        raise ValueError("frozen CH13 experiment configuration mismatch")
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
    report={"format":"arabic_llm.ch14_report","version":1,"status":"PASS","config":cfg,
            "config_sha256":CONFIG_SHA256,"artifact_sha256":dict(data.hashes),
            "environment":{"python":sys.version.split()[0],"torch":torch.__version__,"device":"cpu",
                           "training_dtype":"float32","torch_threads":cfg["torch_threads"],"deterministic_algorithms":True},
            "reference_parity":parity(cfg),"theoretical_budget":budget(config),
            "actual_train_first_batch":first_probe(cfg,train,config),
            "matched_ablation":train_pairs(cfg,train,val,config)}
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/"ch14_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    fields=["seed","arm","epoch","parameters","train_nll","val_nll","train_perplexity","val_perplexity","train_accuracy","val_accuracy",
            "online_train_nll","optimizer_steps","target_exposures","gradient_norm_mean","gradient_norm_max","clipped_steps"]
    with (output_dir/"ch14_ablation_history.csv").open("w",encoding="utf-8",newline="") as stream:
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
    print("PASS matched KV-head ablation 180 steps/6 runs; no checkpoint",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    run(parser.parse_args().output_dir)
