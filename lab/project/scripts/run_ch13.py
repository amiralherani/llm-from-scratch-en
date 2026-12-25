"""CH13: RoPE scalar reference + matched, train-only position-encoding probe."""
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

from arabic_llm.classical_decoder import ClassicalConfig
from arabic_llm.classical_training import evaluate_classical, train_classical_epoch
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from arabic_llm.rmsnorm_ablation import RMSNormAblation
from arabic_llm.rope import RotaryEmbedding
from arabic_llm.rope_attention import RoPECausalMultiHeadAttention
from arabic_llm.rope_decoder import RoPEDecoderLM
from run_ch11 import make_batches

CONFIG = ROOT / "configs/tensor/ch13.json"
CONFIG_SHA256 = "72be71536c6be01ba3d9ab8c457bd07c1925cdbde7cb61e403ab5dd7829e2999"


def compare(a, b, *, atol, rtol):
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    ad,bd = a.detach().double(),b.detach().double()
    if not (torch.isfinite(ad).all() and torch.isfinite(bd).all()):
        raise RuntimeError("nonfinite comparison")
    return {"shape":list(a.shape),"dtype":str(a.dtype),"atol":atol,"rtol":rtol,
            "max_abs_error":(ad-bd).abs().max().item(),"allclose":True}


def scalar_rotation(x, offset, base):
    """An independent reference: 2x2 rotation matrices built with math, then row multiplication."""
    t,d=x.shape[-2:]
    matrices=[]
    for p in range(offset,offset+t):
        row=[]
        for i in range(d//2):
            angle=p*base**(-2*i/d)
            c,s=math.cos(angle),math.sin(angle)
            row.append([[c,s],[-s,c]])
        matrices.append(row)
    m=torch.tensor(matrices,dtype=torch.float64,device=x.device)
    v=x.double().reshape(*x.shape[:-1],d//2,2)
    y=torch.einsum("bhtki,tkij->bhtkj",v,m)
    return y.reshape(x.shape).to(x.dtype)


def parity(cfg):
    rng=torch.Generator().manual_seed(12345)
    x0=torch.randn(cfg["parity_shape"],generator=rng,dtype=torch.float64)
    x0[0,0,0]=0
    dy0=torch.randn(x0.shape,generator=rng,dtype=torch.float64)
    base=cfg["rope_base"]
    out={}
    for dn in ("float64","float32"):
        dt=getattr(torch,dn)
        tol=cfg["parity_tolerances"][dn]
        for offset in (0,cfg["probe_offset"]):
            x=x0.to(dt).detach().clone().requires_grad_()
            xr=x.detach().clone().requires_grad_()
            rope=RotaryEmbedding(x.shape[-1],cfg["model"]["max_context"],base=base)
            y=rope(x,offset=offset)
            yr=scalar_rotation(xr,offset,base)
            ag=torch.autograd.grad(y,x,dy0.to(dt))[0]
            rg=torch.autograd.grad(yr,xr,dy0.to(dt))[0]
            checks={"output":compare(y,yr,**tol),"input_gradient":compare(ag,rg,**tol),
                    "norm":compare(y.square().sum(-1),x.square().sum(-1),**tol)}
            out[f"{dn}_offset_{offset}"]=checks
            print(f"PASS RoPE {dn} offset={offset}: output={checks['output']['max_abs_error']:.9g}, "
                  f"input_grad={checks['input_gradient']['max_abs_error']:.9g}",flush=True)
    return out


def properties(cfg):
    base=cfg["rope_base"]
    rope=RotaryEmbedding(8,cfg["model"]["max_context"],base=base)
    rng=torch.Generator().manual_seed(235)
    x=torch.randn(1,2,7,8,generator=rng,dtype=torch.float64)
    q,k=[torch.randn(1,2,1,8,generator=rng,dtype=torch.float64) for _ in range(2)]
    p,j,shift=3,9,11
    # (R_p q)^T(R_j k) = q^T R_{j-p} k; a shared absolute shift does not change the product.
    dot=(rope(q,offset=p)*rope(k,offset=j)).sum(-1)
    dot_rel=(q*rope(k,offset=j-p)).sum(-1)
    dot_shift=(rope(q,offset=p+shift)*rope(k,offset=j+shift)).sum(-1)
    tol={"atol":1e-12,"rtol":1e-12}
    pos0=compare(rope(x[:,:,:1],offset=0),x[:,:,:1],**tol)
    offset_slice=compare(rope(x[:,:,2:5],offset=2),rope(x)[:,:,2:5],**tol)
    return {"query_position":p,"key_position":j,"common_position_shift":shift,
            "relative_dot":compare(dot,dot_rel,**tol),"common_shift_dot":compare(dot,dot_shift,**tol),
            "position_zero_identity":pos0,"offset_slice":offset_slice,
            "rotary_parameter_count":sum(p.numel() for p in rope.parameters()),
            "note":"Adjacent pairs; relative dot-product identity at tested positions only; not length-extrapolation evidence."}


def reference_attention(attention, x, mask, offset, base, *, rotate_v=False):
    """An independent reference for the rotation and softmax; the projections use the same weights."""
    b,t,d=x.shape
    h=attention.num_heads
    dh=d//h
    q,k,v=attention.qkv(x)
    q,k,v=[a.reshape(b,t,h,dh).transpose(1,2) for a in (q,k,v)]
    qr,kr=[scalar_rotation(a,offset,base) for a in (q,k)]
    vr=scalar_rotation(v,offset,base) if rotate_v else v
    scores=(qr@kr.transpose(-2,-1))/math.sqrt(dh)
    pos=torch.arange(t,device=x.device)
    keep=(pos[:,None]>=pos[None,:])[None,None] & mask[:,None,:,None] & mask[:,None,None,:]
    masked=scores.masked_fill(~keep,float("-inf"))
    # no softmax over a fully -inf row: the padding row is zeroed explicitly.
    has_key=keep.any(-1,keepdim=True)
    safe=torch.where(has_key,masked,torch.zeros_like(masked))
    weights=torch.softmax(safe,dim=-1).masked_fill(~keep,0)
    values=weights@vr
    out=values.transpose(1,2).reshape(b,t,d)@attention.out_weight.T
    return out.masked_fill(~mask[:,:,None],0),weights,(q,k,v)


def first_probe(cfg, train, config):
    batch=next(make_batches(train,vocab_size=config.vocab_size,batch_size=cfg["probe_batch_size"],max_context=config.max_context))
    model=RoPEDecoderLM(config,seed=cfg["seeds"][0],dtype=torch.float32,device="cpu",base=cfg["rope_base"])
    attention=model.blocks[0].attention
    if not isinstance(attention,RoPECausalMultiHeadAttention):
        raise RuntimeError("model does not use RoPE attention")
    offset=cfg["probe_offset"]
    base=cfg["rope_base"]
    mask=batch.valid_mask
    tol={"atol":8e-6,"rtol":3e-5}
    with torch.no_grad():
        embedding=model.token_embedding(batch.input_ids).masked_fill(~mask[...,None],0)
        x=model.blocks[0].norm1(embedding)
        out,w=attention(x,valid_mask=mask,offset=offset)
        yr,wr,qkv=reference_attention(attention,x,mask,offset,base)
        rotated_v,_,_=reference_attention(attention,x,mask,offset,base,rotate_v=True)
        shifted_out,shifted_w=attention(x,valid_mask=mask,offset=0)
        cut=x.size(1)//2
        mutated=x.clone()
        mutated[:,cut:]=torch.where(mask[:,cut:,None],mutated[:,cut:]+0.7,mutated[:,cut:])
        future_out,future_w=attention(mutated,valid_mask=mask,offset=offset)
        prefix_out,prefix_w=attention(x[:,:cut],valid_mask=mask[:,:cut],offset=offset)
        logits=model(batch.input_ids,valid_mask=mask)
        shorter=model(batch.input_ids[:,:cut],valid_mask=mask[:,:cut])
    if list(x.shape)!=[4,108,64] or int(mask.sum())!=403 or int((~mask).sum())!=29:
        raise RuntimeError("unexpected frozen first batch")
    b,h,t,dh=qkv[0].shape
    if list(qkv[0].shape)!=[4,4,108,16] or any(q.shape!=qkv[0].shape for q in qkv):
        raise RuntimeError("unexpected Q/K/V")
    if list(w.shape)!=[4,4,108,108] or list(logits.shape)!=[4,108,768]:
        raise RuntimeError("unexpected attention or logits shape")
    forbidden=(~mask[:,None,:,None] | ~mask[:,None,None,:] |
               torch.ones(t,t,dtype=torch.bool).triu(1)[None,None]).expand_as(w)
    forbidden_w=int(torch.count_nonzero(w.masked_select(forbidden)))
    gout=int(torch.count_nonzero(out[~mask]))
    glog=int(torch.count_nonzero(logits[~mask]))
    delta_v=float((rotated_v-yr).abs().max())
    if forbidden_w or gout or glog or delta_v<=1e-5:
        raise RuntimeError("mask violation or insufficient V-rotation contrast")
    result={"input_shape":list(x.shape),"qkv_shape":list(qkv[0].shape),"attention_weight_shape":list(w.shape),
            "attention_output_shape":list(out.shape),"logits_shape":list(logits.shape),
            "valid_targets":403,"padded":29,"offset":offset,
            "manual_unrotated_v_output":compare(out,yr,**tol),
            "manual_weight_reference":compare(w,wr,**tol),
            "incorrect_rotated_v_max_difference":delta_v,
            "common_shift_attention_output":compare(out,shifted_out,**tol),
            "common_shift_attention_weights":compare(w,shifted_w,**tol),
            "future_mutation_prefix_output":compare(out[:,:cut],future_out[:,:cut],**tol),
            "future_mutation_prefix_weights":compare(w[:,:,:cut,:cut],future_w[:,:,:cut,:cut],**tol),
            "prefix_attention_output":compare(out[:,:cut],prefix_out,**tol),
            "prefix_attention_weights":compare(w[:,:,:cut,:cut],prefix_w,**tol),
            "prefix_logits":compare(logits[:,:cut],shorter,**tol),
            "forbidden_weight_nonzero_count":forbidden_w,
            "pad_output_nonzero_count":gout,"pad_logit_nonzero_count":glog,
            "note":"Actual CH04 train batch, Q/K rotated, V not rotated. Offset probe at attention primitive, model prefix starts at 0."}
    print(f"PASS frozen batch [4,108,64] -> [4,4,108,16] -> weights [4,4,108,108]; "
          f"manual output error={result['manual_unrotated_v_output']['max_abs_error']:.9g}",flush=True)
    return result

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
        absolute=RMSNormAblation(config,seed=seed,dtype=torch.float32,device="cpu")
        rope=RoPEDecoderLM(config,seed=seed,dtype=torch.float32,device="cpu",base=cfg["rope_base"])
        abs_params=dict(absolute.named_parameters())
        rope_params=dict(rope.named_parameters())
        abs_only=sorted(set(abs_params)-set(rope_params))
        rope_only=sorted(set(rope_params)-set(abs_params))
        shared=sorted(set(abs_params)&set(rope_params))
        if rope_only or abs_only!=["position_weight"]:
            raise RuntimeError("not an isolated positional encoding variant")
        if not all(torch.equal(abs_params[k],rope_params[k]) for k in shared):
            raise RuntimeError("common initial parameters differ")
        param_counts=[sum(p.numel() for p in m.parameters()) for m in (absolute,rope)]
        if param_counts != [205760,197568]:
            raise RuntimeError("parameter budget mismatch")
        if any(m.final_norm.eps!=cfg["norm_epsilon"] for m in (absolute,rope)):
            raise RuntimeError("epsilon differs")
        pair={"seed":seed,"common_initial_tensors":len(shared),"common_initial_elements":param_counts[1],
              "shared_initial_parameters_bit_identical":True,"absolute_only_parameter_names":abs_only,
              "arms":{}}
        for name,model in (("rms_absolute",absolute),("rms_rope",rope)):
            opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],betas=tuple(cfg["betas"]),
                                  eps=cfg["eps"],weight_decay=cfg["weight_decay"],foreach=False,fused=False)
            history=[{"epoch":0,"train_eval":evaluate_classical(model,batches("train")),
                      "val_eval":evaluate_classical(model,batches("val"))}]
            online=[]
            n=param_counts[0 if name=="rms_absolute" else 1]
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
        a,b=pair["arms"]["rms_absolute"],pair["arms"]["rms_rope"]
        pair["final_delta_rope_minus_absolute"]={
            "train_nll":b["evaluations"][-1]["train_eval"]["mean_nll"]-a["evaluations"][-1]["train_eval"]["mean_nll"],
            "val_nll":b["evaluations"][-1]["val_eval"]["mean_nll"]-a["evaluations"][-1]["val_eval"]["mean_nll"],
            "mean_preclip_norm":b["gradient_summary"]["mean_preclip_norm"]-a["gradient_summary"]["mean_preclip_norm"],
            "max_preclip_norm":b["gradient_summary"]["max_preclip_norm"]-a["gradient_summary"]["max_preclip_norm"],
            "clipped_steps":b["gradient_summary"]["clipped_steps"]-a["gradient_summary"]["clipped_steps"]}
        runs.append(pair)
    delta={k:[r["final_delta_rope_minus_absolute"][k] for r in runs] for k in runs[0]["final_delta_rope_minus_absolute"]}
    descriptive={k:{"values":v,"mean":statistics.mean(v),"sample_stdev":statistics.stdev(v),
                    "min":min(v),"max":max(v)} for k,v in delta.items()}
    arm_summary={}
    for name in ("rms_absolute","rms_rope"):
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
            "paired_final_delta_rope_minus_absolute":descriptive,"total_optimizer_steps":total_steps,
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
    report={"format":"arabic_llm.ch13_report","version":1,"status":"PASS","config":cfg,
            "config_sha256":CONFIG_SHA256,"artifact_sha256":dict(data.hashes),
            "environment":{"python":sys.version.split()[0],"torch":torch.__version__,"device":"cpu",
                           "training_dtype":"float32","torch_threads":cfg["torch_threads"],"deterministic_algorithms":True},
            "reference_parity":parity(cfg),"rotation_properties":properties(cfg),
            "actual_train_first_batch":first_probe(cfg,train,config),
            "matched_ablation":train_pairs(cfg,train,val,config)}
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/"ch13_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    fields=["seed","arm","epoch","parameters","train_nll","val_nll","train_perplexity","val_perplexity","train_accuracy","val_accuracy",
            "online_train_nll","optimizer_steps","target_exposures","gradient_norm_mean","gradient_norm_max","clipped_steps"]
    with (output_dir/"ch13_ablation_history.csv").open("w",encoding="utf-8",newline="") as stream:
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
    print("PASS matched position ablation 180 steps/6 runs; no checkpoint",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    run(parser.parse_args().output_dir)
