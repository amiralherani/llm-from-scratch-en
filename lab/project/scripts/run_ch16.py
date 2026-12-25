"""CH16: materialized model profiles and paired weight-tying experiment."""
from __future__ import annotations

import argparse
from dataclasses import replace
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

from arabic_llm.model_config import load_model_config
from arabic_llm.model_budget import parameter_counts, fp32_static_bytes
from arabic_llm.modern_decoder import ModernDecoderLM
from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.classical_training import masked_next_token_nll
from arabic_llm.tensor_batch import validate_batch
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from run_ch11 import make_batches

CONFIG = ROOT / "configs/tensor/ch16.json"
CONFIG_SHA256 = "b469bb118efec49e4cef21b11f8e88e88e36127ab0bc292a1ec472cea58d939e"


def compare(a, b, *, atol, rtol):
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise RuntimeError("nonfinite comparison")
    return {"max_abs_error": (a.detach().double()-b.detach().double()).abs().max().item(),
            "shape": list(a.shape), "dtype": str(a.dtype),
            "atol": atol, "rtol": rtol, "allclose": True}


def optimizer(model, cfg):
    params = list(model.parameters())
    if len(params) != len({id(p) for p in params}):
        raise RuntimeError("duplicate registered parameter in optimizer")
    return torch.optim.AdamW(params, lr=cfg["learning_rate"], betas=tuple(cfg["betas"]),
                             eps=cfg["eps"], weight_decay=cfg["weight_decay"], foreach=False, fused=False)


def check_count(model, cfg):
    params = list(model.named_parameters())
    declared = parameter_counts(cfg)["total"]
    observed = sum(p.numel() for _, p in params if p.requires_grad)
    if observed != declared or len({id(p) for _,p in params}) != len(params):
        raise RuntimeError("parameter count mismatch")
    if any("bias" in n for n,_ in params):
        raise RuntimeError("unexpected trainable linear bias")
    if cfg.tie_embeddings != (model.lm_head_weight is model.token_embedding.weight):
        raise RuntimeError("weight tying identity mismatch")
    if sum(v.numel() for v in model.state_dict().values()) != observed:
        raise RuntimeError("state_dict duplicates parameters or contains unexpected buffers")
    return {"expected":declared,"actual":observed,
            "parameter_tensors":len(params),"state_dict_entries":len(model.state_dict()),
            "weight_bytes_fp32":4*observed,"head_is_embedding":cfg.tie_embeddings,
            "parameter_budget":parameter_counts(cfg), "static_fp32_memory":fp32_static_bytes(cfg)}


def load_profiles(cfg):
    out={}
    for name, entry in cfg["profiles"].items():
        path=ROOT/entry["path"]
        if sha256(path.read_bytes()).hexdigest()!=entry["sha256"]:
            raise ValueError(f"frozen ModelConfig bytes changed: {name}")
        config=load_model_config(path,tokenizer_path=(ROOT/"artifacts/tokenizer_ch02.json")
                           if name.endswith("_frozen") else None)
        if parameter_counts(config)["total"]!=entry["expected_parameters"]:
            raise RuntimeError("profile budget mismatch")
        out[name]=config
    return out


def profile_probes(cfg, profiles, train):
    """A short physical test of each architecture; no training and no use of Test."""
    pad=ByteBPETokenizer.PAD_ID
    records={}
    for name, config in profiles.items():
        model=ModernDecoderLM(config,seed=cfg["seeds"][0],dtype=torch.float32,device="cpu",
                              base=cfg["rope_base"],eps=cfg["norm_epsilon"])
        counts=check_count(model,config)
        if config.binding_mode=="design_only":
            # V-1 was tested synthetically; no linguistic meaning and no claim about a tokenizer with V=8192.
            ids=torch.tensor([[ByteBPETokenizer.BOS_ID,config.vocab_size-1,1,pad]],dtype=torch.long)
            source="synthetic_design_only; no tokenizer"
        else:
            batch=next(make_batches(train,vocab_size=config.vocab_size,batch_size=1,max_context=config.context_length))
            ids=batch.input_ids[:,:cfg["reference_probe_length"]]
            source="prefix of first frozen CH04 train document"
        logits=model(ids)
        mask=ids.ne(pad)
        if list(logits.shape)!=[1,cfg["reference_probe_length"],config.vocab_size]:
            raise RuntimeError("unexpected profile logits shape")
        if not torch.isfinite(logits).all() or torch.count_nonzero(logits[~mask]):
            raise RuntimeError("invalid profile logits")
        loss=logits[mask].square().mean()
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("missing or nonfinite profile gradient")
        if not any(torch.count_nonzero(p.grad) for p in model.parameters()):
            raise RuntimeError("all profile gradients are zero")
        with torch.no_grad():
            prefix=model(ids[:,:2])
            full_prefix=logits[:,:2]
            err=compare(full_prefix,prefix,**cfg["parity_tolerances"]["float32"])
        records[name]={"config":config.to_dict(),**counts,
                       "input_shape":list(ids.shape),"input_ids":ids.tolist(),"input_source":source,
                       "logits_shape":list(logits.shape),"valid_positions":int(mask.sum()),
                       "dtype":str(logits.dtype),"device":str(logits.device),
                       "all_gradients_finite":True,"probe_mean_square":loss.item(),
                       "masked_logits_nonzero":0,"causal_prefix":err,
                       "optimizer_steps":0,
                       "policy":"actual untrained parameter allocation, short forward/backward; no peak-memory or speed measurement"}
        print(f"PASS {name} count={counts['actual']} logits={list(logits.shape)} prefix_max={err['max_abs_error']:.9g}",flush=True)
    return records


def fresh_pair(config,cfg,seed,dtype):
    tied=ModernDecoderLM(config,seed=seed,dtype=dtype,device="cpu",
                         base=cfg["rope_base"],eps=cfg["norm_epsilon"])
    untied_cfg=replace(config,tie_embeddings=False)
    untied=ModernDecoderLM(untied_cfg,seed=seed,dtype=dtype,device="cpu",
                           base=cfg["rope_base"],eps=cfg["norm_epsilon"])
    tied_counts=check_count(tied,config)
    untied_counts=check_count(untied,untied_cfg)
    if untied_counts["actual"]-tied_counts["actual"] != config.vocab_size*config.d_model:
        raise RuntimeError("untied output capacity mismatch")
    # set up the tie and untie it from the same function: copying the values, not sharing the parameter.
    with torch.no_grad():
        untied.lm_head_weight.copy_(tied.token_embedding.weight)
    tm,um=dict(tied.named_parameters()),dict(untied.named_parameters())
    if (not tm.keys()<=um.keys()
            or any(not torch.equal(p,um[n]) for n,p in tm.items())
            or not torch.equal(untied.lm_head_weight,tied.token_embedding.weight)
            or untied.lm_head_weight is untied.token_embedding.weight):
        raise RuntimeError("paired initialization mismatch")
    return tied,untied,{"seed":seed,"shared_tensor_values_bit_identical":True,
                       "common_initial_tensors":len(tm),
                       "common_initial_elements":sum(p.numel() for p in tm.values()),
                       "untied_head_copied_from_tied_embedding":True,
                       "parameter_counts":{"tied":tied_counts["actual"],"untied":untied_counts["actual"]},
                       "extra_untied_parameters":untied_counts["actual"]-tied_counts["actual"]}


def check_batch(model,batch):
    validate_batch(batch,max_context=model.config.context_length)
    if batch.vocab_size!=model.config.vocab_size or batch.input_ids.device!=model.token_embedding.weight.device:
        raise ValueError("batch configuration/device mismatch")
    logits=model(batch.input_ids,valid_mask=batch.valid_mask)
    nll_sum,count=masked_next_token_nll(logits,batch.labels)
    if count!=int(batch.valid_mask.sum()) or count<=0:
        raise RuntimeError("target count mismatch")
    return logits,nll_sum,count


def weight_tying_probe(cfg,config,train):
    """The equation dE_tied = dE_input + dE_output on a real batch."""
    tied,untied,init=fresh_pair(config,cfg,cfg["seeds"][0],torch.float64)
    batch=next(make_batches(train,vocab_size=config.vocab_size,batch_size=cfg["probe_batch_size"],
                            max_context=config.context_length))
    if list(batch.input_ids.shape)!=[4,108] or int(batch.valid_mask.sum())!=403:
        raise RuntimeError("frozen first batch mismatch")
    lt,st,nt=check_batch(tied,batch)
    lu,su,nu=check_batch(untied,batch)
    if nt!=nu:
        raise RuntimeError("target mismatch")
    tol=cfg["parity_tolerances"]["float64"]
    out=compare(lt,lu,**tol)
    l_t,l_u=st/nt,su/nu
    loss_cmp=compare(l_t,l_u,**tol)
    l_t.backward()
    l_u.backward()
    for model in (tied,untied):
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("gradient missing/nonfinite")
    eg=tied.token_embedding.weight.grad
    gi=untied.token_embedding.weight.grad
    go=untied.lm_head_weight.grad
    identity=compare(eg,gi+go,**tol)
    params_t=dict(tied.named_parameters())
    params_u=dict(untied.named_parameters())
    others={n:compare(p.grad,params_u[n].grad,**tol) for n,p in params_t.items()
            if p is not tied.token_embedding.weight}
    pad=ByteBPETokenizer.PAD_ID
    if torch.count_nonzero(gi[pad]) or not torch.count_nonzero(go[pad]):
        raise RuntimeError("PAD gradient contract violation")
    if torch.count_nonzero(lt[~batch.valid_mask]):
        raise RuntimeError("masked output violation")

    # check a single AdamW update from the same initial gradient on an independent reference copy.
    p=tied.token_embedding.weight
    old=p.detach().clone()
    reference_param=torch.nn.Parameter(old.clone())
    reference_param.grad=p.grad.detach().clone()
    reference_opt=torch.optim.AdamW([reference_param],lr=cfg["learning_rate"],
                        betas=tuple(cfg["betas"]),eps=cfg["eps"],weight_decay=cfg["weight_decay"],
                        foreach=False,fused=False)
    opt=optimizer(tied,cfg)
    occurrence=sum(q is p for group in opt.param_groups for q in group["params"])
    if occurrence!=1:
        raise RuntimeError("shared parameter appears more than once")
    # no clipping in this check: its aim is to compare the AdamW update itself, not a training step from the log.
    reference_opt.step()
    opt.step()
    compare_step=compare(p,reference_param,**tol)
    if not torch.count_nonzero(p.detach()!=old) or opt.state[p]["step"].item()!=1:
        raise RuntimeError("shared update did not occur exactly once")
    if p is not tied.lm_head_weight:
        raise RuntimeError("lost tying after update")
    if torch.count_nonzero(tied.token_embedding(torch.tensor([[pad]]))):
        raise RuntimeError("PAD input lookup became nonzero")
    print(f"PASS tying gradient identity on real batch max_abs={identity['max_abs_error']:.9g}; shared optimizer entries={occurrence}",flush=True)
    return {"input_shape":list(batch.input_ids.shape),"logits_shape":list(lt.shape),
            "valid_targets":nt,"padded":int((~batch.valid_mask).sum()),"dtype":str(lt.dtype),
            "initialization":init,"initial_logits":out,"initial_mean_nll":l_t.item(),"initial_loss":loss_cmp,
            "shared_gradient_equals_sum":identity,"other_parameter_gradients":others,
            "other_gradient_max_abs":max(x["max_abs_error"] for x in others.values()),
            "input_embedding_gradient_norm":float(gi.norm()),"output_head_gradient_norm":float(go.norm()),
            "tied_embedding_gradient_norm":float(eg.norm()),
            "pad_input_gradient_norm":float(gi[pad].norm()),"pad_output_gradient_norm":float(go[pad].norm()),
            "pad_tied_gradient_norm":float(eg[pad].norm()),
            "shared_parameter_optimizer_occurrences":occurrence,"shared_adamw_state_step":1,
            "changed_shared_elements":int(torch.count_nonzero(p.detach()!=old)),
            "shared_update_reference":compare_step,"pad_input_lookup_zero_after_update":True,
            "pad_weight_row_norm_after_update":float(p[pad].detach().norm()),
            "gradient_clip_for_identity_probe":None,"optimizer_steps":1,
            "policy":"isolated diagnostic one-step in fresh local instance; not included in paired training history; no checkpoint"}


@torch.no_grad()
def evaluate(model,batches):
    """The mean NLL weighted by the number of targets, not the mean over batches."""
    modes=[(m,m.training) for m in model.modules()]
    model.eval()
    total=0
    correct=0
    losses=[]
    try:
        for batch in batches:
            logits,nll,count=check_batch(model,batch)
            losses.append(float(nll.item()))
            total+=count
            correct+=int((logits.argmax(-1)[batch.valid_mask]==batch.labels[batch.valid_mask]).sum())
        if total<=0:
            raise RuntimeError("empty evaluation")
        nll_sum=math.fsum(losses)
        mean=nll_sum/total
        perplexity=math.exp(mean)
        if not math.isfinite(perplexity):
            raise RuntimeError("nonfinite perplexity")
        return {"nll_sum":nll_sum,"target_tokens":total,"mean_nll":mean,
                "perplexity":perplexity,"top1_accuracy":correct/total}
    finally:
        for m,mode in modes:
            m.training=mode


def train_epoch(model,batches,opt,clip):
    params=list(model.parameters())
    if len(params)!=len({id(p) for p in params}):
        raise RuntimeError("duplicate shared parameter")
    selected=[p for group in opt.param_groups for p in group["params"]]
    if len(params)!=len(selected) or {id(p) for p in params}!={id(p) for p in selected}:
        raise RuntimeError("optimizer coverage mismatch")
    modes=[(m,m.training) for m in model.modules()]
    model.train()
    losses,norms=[],[]
    steps=total=clipped=0
    try:
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            _,nll,count=check_batch(model,batch)
            loss=nll/count
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                raise RuntimeError("missing/nonfinite gradients")
            norm=float(torch.nn.utils.clip_grad_norm_(params,clip,error_if_nonfinite=True))
            if not math.isfinite(norm):
                raise RuntimeError("nonfinite norm")
            clipped+=int(norm>clip)
            if any(not torch.isfinite(p.grad).all() for p in params):
                raise RuntimeError("nonfinite clipped gradients")
            opt.step()
            if any(not torch.isfinite(p).all() for p in params):
                raise RuntimeError("nonfinite parameter")
            losses.append(float(nll.item()))
            norms.append(norm)
            steps+=1
            total+=count
        if steps==0 or total==0:
            raise RuntimeError("empty training epoch")
        nll_sum=math.fsum(losses)
        return {"nll_sum":nll_sum,"target_tokens":total,"mean_nll":nll_sum/total,
                "optimizer_steps":steps,"gradient_norm_max":max(norms),
                "gradient_norm_mean":math.fsum(norms)/steps,"clipped_steps":clipped}
    except Exception:
        opt.zero_grad(set_to_none=True)
        raise
    finally:
        for m,mode in modes:
            m.training=mode


def train_pairs(cfg,train,val,config):
    opts=dict(vocab_size=config.vocab_size,batch_size=cfg["batch_size"],max_context=config.context_length)
    def batches(split,seed=None):
        if split not in ("train","val") or (split=="val" and seed is not None):
            raise ValueError("only train and ordered validation")
        return make_batches(train if split=="train" else val,seed=seed,**opts)
    steps_per_epoch=math.ceil(len(train)/cfg["batch_size"])
    if steps_per_epoch!=15:
        raise RuntimeError("unexpected step budget")
    pairs=[]
    for seed in cfg["seeds"]:
        tied,untied,pair=fresh_pair(config,cfg,seed,torch.float32)
        pair["arms"]={}
        for name,model in (("tied",tied),("untied",untied)):
            opt=optimizer(model,cfg)
            evaluations=[{"epoch":0,"train_eval":evaluate(model,batches("train")),
                           "val_eval":evaluate(model,batches("val"))}]
            online=[]
            initial={n:p.detach().clone() for n,p in model.named_parameters()}
            for epoch in range(1,cfg["epochs"]+1):
                stats=train_epoch(model,batches("train",seed+epoch),opt,cfg["gradient_clip"])
                if stats["optimizer_steps"]!=steps_per_epoch or stats["target_tokens"]!=cfg["train_targets_per_epoch"]:
                    raise RuntimeError("training budget mismatch")
                online.append({"epoch":epoch,**stats})
                cur={"epoch":epoch,"train_eval":evaluate(model,batches("train")),
                     "val_eval":evaluate(model,batches("val"))}
                evaluations.append(cur)
                print(f"seed={seed} arm={name} epoch={epoch} train={cur['train_eval']['mean_nll']:.6f} val={cur['val_eval']['mean_nll']:.6f} grad_max={stats['gradient_norm_max']:.6f} clipped={stats['clipped_steps']}",flush=True)
            if not all(e["train_eval"]["target_tokens"]==cfg["train_targets_per_epoch"]
                       and e["val_eval"]["target_tokens"]==cfg["val_targets"] for e in evaluations):
                raise RuntimeError("evaluation targets mismatch")
            changed=sum(int(torch.count_nonzero(p.detach()!=initial[n])) for n,p in model.named_parameters())
            if changed==0:
                raise RuntimeError("no parameters updated")
            steps=sum(r["optimizer_steps"] for r in online)
            shared_step=int(opt.state[model.token_embedding.weight]["step"].item())
            if shared_step!=steps:
                raise RuntimeError("embedding optimizer step mismatch")
            n=pair["parameter_counts"][name]
            pair["arms"][name]={"parameters":n,"weight_bytes":4*n,"optimizer_steps":steps,
                 "target_exposures":sum(x["target_tokens"] for x in online),"changed_elements":changed,
                 "all_parameters_finite":True,"embedding_optimizer_step":shared_step,
                 "evaluations":evaluations,"epoch_online_training":online,
                 "gradient_summary":{"mean_preclip_norm":math.fsum(x["gradient_norm_mean"]*x["optimizer_steps"] for x in online)/steps,
                 "max_preclip_norm":max(x["gradient_norm_max"] for x in online),
                 "clipped_steps":sum(x["clipped_steps"] for x in online)}}
        a,b=pair["arms"]["tied"],pair["arms"]["untied"]
        if a["evaluations"][0]!=b["evaluations"][0]:
            raise RuntimeError("paired initial metrics must coincide exactly")
        pair["initial_evaluations_exact"]=True
        pair["final_delta_tied_minus_untied"]={
            "train_nll":a["evaluations"][-1]["train_eval"]["mean_nll"]-b["evaluations"][-1]["train_eval"]["mean_nll"],
            "val_nll":a["evaluations"][-1]["val_eval"]["mean_nll"]-b["evaluations"][-1]["val_eval"]["mean_nll"],
            "mean_preclip_norm":a["gradient_summary"]["mean_preclip_norm"]-b["gradient_summary"]["mean_preclip_norm"],
            "max_preclip_norm":a["gradient_summary"]["max_preclip_norm"]-b["gradient_summary"]["max_preclip_norm"],
            "clipped_steps":a["gradient_summary"]["clipped_steps"]-b["gradient_summary"]["clipped_steps"]}
        pairs.append(pair)
    delta={k:[r["final_delta_tied_minus_untied"][k] for r in pairs] for k in pairs[0]["final_delta_tied_minus_untied"]}
    descriptive={k:{"values":v,"mean":statistics.mean(v),"sample_stdev":statistics.stdev(v),
                    "min":min(v),"max":max(v)} for k,v in delta.items()}
    summary={}
    for name in ("tied","untied"):
        summary[name]={
            "mean_initial_train_nll":statistics.mean(r["arms"][name]["evaluations"][0]["train_eval"]["mean_nll"] for r in pairs),
            "mean_initial_val_nll":statistics.mean(r["arms"][name]["evaluations"][0]["val_eval"]["mean_nll"] for r in pairs),
            "mean_final_train_nll":statistics.mean(r["arms"][name]["evaluations"][-1]["train_eval"]["mean_nll"] for r in pairs),
            "mean_final_val_nll":statistics.mean(r["arms"][name]["evaluations"][-1]["val_eval"]["mean_nll"] for r in pairs),
            "mean_preclip_norm":statistics.mean(r["arms"][name]["gradient_summary"]["mean_preclip_norm"] for r in pairs),
            "max_preclip_norm_over_runs":max(r["arms"][name]["gradient_summary"]["max_preclip_norm"] for r in pairs),
            "clipped_steps_total":sum(r["arms"][name]["gradient_summary"]["clipped_steps"] for r in pairs)}
    steps=sum(arm["optimizer_steps"] for pair in pairs for arm in pair["arms"].values())
    exposures=sum(arm["target_exposures"] for pair in pairs for arm in pair["arms"].values())
    if (steps,exposures)!=(180,138264):
        raise RuntimeError("total training budget mismatch")
    return {"pairs":pairs,"arm_descriptive_summary":summary,
            "paired_final_delta_tied_minus_untied":descriptive,
            "total_optimizer_steps":steps,"total_target_exposures":exposures,
            "caveat":"Tied and untied start with equal function and common values but NOT equal parameter capacity or optimizer state. Only 3 seeds, 2 epochs, Tiny frozen dataset; descriptive, no broad superiority claim, no selection/checkpoint."}


def run(output_dir):
    raw=CONFIG.read_bytes()
    if sha256(raw).hexdigest()!=CONFIG_SHA256:
        raise ValueError("configuration changed; declare new experiment")
    cfg=json.loads(raw)
    if cfg["data_contract_sha256"]!=CONTRACT_SHA256:
        raise ValueError("frozen data contract mismatch")
    if (cfg["device"],cfg["dtype"],cfg["identity_dtype"],cfg["optimizer"],cfg["reference_probe_length"])!=("cpu","float32","float64","AdamW",4) or cfg["eval_epochs"]!=list(range(cfg["epochs"]+1)):
        raise ValueError("unsupported CH16 settings")
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)
    data=load_frozen_data(ROOT)
    tok=data.tokenizer
    profiles=load_profiles(cfg)
    config=profiles["tiny_frozen"]
    if tok.vocab_size!=config.vocab_size or data.hashes["artifacts/tokenizer_ch02.json"]!=cfg["tokenizer_sha256"]:
        raise ValueError("tokenizer mismatch")
    # only the soundness and structure of Test through the loader; no tokenizing or evaluation.
    train=[tok.encode(d.text) for d in data.splits["train"]]
    val=[tok.encode(d.text) for d in data.splits["val"]]
    if (len(train),len(val),sum(len(x)+1 for x in train),sum(len(x)+1 for x in val))!=(
          cfg["train_documents"],cfg["val_documents"],cfg["train_targets_per_epoch"],cfg["val_targets"]):
        raise ValueError("data budget mismatch")
    report={"format":"arabic_llm.ch16_report","version":1,"status":"PASS",
            "config":cfg,"config_sha256":CONFIG_SHA256,"artifact_sha256":dict(data.hashes),
            "environment":{"python":sys.version.split()[0],"torch":torch.__version__,
                           "device":"cpu","training_dtype":"float32","torch_threads":cfg["torch_threads"],
                           "deterministic_algorithms":True},
            "profile_probes":profile_probes(cfg,profiles,train),
            "weight_tying_probe":weight_tying_probe(cfg,config,train),
            "paired_ablation":train_pairs(cfg,train,val,config)}
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/"ch16_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    fields=["seed","arm","epoch","parameters","train_nll","val_nll","train_perplexity","val_perplexity","train_accuracy","val_accuracy",
            "online_train_nll","optimizer_steps","target_exposures","gradient_norm_mean","gradient_norm_max","clipped_steps"]
    with (output_dir/"ch16_ablation_history.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for pair in report["paired_ablation"]["pairs"]:
            for name,arm in pair["arms"].items():
                for e in arm["evaluations"]:
                    ep=e["epoch"]
                    tr,va=e["train_eval"],e["val_eval"]
                    row={"seed":pair["seed"],"arm":name,"epoch":ep,"parameters":arm["parameters"],
                         "train_nll":tr["mean_nll"],"val_nll":va["mean_nll"],
                         "train_perplexity":tr["perplexity"],"val_perplexity":va["perplexity"],
                         "train_accuracy":tr["top1_accuracy"],"val_accuracy":va["top1_accuracy"]}
                    if ep:
                        st=arm["epoch_online_training"][ep-1]
                        row.update(online_train_nll=st["mean_nll"],optimizer_steps=st["optimizer_steps"],
                                   target_exposures=st["target_tokens"],gradient_norm_mean=st["gradient_norm_mean"],
                                   gradient_norm_max=st["gradient_norm_max"],clipped_steps=st["clipped_steps"])
                    writer.writerow(row)
    print("PASS 4 materialized profiles, 1 diagnostic update, paired tying ablation 180 steps/6 runs; no checkpoint",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    run(parser.parse_args().output_dir)
