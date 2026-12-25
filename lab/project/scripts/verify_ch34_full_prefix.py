"""A reference independent of KV and of the evaluation metrics: full greedy, NLL target by target."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import torch
import run_ch34 as core
from arabic_llm.evaluation_data import load_evaluation_data
from arabic_llm.sft_checkpoint import model_digest

ATOL = 3e-4

def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

@torch.inference_mode()
def last_logits(model, ids):
    x=torch.tensor([ids],dtype=torch.long)
    z=model(x,segment_ids=torch.zeros_like(x),
            position_ids=torch.arange(x.shape[1],dtype=torch.long)[None,:],
            valid_mask=torch.ones_like(x,dtype=torch.bool))
    if z.shape != (1,len(ids),model.config.vocab_size) or not torch.isfinite(z).all():
        raise ValueError("invalid oracle logits")
    return z[0,-1].tolist()

def scalar_nll(values, target):
    m=max(values)
    return m+math.log(math.fsum(math.exp(v-m) for v in values))-values[target]

def verify(artifacts, output):
    if output.exists():
        raise FileExistsError(output)
    cfg=core.load_config()
    data=load_evaluation_data(core.ROOT)
    models,_,tok=core.prepare_models(cfg)
    prompts,texts=core.encode_plans(cfg,tok,data)
    core.require(core.digest({"prompt_ids":prompts,"text_ids":texts})==cfg["token_plan_sha256"],
                 "oracle token plan")
    tr=read_rows(artifacts/"ch34_task_runs.jsonl")
    lr=read_rows(artifacts/"ch34_text_runs.jsonl")
    t={(x["model_name"],x["id"]):x for x in tr}
    l={(x["model_name"],x["id"]):x for x in lr}
    core.require(len(t)==len(tr)==144 and len(l)==len(lr)==48,"oracle grid")
    context=cfg["model"]["context_length"]
    counts={}
    for name,model in models.items():
        task_decisions=nll_targets=task_positions=nll_positions=0
        max_abs=0.0
        for rec in data.tasks:
            row=t[name,rec.id]; ids=list(prompts[rec.id])
            core.require(row["prompt_ids"]==ids,"oracle prompt")
            generated=[]
            for _ in range(min(cfg["generation"]["max_new_tokens"],context-len(ids))):
                v=last_logits(model,ids)
                ix=max((j for j in range(len(v)) if j not in (tok.PAD_ID,tok.BOS_ID)),
                       key=lambda j:(v[j],-j))
                task_decisions+=1; task_positions+=len(ids)
                ids.append(ix); generated.append(ix)
                if ix==tok.EOS_ID: break
            stop=("eos" if generated and generated[-1]==tok.EOS_ID else
                  "context_limit" if len(ids)==context else "max_new_tokens")
            try:
                decoded=tok.decode(generated); valid=True
            except UnicodeDecodeError:
                decoded=tok.decode(generated,errors="replace"); valid=False
            status="invalid" if not valid else "completed" if stop=="eos" else "incomplete"
            core.require(generated==row["output_ids"] and stop==row["stop_reason"]
                         and decoded==row["output_text"] and valid==row["utf8_valid"]
                         and status==row["status"], f"oracle greedy mismatch {name}/{rec.id}")
        for rec in data.texts:
            row=l[name,rec.id]; ids=list(texts[rec.id])
            core.require(row["status"]=="completed" and row["text_ids"]==ids
                         and len(row["token_nll"])==len(ids)-1,"oracle passage plan")
            for i,target in enumerate(ids[1:],1):
                x=ids[max(0,i-context):i]
                nll=scalar_nll(last_logits(model,x),target)
                error=abs(nll-row["token_nll"][i-1])
                core.require(math.isfinite(error) and error<=ATOL,
                             f"oracle NLL mismatch {name}/{rec.id}/{i}: {error}")
                nll_targets+=1; nll_positions+=len(x); max_abs=max(max_abs,error)
        core.require(model_digest(model)==cfg["model_sha256"][name],"oracle mutated model")
        counts[name]={"task_rows":len(data.tasks),"greedy_decisions":task_decisions,
                      "task_full_prefix_positions":task_positions,"passages":len(data.texts),
                      "nll_targets_checked":nll_targets,"nll_prefix_positions":nll_positions,
                      "max_token_nll_abs_error":max_abs}
        print(name,counts[name],flush=True)
    result={"chapter":34,"status":"PASS","atol_predeclared":ATOL,"methods":counts,
            "task_rows_checked":sum(x["task_rows"] for x in counts.values()),
            "nll_targets_checked":sum(x["nll_targets_checked"] for x in counts.values()),
            "greedy_decisions_checked":sum(x["greedy_decisions"] for x in counts.values()),
            "max_nll_abs_error":max(x["max_token_nll_abs_error"] for x in counts.values()),
            "config_sha256":core.CONFIG_SHA256,
            "algorithm":"No KV; full prefix and independent scalar math.log/fsum/exp for each target. Shared model weights and tokenizer; not independent architecture implementation.",
            "source_sha256":{f:core.file_meta(artifacts/f)["sha256"] for f in ("ch34_text_runs.jsonl","ch34_task_runs.jsonl")}}
    with output.open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False); f.write("\n")
    print("PASS reference",result["greedy_decisions_checked"],result["nll_targets_checked"],
          result["max_nll_abs_error"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=core.ROOT/"artifacts")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); verify(a.artifacts,a.output)
