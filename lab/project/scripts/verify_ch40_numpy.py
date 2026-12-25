"""Independent numerical replay of frozen CH39 generation and answer NLL."""
import argparse
from pathlib import Path
import json
import math
import numpy as np
from arabic_llm.ch40_numpy import ROOT,STAGES,CTX,FrozenBPE,load_weights,greedy,assistant_nll,check

REPORTS={"base":"baseline_evaluation.json","sft":"sft_evaluation.json","dpo":"dpo_evaluation.json"}

def verify(root=ROOT, complete=False):
    root=Path(root)
    tok=FrozenBPE(root); results={}
    for stage in STAGES:
        w=load_weights(stage,root)
        report=json.loads((root/"artifacts/ch39"/REPORTS[stage]).read_bytes())
        rows=report["evaluation"]["records"]
        # the default case is the first record of each kind; complete for all records, with no tuning or new quality measure.
        selected=rows if complete else [next(r for r in rows if r["kind"]==k)
                                         for k in ("arithmetic","format","context","tool")]
        checks=[]; errs=[]
        for r in selected:
            prefix=tok.prompt(r["messages"])
            check(prefix==r["prompt_ids"],"framing mismatch "+r["id"])
            expected=r["generated_ids"]; answer=r["teacher_forced"]["answer_ids"]
            check(tok.encode(r["expected"])+[258]==answer,"answer IDs mismatch")
            # regenerating the decisions without passing the historical tokens as input.
            got,margin=greedy(w,prefix,len(expected))
            try: decoded=tok.decode(got); valid=True
            except UnicodeDecodeError: decoded=tok.decode(got,errors="replace"); valid=False
            cost=assistant_nll(w,prefix,answer)
            err=abs(cost/len(answer)-r["teacher_forced"]["mean_nll"])
            errs.append(err)
            checks.append({"id":r["id"],"decisions":len(expected),"ids_match":got==expected,
                           "decode_match":decoded==r["text"] and valid==r["utf8_valid"],
                           "answer_targets":len(answer),"nll_abs_error":err,"min_logit_margin":margin})
        summary={"records":len(checks),"greedy_decisions":sum(r["decisions"] for r in checks),
                 "matching_sequences":sum(r["ids_match"] for r in checks),"matching_decodes":sum(r["decode_match"] for r in checks),
                 "answer_targets":sum(r["answer_targets"] for r in checks),"max_mean_nll_abs_error":max(errs),
                 "min_logit_margin":min(r["min_logit_margin"] for r in checks),"checks":checks}
        results[stage]=summary
        print(stage,summary["matching_sequences"],summary["records"],"decisions",summary["greedy_decisions"],"nll delta",summary["max_mean_nll_abs_error"],flush=True)
    passed=all(x["records"]==x["matching_sequences"]==x["matching_decodes"] and x["max_mean_nll_abs_error"]<=1e-4 for x in results.values())
    return {"chapter":40,"status":"PASS" if passed else "FAIL","scope":"independent NumPy FP64 full-prefix vs recorded CH39 FP32; not retraining, not a new accuracy benchmark",
            "numpy_version":np.__version__,"nll_tolerance":1e-4,"all_records":complete,"stages":results}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--complete",action="store_true")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=verify(a.root,a.complete)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(r,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
    if r["status"]!="PASS": raise SystemExit(1)
