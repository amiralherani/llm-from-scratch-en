"""Compare current PyTorch evaluation with the frozen CH39 numeric/semantic record."""
from __future__ import annotations
import argparse
from hashlib import sha256
from pathlib import Path
import json,math

ROOT=Path(__file__).resolve().parents[1]
FILES=("baseline_evaluation.json","sft_evaluation.json","dpo_evaluation.json")
TOL=1e-4

def compare(old,new):
    """Strict structure/types and non-floats; abs/relative numeric tolerance."""
    changes=[]; errors=[]; nll=[]
    def walk(a,b,path):
        if type(a) is not type(b):
            errors.append({"path":path,"reason":"type"}); return
        if isinstance(a,dict):
            if a.keys()!=b.keys():
                errors.append({"path":path,"reason":"keys"}); return
            for k in a: walk(a[k],b[k],path+"/"+str(k))
        elif isinstance(a,list):
            if len(a)!=len(b):
                errors.append({"path":path,"reason":"length"}); return
            for i,(left,right) in enumerate(zip(a,b)):walk(left,right,path+"/"+str(i))
        elif isinstance(a,float):
            delta=abs(a-b)
            rel=delta/max(abs(a),abs(b),1e-30)
            if not (math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=TOL,abs_tol=TOL)):
                errors.append({"path":path,"reason":"numeric tolerance","abs_delta":delta})
            if path.endswith("mean_nll") or path.endswith("teacher_forced_mean_nll"):
                nll.append(delta)
                if delta>TOL: errors.append({"path":path,"reason":"strict mean NLL tolerance","abs_delta":delta})
            if a!=b:changes.append({"path":path,"abs_delta":delta,"rel_delta":rel})
        elif a!=b:
            errors.append({"path":path,"reason":"nonfloat mismatch"})
    walk(old,new,"")
    return {"float_changes":len(changes),"max_abs_float_delta":max((d["abs_delta"] for d in changes),default=0),
            "max_mean_nll_abs_delta":max(nll,default=0),"max_rel_float_delta":max((d["rel_delta"] for d in changes),default=0),
            "diff_paths":changes,"errors":errors,"passed":not errors}

def evaluate(root,current):
    historic=Path(root)/"artifacts/ch39"; current=Path(current)
    results={}
    for f in FILES:
        a,b=(historic/f).read_bytes(),(current/f).read_bytes()
        old,new=json.loads(a),json.loads(b)
        r=compare(old,new)
        r.update(historical_sha256=sha256(a).hexdigest(),current_sha256=sha256(b).hexdigest(),byte_equal=a==b,
                 task_records=len(new["evaluation"]["records"]),
                 greedy_decisions=sum(len(x["generated_ids"]) for x in new["evaluation"]["records"]),
                 exact_successes=new["evaluation"]["summary"]["successes"])
        results[new["stage"]]=r
    return {"chapter":40,"status":"PASS_NUMERIC_AND_SEMANTIC" if all(r["passed"] for r in results.values()) else "FAIL",
            "byte_identical_files":sum(r["byte_equal"] for r in results.values()),
            "absolute_relative_tolerance":TOL,"mean_nll_absolute_tolerance":TOL,
            "scope":"same frozen weights evaluated in current locked CPU runtime; no new training; no selection. Numeric tolerance is CH40 engineering check, not the original strict replay contract.",
            "stages":results}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--current",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=evaluate(a.root,a.current)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
    print(result["status"],"byte-identical:",result["byte_identical_files"])
    if result["status"]=="FAIL": raise SystemExit(1)
