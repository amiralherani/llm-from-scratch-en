"""An independent auditor with the standard library: the contract and the counters; it does not rerun forward."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_SHA = "07f6b36d60bad02615f416eff215fb11aa9a7323f441a76f39fb2ebcd078606d"
KEYS = ("generated_tokens","prompt_tokens","forward_calls","forward_token_positions",
        "prefill_calls","decode_calls","prefill_token_positions","decode_token_positions")
HEADER = "id,language,http_status,prompt_tokens,max_new_tokens,generated_tokens,forward_calls,forward_token_positions,peak_cache_bytes,stop_or_error".split(",")


def check(condition, label):
    if not condition:
        raise ValueError(label)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(x) for x in p.read_text(encoding="utf8").splitlines()]


def audit(artifacts, output):
    cp = ROOT/"configs/inference/ch36.json"
    check(digest(cp)==CONFIG_SHA,"config")
    cfg = load(cp)
    for ref in cfg["references"].values():
        p=ROOT/ref["path"]
        check(p.resolve().is_relative_to(ROOT) and digest(p)==ref["sha256"],"reference")
    data=rows(ROOT/cfg["references"]["requests"]["path"])
    template=load(ROOT/cfg["references"]["template"]["path"])["template"]
    u,a=(template["headers"][k]["ids"] for k in ("user","assistant"))
    bos,pad,eos=(template["special_ids"][k] for k in ("bos","pad","eos"))
    runpath=artifacts/"ch36_runs.jsonl"
    rr=rows(runpath)
    report=load(artifacts/"ch36_report.json")
    check(report["status"]=="PASS" and report["config_sha256"]==CONFIG_SHA
          and report["budget"]==cfg["budget"] and report["model"]==cfg["model"]
          and digest(runpath)==report["runs_sha256"],"report")
    check(len(rr)==len(data)==10,"coverage")
    counts,stops,totals=Counter(),Counter(),Counter()
    seen=set(); accepted=[]; expected_csv=[HEADER]
    for r,d in zip(rr,data,strict=True):
        req,res,ids=r["request"],r["response"],r["prompt_ids"]
        rid=req["request_id"]; p,k=len(ids),req["max_new_tokens"]
        check(req==d["request"] and rid not in seen and r["language"]==d["language"]
              and r["expected_status"]==d["expected_status"],"identity")
        seen.add(rid)
        check(p==d["expected_prompt_tokens"] and ids[:1+len(u)]==[bos]+u
              and ids[-1-len(a):]==[eos]+a and all(type(i) is int and 0<=i<768
              and i not in (bos,pad,eos) for i in ids[1+len(u):-1-len(a)]),"framing")
        check(res["request_id"]==rid and res["version"]==1 and
              not any(x in res for x in ("timing","worker_pid")),"response")
        code=r["http_status"]; counts[str(code)]+=1
        base=[rid,r["language"],str(code),str(p),str(k)]
        if p+k>128:
            check(code==422 and res["status"]=="error" and res["error"]["code"]=="context_limit"
                  and "result" not in res,"context rejection")
            expected_csv.append(base+["","","","","context_limit"])
            continue
        check(code==200 and res["status"]=="ok" and "error" not in res,"accepted")
        x=res["result"]; gen=x["generated_ids"]; n=len(gen)
        check(1<=n<=k and all(type(i) is int and 0<=i<768 and i not in (bos,pad) for i in gen)
              and eos not in gen[:-1],"token IDs")
        stop="eos" if gen[-1]==eos else "context_limit" if p+n==128 else "max_new_tokens"
        expect=dict(zip(KEYS,(n,p,n,p+n-1,1,n-1,p,n-1)))
        expect.update(peak_cache_bytes=512*(p+n-1),stop_reason=stop)
        check(all(x[key]==v for key,v in expect.items()) and
              x["model_sha256"]==cfg["model"]["model_sha256"] and
              x["checkpoint_sha256"]==cfg["references"]["checkpoint"]["sha256"] and
              type(x["text"]) is str and type(x["utf8_valid"]) is bool and
              not any(z in x for z in ("prompt","prompt_ids","prefill_s","decode_s","tokenization_s")),
              "accounting")
        accepted.append(x); totals.update({key:x[key] for key in KEYS}); stops[stop]+=1
        expected_csv.append(base+[str(n),str(n),str(p+n-1),str(expect["peak_cache_bytes"]),stop])
    cp=artifacts/"ch36_summary.csv"
    with cp.open(encoding="utf8",newline="") as f:
        check(list(csv.reader(f))==expected_csv and digest(cp)==report["summary_sha256"],"CSV")
    check(dict(counts)==report["http_status_counts"]=={"200":8,"422":2}
          and dict(totals)==report["totals"] and dict(stops)==report["stop_reason_counts"]
          and max(x["peak_cache_bytes"] for x in accepted)==report["max_peak_cache_bytes"]
          and sum(x["utf8_valid"] for x in accepted)==report["utf8_valid_count"]
          and accepted[0]==accepted[-1] and report["repeat_identical"],"aggregate")
    fx=report["synthetic_timeout_fixture"]
    check([r["http_status"] for r in fx["rows"]]==[200,504,200] and
          fx["rows"][1]["error"]["code"]=="generation_timeout" and
          fx["old_reaped"] and fx["new_pid_on_recovery"] and fx["clean_shutdown"],"fixture ledger")
    tm=load(artifacts/"ch36_timing.json"); tr=tm["real_requests"]
    check(len(tr)==10 and [x["id"] for x in tr]==[r["request"]["request_id"] for r in rr]
          and len({x["worker_pid"] for x in tr})==1 and tr[0]["startup_s"]>0
          and all(x["startup_s"]==0 for x in tr[1:]),"timing linkage")
    def nonneg(x):
        return type(x) in (int,float) and math.isfinite(x) and x>=0
    for x,row in zip(tr,rr,strict=True):
        check(all(nonneg(x[k]) for k in ("queue_s","startup_s","generation_s","end_to_end_s")),"time")
        phases=[x[k] for k in ("tokenization_s","prefill_s","decode_s")]
        check((all(nonneg(t) for t in phases) and sum(phases)<=x["generation_s"])
              if row["http_status"]==200 else phases==[None]*3,"phase time")
    t0,t1,t2=tm["timeout_fixture"]
    check(t0["worker_pid"]==t1["worker_pid"]!=t2["worker_pid"] and
          fx["generation_deadline_s"]<=t1["generation_s"]<fx["synthetic_delay_s"],"timeout observations")
    result={"chapter":36,"status":"PASS","config_sha256":CONFIG_SHA,
            "verified_frozen_references":len(cfg["references"]),"real_rows":10,"accepted":8,
            "context_rejections":2,"totals":dict(totals),"peak_cache_bytes":report["max_peak_cache_bytes"],
            "timing_records_checked":13,"csv_rows":10,"repeat_identical":True,
            "synthetic_timeout_ledger_consistent":True,
            "limitations":"Checks ledger consistency, not process liveness or forward; see live replay and oracle."}
    with output.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,sort_keys=True,indent=2); f.write("\n")
    print("CH36 independent stdlib audit: PASS")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(); audit(a.artifacts,a.output)
