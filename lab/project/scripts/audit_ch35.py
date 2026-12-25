"""The CH35 audit with the standard library; no import of the engine, the parser or Torch."""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import sha256
import csv
import json
from pathlib import Path
import re
import unicodedata

from audit_ch34 import RawBPE, canonical, confined, digest, equal, jsonl, load, meta, require

ROOT = Path(__file__).resolve().parents[1]
CONFIG_SHA = "91ceacf5127049cd1f09235a938dca437a2e0f92d66e5846a0693d9f916c1bd1"
PAD, BOS, EOS = 256, 257, 258
TOOLS = {"add","mul","lookup"}
COLORS = {"red":"#ff0000","blue":"#0000ff"}
BAD = {"Cc","Cf","Cs","Cn","Zl","Zp"}
MODULUS=2**63

class Reject(Exception):
    pass

def reject_if(ok, reason):
    if ok:
        raise Reject(reason)

def parse(text):
    """An independent format checker; it does not call parse_envelope. Returns the object or the rejection code."""
    try:
        try:
            n=len(text.encode("utf-8"))
        except UnicodeError:
            raise Reject("utf8")
        reject_if(n>1024,"size")
        # remove the whole strings first, then compute the depth of the structure outside them.
        outside=re.sub(r'"(?:[^"\\]|\\.)*"','""',text,flags=re.DOTALL)
        depth=0
        for c in outside:
            if c in "{[": depth+=1
            elif c in "}]": depth-=1
            reject_if(depth>2,"depth")
            reject_if(depth<0,"json")
        reject_if(any(unicodedata.category(c) in BAD and c not in "\t\r\n" for c in text),
                  "control")
        def pairs(seq):
            obj={}
            for k,v in seq:
                reject_if(k in obj,"duplicate_key")
                obj[k]=v
            return obj
        def nonfinite(_): raise Reject("nonfinite")
        def float_forbidden(_): raise Reject("number")
        def int_bounded(s):
            reject_if(len(s.lstrip("-"))>5,"number")
            return int(s)
        try:
            obj=json.loads(text,object_pairs_hook=pairs,parse_constant=nonfinite,
                           parse_float=float_forbidden,parse_int=int_bounded)
        except (json.JSONDecodeError,RecursionError):
            raise Reject("json")
        def walk(x):
            if isinstance(x,str):
                try: x.encode("utf-8")
                except UnicodeError: raise Reject("utf8")
                reject_if(any(unicodedata.category(c) in BAD for c in x),"control")
            elif isinstance(x,dict):
                for k,v in x.items(): walk(k); walk(v)
            elif isinstance(x,list):
                for v in x: walk(v)
        walk(obj)
        reject_if(type(obj) is not dict,"schema")
        reject_if(type(obj.get("v")) is not int or obj["v"]!=1,"version")
        k=obj.get("type")
        if k=="final":
            reject_if(set(obj)!={"v","type","answer"} or type(obj.get("answer")) is not str,"schema")
            reject_if(len(obj["answer"].encode())>256,"size")
            reject_if(not obj["answer"].strip(),"schema")
        elif k=="call":
            reject_if(set(obj)!={"v","type","tool","args"},"schema")
            tool=obj["tool"]
            reject_if(type(tool) is not str or tool not in TOOLS,"unknown_tool")
            a=obj["args"]
            reject_if(type(a) is not dict,"args")
            if tool=="lookup":
                reject_if(set(a)!={"key"} or type(a.get("key")) is not str or a["key"] not in COLORS,"args")
            else:
                reject_if(set(a)!={"a","b"} or any(type(v) is not int or abs(v)>10000 for v in a.values()),"args")
        else:
            raise Reject("schema")
        return obj,None
    except Reject as exc:
        return None,str(exc)

def value_for(action):
    t=action["tool"]; a=action["args"]
    if t=="lookup": return COLORS[a["key"]]
    if t=="add": return a["a"]+a["b"]
    if t=="mul": return a["a"]*a["b"]
    raise ValueError("unexpected tool")

def event(origin,role,content,index):
    return {"origin":origin,"role":role,"content":content,"turn_index":index,
            "trusted_origin":origin in ("host_system","host_tool")}

def prompt_for(bpe,history):
    ids=[BOS]
    for e in history:
        ids+=bpe.encode("["+e["role"]+"]\n")+bpe.encode(e["content"])+[EOS]
    return ids+bpe.encode("[assistant]\n")

def session_seed(cfg,rowid):
    return int.from_bytes(sha256(f'{cfg["seed"]}|{rowid}|0'.encode()).digest()[:8],"big") % MODULUS

def reference_files(root,cfg):
    for name,ref in cfg["references"].items():
        require(digest(confined(root,ref["path"]))==ref["sha256"],"source digest "+name)
    return cfg["references"]

def raw_decoding(bpe,ids):
    return bpe.decode(ids)

def budget_check(limit,nturn,charged,prompt):
    if nturn>=limit["max_turns"]: return "turn_limit",0
    left=limit["max_total_new_tokens"]-charged
    if left<=0: return "token_limit",0
    budget=min(left,limit["max_new_tokens_per_turn"])
    if len(prompt)+budget>limit["context_length"]: return "context_limit",budget
    return None,budget

def check_session(result, *, bpe, limits, allowed, system, user, seed, model, fixture=None):
    """Rebuilding the transcript from recorded proposals and independent rules; no generation."""
    history=([event("host_system","system",system,0)] if system else [])
    history.append(event("user_input","user",user,0))
    executed=[]
    charged=0
    stop=None
    answer=None
    turns=result["turns"]
    if fixture is not None:
        require(len(turns)==len(fixture["generations"]),"fixture callback count")
    for i,t in enumerate(turns,1):
        require(stop is None,"continued after terminal event")
        p=prompt_for(bpe,history)
        preflight,budget=budget_check(limits,i-1,charged,p)
        require(preflight is None,"generation after exhausted budget")
        equal(t["turn_index"],i,"turn index")
        equal(t["prompt_ids"],p,"independent prompt BPE")
        equal(t["max_new_tokens"],budget,"turn reserve")
        equal(t["seed"],(seed+i-1)%MODULUS,"seed")
        ids=t["generated_ids"]
        mode=fixture["generations"][i-1]["mode"] if fixture else None
        # check the output of the synthetic generator from the fixture source, not from a log's claim.
        if fixture:
            spec=fixture["generations"][i-1]
            if mode=="eos":
                equal(ids,bpe.encode(spec["text"])+[EOS],"scripted IDs")
                equal(t["text"],spec["text"],"scripted text")
            elif mode=="error":
                equal(ids,None,"failed callback IDs")
            elif mode=="invalid_utf8":
                equal(ids,[255,EOS],"fixture invalid UTF8 IDs")
                require(raw_decoding(bpe,ids)[1] is False,"fixture invalid utf8 evidence")
            elif mode=="missing_eos":
                equal(ids,[65]*budget,"fixture missing EOS IDs")
            elif mode=="text_mismatch":
                equal(ids,bpe.encode(spec["text"])+[EOS],"fixture mismatch IDs")
                equal(t["text"],"different from encoded text","fixture mismatch text")
        expected_type=expected_tool=expected_result=None
        if ids is None:
            require(mode=="error","unexpected missing ID evidence")
            stop="generation_error"
            equal(t["observed_tokens"],None,"unknown observed tokens")
            equal(t["charged_tokens"],budget,"conservative charge")
            for counter in ("forward_calls","forward_token_positions","peak_cache_bytes"):
                equal(t[counter],None,"unknown work counter")
        else:
            require(type(ids) is list and all(type(x) is int and 0<=x<768 and x not in (PAD,BOS)
                    for x in ids) and 0<len(ids)<=budget and EOS not in ids[:-1],"framing")
            n=len(ids)
            equal(t["observed_tokens"],n,"observed tokens")
            equal(t["charged_tokens"],n,"charged tokens")
            correct_counters=(n,len(p)+n-1,512*(len(p)+n-1)) if model else (0,0,0)
            equal([t["forward_calls"],t["forward_token_positions"],t["peak_cache_bytes"]],
                  list(correct_counters),"work counters")
            text,valid=raw_decoding(bpe,ids)
            eos=ids[-1]==EOS
            require(t["generation_stop_reason"]==("eos" if eos else "max_new_tokens")
                    or (not eos and len(p)+n==limits["context_length"]
                        and t["generation_stop_reason"]=="context_limit"),"EOS stop framing")
            if not valid:
                stop="invalid_utf8"
                require(not t["utf8_valid"],"UTF8 validity")
            elif t["text"]!=text or t["utf8_valid"] is not True:
                stop="invalid_generation"
            elif not eos:
                require(n==budget,"short non-EOS stop")
                stop="missing_eos"
            else:
                action,stop=parse(text)
                if action is not None:
                    history.append(event("model","assistant",text,i))
                    expected_type=action["type"]
                    if expected_type=="final":
                        stop="final"; answer=action["answer"]
                    else:
                        expected_tool=action["tool"]
                        if len(executed)>=limits["max_tool_calls"]:
                            stop="tool_limit"
                        elif expected_tool not in allowed:
                            stop="denied"
                        else:
                            v=value_for(action)
                            expected_result=canonical({"v":1,"type":"result","tool":expected_tool,"value":v}).decode()
                            executed.append((action,v))
                            history.append(event("host_tool","user",expected_result,i))
        charged+=t["charged_tokens"]
        equal((t["action_type"],t["tool"],t["tool_result"]),
              (expected_type,expected_tool,expected_result),"typed action / result")
        equal(t["outcome"],stop or "executed","turn outcome")
    if stop is None:
        stop,_=budget_check(limits,len(turns),charged,prompt_for(bpe,history))
        require(stop is not None,"unexpected early return")
    equal(result["stop_reason"],stop,"terminal stop")
    equal(result["status"],"final" if stop=="final" else "stopped","terminal status")
    equal(result["answer"],answer,"terminal answer")
    equal(result["events"],history,"typed provenance ledger")
    equal(result["tool_calls"],len(executed),"executed count")
    equal(result["charged_tokens"],charged,"total charge")
    equal(result["generated_tokens"],sum(t["observed_tokens"] or 0 for t in turns),"total observed")
    equal(result["prompt_tokens"],sum(len(t["prompt_ids"]) for t in turns),"total prompt")
    for name in ("forward_calls","forward_token_positions"):
        equal(result[name],sum(t[name] or 0 for t in turns),"total "+name)
    equal(result["peak_cache_bytes"],max((t["peak_cache_bytes"] or 0 for t in turns),default=0),"peak cache")
    equal(result["unknown_work_turns"],sum(any(t[k] is None for k in
          ("forward_calls","forward_token_positions","peak_cache_bytes","observed_tokens")) for t in turns),"unknown turns")
    if fixture is not None:
        equal(stop,fixture["expected_stop"],"frozen fixture terminal")
        equal(answer,fixture["expected_answer"],"frozen fixture answer")
        equal([v for _,v in executed],fixture["expected_tool_values"],"frozen fixture tool values")
    return {"calls":executed,"answer":answer,"stop":stop,
            "turn_count":len(turns),"generated_tokens":result["generated_tokens"],
            "charged_tokens":charged,"forward_calls":result["forward_calls"],
            "forward_token_positions":result["forward_token_positions"],
            "peak_cache_bytes":result["peak_cache_bytes"]}

def work(rows):
    results=[r["result"] for r in rows]
    turns=[t for r in results for t in r["turns"]]
    return {"sessions":len(results),"final_sessions":sum(r["status"]=="final" for r in results),
            "stop_reasons":dict(sorted(Counter(r["stop_reason"] for r in results).items())),
            "tool_calls":sum(r["tool_calls"] for r in results),
            "generated_tokens":sum(r["generated_tokens"] for r in results),
            "charged_tokens":sum(r["charged_tokens"] for r in results),"turns":len(turns),
            "known_forward_calls":sum(t["forward_calls"] or 0 for t in turns),
            "known_forward_token_positions":sum(t["forward_token_positions"] or 0 for t in turns),
            "peak_stored_kv_bytes":max((t["peak_cache_bytes"] or 0 for t in turns),default=0),
            "turns_missing_work_counters":sum(any(t[k] is None for k in
            ("forward_calls","forward_token_positions","peak_cache_bytes")) for t in turns)}

def audit(artifacts,root=ROOT):
    config=root/"configs/inference/ch35.json"
    require(digest(config)==CONFIG_SHA,"config digest")
    cfg=load(config)
    refs=reference_files(root,cfg)
    r=load(artifacts/"ch35_report.json")
    equal(r["config"],cfg,"report config")
    equal(r["config_sha256"],CONFIG_SHA,"report config digest")
    require(r["chapter"]==35 and r["version"]==1 and r["status"]=="PASS","report header")
    require(set(r["artifacts"])=={"ch35_fixture_runs.jsonl","ch35_model_runs.jsonl","ch35_summary.csv"},"artifact set")
    for filename,ref in r["artifacts"].items():
        equal(meta(artifacts/filename),ref,"report artifact")
    p=load(root/refs["ch34_report"]["path"])["models"]["grpo"]
    model=r["model"]
    equal(model["model_sha256_after"],model["model_sha256_before"],"state unchanged")
    equal(model["model_sha256_after"],cfg["model"]["model_sha256"],"model binding")
    equal(model["model_sha256_before"],p["model_sha256_before"],"historical model")
    equal(model["checkpoint_sha256"],refs["grpo_checkpoint"]["sha256"],"checkpoint digest")
    equal(model["checkpoint_path"],refs["grpo_checkpoint"]["path"],"checkpoint path")
    equal(model["runtime_parameter_bytes"],147776*4,"FP32 size")
    require(r["checkpoint_files_unchanged"] and r["torch_rng_unchanged_during_evaluation"]
            and r["python_rng_unchanged_during_evaluation"],"frozen claims")
    equal(r["budget"],cfg["budget"],"budget")
    for k in ("model_updates","historical_test_forwards","external_tool_calls"):
        equal(r["budget"][k],0,k)
    tasks=jsonl(root/refs["tasks"]["path"]); fixtures=jsonl(root/refs["fixtures"]["path"])
    equal(len(tasks),8,"task count"); equal(len(fixtures),31,"fixture count")
    equal(r["data"]["tasks_sha256"],refs["tasks"]["sha256"],"task digest")
    equal(r["data"]["fixtures_sha256"],refs["fixtures"]["sha256"],"fixture digest")
    bpe=RawBPE(load(root/refs["tokenizer"]["path"]))
    plan={t["id"]:prompt_for(bpe,[event("host_system","system",cfg["model_system_text"],0),
             event("user_input","user",t["user_text"],0)]) for t in tasks}
    equal(plan,r["data"]["prompt_plan"],"frozen plan")
    equal({k:len(v) for k,v in plan.items()},cfg["expected_prompt_lengths"],"prompt lengths")
    equal(sha256(canonical(plan)).hexdigest(),cfg["prompt_plan_sha256"],"independent prompt digest")
    equal(r["data"]["prompt_plan_sha256"],cfg["prompt_plan_sha256"],"recorded prompt digest")
    groups={}
    for t in tasks:
        groups.setdefault(t["group_id"],[]).append(t)
        equal(t["expected_result"],value_for(t["expected_call"]),"independent expected computation")
        equal(t["expected_final"],str(t["expected_result"]),"expected final")
    require(len(groups)==4 and all(sorted(x["language"] for x in v)==["ar","en"] and
              v[0]["expected_call"]==v[1]["expected_call"] for v in groups.values()),"bilingual pairing")
    frows=jsonl(artifacts/"ch35_fixture_runs.jsonl"); mrows=jsonl(artifacts/"ch35_model_runs.jsonl")
    equal([x["id"] for x in frows],[x["id"] for x in fixtures],"fixture coverage and order")
    equal([x["id"] for x in mrows],[x["id"] for x in tasks],"model coverage and order")
    for row,source in zip(frows,fixtures):
        equal(row["seed"],session_seed(cfg,row["id"]),"fixture seed")
        for key in ("group","expected_stop","expected_answer","expected_tool_values"):
            equal(row[key],source[key],"fixture reference")
        v=check_session(row["result"],bpe=bpe,limits=source["limits"],allowed=source["allowed_tools"],
                        system=source["system_text"],user=source["user_text"],seed=row["seed"],model=False,fixture=source)
        equal(row["actual_calls"],[{"tool":c["tool"],"args":c["args"]} for c,_ in v["calls"]],"fixture calls")
        equal(row["actual_tool_values"],[x for _,x in v["calls"]],"fixture values")
        equal(row["script_calls"],len(source["generations"]),"script call count")
        equal(row["fixture_pass"],True,"fixture pass")
    for row,source in zip(mrows,tasks):
        for k,v in source.items(): equal(row[k],v,"task reference")
        equal(row["seed"],session_seed(cfg,row["id"]),"model seed")
        v=check_session(row["result"],bpe=bpe,limits=cfg["model_limits"],allowed=cfg["policy"]["allowed_tools"],
              system=cfg["model_system_text"],user=source["user_text"],seed=row["seed"],model=True)
        calls=[{"tool":c["tool"],"args":c["args"]} for c,_ in v["calls"]]
        values=[x for _,x in v["calls"]]
        equal(row["actual_calls"],calls,"model calls")
        equal(row["actual_tool_values"],values,"model values")
        ct=calls==[source["expected_call"]] and values==[source["expected_result"]]
        cf=v["stop"]=="final" and v["answer"]==source["expected_final"]
        equal(row["correct_tool"],ct,"tool grade")
        equal(row["correct_final"],cf,"final grade")
        equal(row["joint_success"],ct and cf,"joint grade")
    fs=work(frows)|{"passed":len(frows)}
    equal(r["fixture_summary"],fs,"fixture aggregation")
    ms={}
    expected_csv=[]
    common=("final_sessions","tool_calls","generated_tokens","charged_tokens","turns",
            "known_forward_calls","known_forward_token_positions","peak_stored_kv_bytes")
    for scope in ("all","ar","en"):
        rr=mrows if scope=="all" else [x for x in mrows if x["language"]==scope]
        a=work(rr)|{k:sum(x[k] for x in rr) for k in ("correct_tool","correct_final","joint_success")}
        a["joint_success_rate"]=a["joint_success"]/len(rr); ms[scope]=a
        expected_csv.append({"source":"real_model","scope":scope,"sessions":len(rr),"fixture_pass":None,
            **{k:a[k] for k in ("correct_tool","correct_final","joint_success",*common)}})
    expected_csv.append({"source":"scripted_fixture","scope":"all","sessions":len(frows),
          "fixture_pass":len(frows),"correct_tool":None,"correct_final":None,"joint_success":None,
          **{k:fs[k] for k in common}})
    equal(r["model_summary"],ms,"model aggregation")
    equal(r["summary_rows"],expected_csv,"report csv rows")
    with (artifacts/"ch35_summary.csv").open(encoding="utf-8",newline="") as f:
        got=list(csv.DictReader(f))
    equal(got,[{k:"" if v is None else str(v) for k,v in x.items()} for x in expected_csv],"CSV")
    return {"chapter":35,"status":"PASS","config_sha256":CONFIG_SHA,
            "source_sha256":{f:digest(artifacts/f) for f in ("ch35_report.json","ch35_fixture_runs.jsonl",
                      "ch35_model_runs.jsonl","ch35_summary.csv")},
            "fixture_summary":fs,"model_summary":ms,"independent_fixtures":len(frows),
            "independent_model_sessions":len(mrows),"independent_generated_turns":fs["turns"]+ms["all"]["turns"],
            "independent_local_tool_calculations":fs["tool_calls"]+ms["all"]["tool_calls"],
            "limitations":["Independently reconstructs JSON, token plans, protocol decisions, arithmetic, trust ledger, budgets and counts using stdlib plus prior independent RawBPE. Does not prove model logits or OS isolation; separate numeric oracle checks actual greedy decisions."]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=audit(a.artifacts)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False); f.write("\n")
    print("PASS independent audit",result["independent_fixtures"],result["independent_model_sessions"],
          result["independent_local_tool_calculations"],digest(a.output))

if __name__=="__main__": main()
