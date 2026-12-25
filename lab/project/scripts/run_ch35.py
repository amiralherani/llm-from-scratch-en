"""CH35: a local tool-agent experiment: fixtures separate from the frozen GRPO model."""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import torch
import run_ch29 as lineage
from run_ch23 import ROOT, require, digest, file_meta, write_json, write_csv
from run_ch27 import guard_model, rollout_seed
from arabic_llm.cached_inference_engine import CachedInferenceEngine
from arabic_llm.chat_template import Message, encode_prompt, template_manifest
from arabic_llm.sampling import SamplingConfig
from arabic_llm.sft_checkpoint import model_digest
from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.tool_runtime import ToolPolicy
from arabic_llm.tool_agent import AgentLimits, GenerationTurn, run_agent

CONFIG = ROOT/"configs/inference/ch35.json"
CONFIG_SHA256 = "91ceacf5127049cd1f09235a938dca437a2e0f92d66e5846a0693d9f916c1bd1"
FILES = ("ch35_report.json","ch35_fixture_runs.jsonl","ch35_model_runs.jsonl","ch35_summary.csv")
SYSTEM = "JSON v=1 type call:tool,args; final:answer."
LIMITS = {"context_length":128,"max_turns":3,"max_tool_calls":2,
          "max_new_tokens_per_turn":55,"max_total_new_tokens":110}
BUDGET = {"model_sessions":8,"scripted_sessions":31,"model_updates":0,
          "historical_test_forwards":0,"external_tool_calls":0}
TOOLS = ["add","mul","lookup"]
SAMPLING = {"temperature":0.0,"top_k":None,"top_p":1.0}
FIXTURE_MODES = ("eos","invalid_utf8","missing_eos","error","text_mismatch")

def path(cfg,key):
    return ROOT/cfg["references"][key]["path"]

def load_config():
    raw=CONFIG.read_bytes()
    require(sha256(raw).hexdigest()==CONFIG_SHA256,"CH35 frozen config mismatch")
    cfg=json.loads(raw)
    for key,ref in cfg["references"].items():
        f=ROOT/ref["path"]
        require(f.resolve().is_relative_to(ROOT.resolve()) and
                file_meta(f)["sha256"]==ref["sha256"],f"CH35 frozen reference: {key}")
    require(cfg["chapter"]==35 and cfg["version"]==1 and cfg["seed"]==202635
            and cfg["device"]=="cpu" and cfg["precision"]=="float32" and cfg["threads"]==1
            and cfg["model_limits"]==LIMITS and cfg["budget"]==BUDGET
            and cfg["sampling"]==SAMPLING and cfg["model_system_text"]==SYSTEM
            and cfg["policy"]=={"allowed_tools":TOOLS,"external_effects":False,
                                 "model_selection":False,"model_updates":0}
            and cfg["model"]["name"]=="grpo"
            and cfg["references"]["ch29_config"]["sha256"]==lineage.CONFIG_SHA256,
            "CH35 frozen experiment mismatch")
    return cfg

def read_rows(p):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]

def load_data(cfg):
    tasks,fixtures=read_rows(path(cfg,"tasks")),read_rows(path(cfg,"fixtures"))
    require(len(tasks)==BUDGET["model_sessions"] and len(fixtures)==BUDGET["scripted_sessions"],
            "CH35 row coverage")
    require(len({r["id"] for r in tasks+fixtures})==len(tasks)+len(fixtures),"duplicate CH35 ID")
    groups={}
    fields={"id","group_id","language","user_text","expected_call","expected_result","expected_final"}
    for r in tasks:
        require(set(r)==fields and r["language"] in ("ar","en")
                and len(r["user_text"].encode("utf8"))>0
                and set(r["expected_call"])=={"tool","args"} and r["expected_call"]["tool"] in TOOLS
                and str(r["expected_result"])==r["expected_final"],"invalid CH35 task")
        groups.setdefault(r["group_id"],[]).append(r)
    require(len(groups)==4 and all(sorted(r["language"] for r in v)==["ar","en"]
            and len(v)==2 and v[0]["expected_call"]==v[1]["expected_call"]
            and v[0]["expected_result"]==v[1]["expected_result"] for v in groups.values()),
            "CH35 bilingual groups")
    ffields={"id","group","user_text","system_text","allowed_tools","limits","generations",
             "expected_stop","expected_tool_values","expected_answer"}
    for r in fixtures:
        require(set(r)==ffields and type(r["generations"]) is list and all(
                set(x)=={"text","mode"} and x["mode"] in FIXTURE_MODES and type(x["text"]) is str
                for x in r["generations"]),"invalid CH35 fixture")
        AgentLimits(**r["limits"]); ToolPolicy(r["allowed_tools"])
    return tasks,fixtures

def prompt_plan(cfg,tokenizer,tasks):
    prompts={}
    for r in tasks:
        p=encode_prompt(tokenizer,[Message("system",cfg["model_system_text"]),
                      Message("user",r["user_text"])],max_tokens=LIMITS["context_length"]).ids
        require(len(p)+LIMITS["max_new_tokens_per_turn"]<=LIMITS["context_length"],
                f"CH35 initial context reserve: {r['id']}")
        prompts[r["id"]]=list(p)
    require(digest(prompts)==cfg["prompt_plan_sha256"] and {k:len(v) for k,v in prompts.items()}
            ==cfg["expected_prompt_lengths"],"CH35 frozen prompt plan mismatch")
    return prompts

def prepare_model(cfg):
    """Restoring the fixed lineage without rerunning inference on test or choosing a checkpoint."""
    require(cfg==load_config(),"untrusted CH35 config")
    models,meta,tokenizer=lineage.prepare_models(lineage.load_config())
    model=models["grpo"]; info=meta["grpo"]; del models,meta
    prior=json.loads(path(cfg,"ch34_report").read_text(encoding="utf-8"))
    p=prior["models"]["grpo"]; m=cfg["model"]; expected=m["model_sha256"]
    require(prior["chapter"]==34 and prior["status"]=="PASS"
            and prior["config_sha256"]==cfg["references"]["ch34_config"]["sha256"]
            and p["model_sha256_before"]==p["model_sha256_after"]
            ==info["model_sha256_before"]==expected
            and p["checkpoint_sha256"]==info["checkpoint_sha256"]
            ==cfg["references"]["grpo_checkpoint"]["sha256"]
            and p["checkpoint_path"]==info["checkpoint_path"]==cfg["references"]["grpo_checkpoint"]["path"],
            "CH35 checkpoint lineage")
    require(tokenizer.vocab_size==m["vocab_size"]==model.config.vocab_size
            and model.config.context_length==m["context_length"]==128
            and sum(p.numel() for p in model.parameters())==m["parameters"]
            and all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters())
            and torch.get_num_threads()==1 and torch.are_deterministic_algorithms_enabled(),
            "CH35 CPU FP32 contract")
    require(template_manifest(tokenizer)==json.loads(path(cfg,"template").read_text(encoding="utf8"))["template"],
            "CH35 template mismatch")
    guard_model(model,expected)
    return model,info,tokenizer

class ScriptedGenerator:
    """A fixed simulation; nothing is passed to a model and no ability of the model is claimed."""
    def __init__(self,tokenizer,script):
        self.tokenizer=tokenizer; self.script=tuple(script); self.index=0

    def __call__(self,prompt_ids,max_new_tokens,seed):
        if self.index>=len(self.script):
            raise AssertionError("fixture script exhausted")
        x=self.script[self.index]; self.index+=1
        mode,text=x["mode"],x["text"]; t=self.tokenizer
        if mode=="error":
            raise RuntimeError("synthetic generation failure")
        if mode=="invalid_utf8":
            ids=(255,t.EOS_ID); utf8_valid=False; stop="eos"
            output=t.decode(ids,errors="replace")
        elif mode=="missing_eos":
            ids=(65,)*max_new_tokens; utf8_valid=True; stop="max_new_tokens"
            output=t.decode(ids)
        else:
            ids=tuple(t.encode(text,add_eos=True)); utf8_valid=True; stop="eos"
            output=text if mode=="eos" else "different from encoded text"
        require(len(ids)<=max_new_tokens,"fixture generated over budget")
        return GenerationTurn(prompt_ids=tuple(prompt_ids),generated_ids=ids,text=output,
                              utf8_valid=utf8_valid,stop_reason=stop,forward_calls=0,
                              forward_token_positions=0,peak_cache_bytes=0)

class CachedGenerator:
    """The CH31 interface: the same greedy and cache path, with no correction of the text."""
    def __init__(self,engine,kv_bytes_per_position):
        self.engine=engine; self.kv_bytes_per_position=kv_bytes_per_position

    def __call__(self,prompt_ids,max_new_tokens,seed):
        r=self.engine.generate_ids(prompt_ids,sampling=SamplingConfig(**SAMPLING),
                                   max_new_tokens=max_new_tokens,seed=seed)
        n,p=len(r.generated_ids),len(prompt_ids)
        require(r.prompt_ids==tuple(prompt_ids) and r.ids==r.prompt_ids+r.generated_ids
                and r.forward_calls==n and n>0
                and r.forward_token_positions==p+n-1 and r.prefill_calls==1
                and r.decode_calls==n-1 and r.prefill_token_positions==p
                and r.decode_token_positions==n-1
                and r.peak_cache_bytes==(p+n-1)*self.kv_bytes_per_position,
                "CH35 cache accounting")
        return GenerationTurn.from_result(r)

def tool_records(result):
    """Real executions only, not the text the model tried to imitate."""
    values=[]; calls=[]
    for turn in result["turns"]:
        if turn["tool_result"] is not None:
            # we parse the host's output, not random outputs a second time for execution.
            obj=json.loads(turn["tool_result"]); values.append(obj["value"])
            action=json.loads(turn["text"])
            calls.append({"tool":action["tool"],"args":action["args"]})
    require(len(values)==len(calls)==result["tool_calls"],"CH35 execution ledger")
    return calls,values

def fixture_row(cfg,tokenizer,record):
    seed=rollout_seed(cfg,record["id"],0)
    generator=ScriptedGenerator(tokenizer,record["generations"])
    result=run_agent(tokenizer,record["user_text"],generate=generator,
                     policy=ToolPolicy(record["allowed_tools"]),limits=AgentLimits(**record["limits"]),
                     system_text=record["system_text"],seed=seed).to_dict()
    calls,values=tool_records(result)
    passed=(result["stop_reason"]==record["expected_stop"]
            and values==record["expected_tool_values"] and result["answer"]==record["expected_answer"]
            and generator.index==len(record["generations"]))
    return {"id":record["id"],"group":record["group"],"seed":seed,
            "expected_stop":record["expected_stop"],"expected_tool_values":record["expected_tool_values"],
            "expected_answer":record["expected_answer"],"actual_tool_values":values,
            "actual_calls":calls,"script_calls":generator.index,"fixture_pass":passed,"result":result}

def model_row(cfg,tokenizer,generator,record,prompts):
    seed=rollout_seed(cfg,record["id"],0)
    result=run_agent(tokenizer,record["user_text"],generate=generator,
                     policy=ToolPolicy(cfg["policy"]["allowed_tools"]),
                     limits=AgentLimits(**cfg["model_limits"]),system_text=cfg["model_system_text"],
                     seed=seed).to_dict()
    require(result["turns"] and result["turns"][0]["prompt_ids"]==prompts[record["id"]],
            "CH35 actual prompt differs from frozen plan")
    calls,values=tool_records(result)
    correct_tool=(calls==[record["expected_call"]] and values==[record["expected_result"]])
    correct_final=(result["status"]=="final" and result["answer"]==record["expected_final"])
    return {**record,"seed":seed,"actual_calls":calls,"actual_tool_values":values,
            "correct_tool":correct_tool,"correct_final":correct_final,
            "joint_success":correct_tool and correct_final,"result":result}

def work_summary(rows):
    rr=[r["result"] for r in rows]; turns=[t for r in rr for t in r["turns"]]
    return {"sessions":len(rr),"final_sessions":sum(r["status"]=="final" for r in rr),
            "stop_reasons":dict(sorted(Counter(r["stop_reason"] for r in rr).items())),
            "tool_calls":sum(r["tool_calls"] for r in rr),
            "generated_tokens":sum(r["generated_tokens"] for r in rr),
            "charged_tokens":sum(r["charged_tokens"] for r in rr),
            "turns":len(turns),
            "known_forward_calls":sum(t["forward_calls"] or 0 for t in turns),
            "known_forward_token_positions":sum(t["forward_token_positions"] or 0 for t in turns),
            "peak_stored_kv_bytes":max((t["peak_cache_bytes"] or 0 for t in turns),default=0),
            "turns_missing_work_counters":sum(t["forward_calls"] is None or
                              t["forward_token_positions"] is None or t["peak_cache_bytes"] is None for t in turns)}

def summarize(fixtures,model):
    fs=work_summary(fixtures)|{"passed":sum(r["fixture_pass"] for r in fixtures)}
    ms={}
    for scope in ("all","ar","en"):
        rows=model if scope=="all" else [r for r in model if r["language"]==scope]
        ms[scope]=work_summary(rows)|{k:sum(r[k] for r in rows) for k in
                                      ("correct_tool","correct_final","joint_success")}
        ms[scope]["joint_success_rate"]=ms[scope]["joint_success"]/len(rows)
    csv=[]
    for scope,m in ms.items():
        csv.append({"source":"real_model","scope":scope,"sessions":m["sessions"],
              "fixture_pass":None,"correct_tool":m["correct_tool"],"correct_final":m["correct_final"],
              "joint_success":m["joint_success"],"final_sessions":m["final_sessions"],
              "tool_calls":m["tool_calls"],"generated_tokens":m["generated_tokens"],
              "charged_tokens":m["charged_tokens"],"turns":m["turns"],
              "known_forward_calls":m["known_forward_calls"],
              "known_forward_token_positions":m["known_forward_token_positions"],
              "peak_stored_kv_bytes":m["peak_stored_kv_bytes"]})
    csv.append({"source":"scripted_fixture","scope":"all","sessions":fs["sessions"],
            "fixture_pass":fs["passed"],"correct_tool":None,"correct_final":None,"joint_success":None,
            **{k:fs[k] for k in ("final_sessions","tool_calls","generated_tokens","charged_tokens","turns",
            "known_forward_calls","known_forward_token_positions","peak_stored_kv_bytes")}})
    return fs,ms,csv

def write_jsonl(p,rows):
    with p.open("x",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",",":"),
                               allow_nan=False)+"\n")

def execute(output):
    output=Path(output)
    require(not any((output/f).exists() for f in FILES),"CH35 output collision")
    cfg=load_config(); tasks,fixtures=load_data(cfg)
    tokenizer=ByteBPETokenizer.load(path(cfg,"tokenizer"))
    prompts=prompt_plan(cfg,tokenizer,tasks)
    # the dry run first: expectations fixed in advance, with no change after the model generates.
    fixture_rows=[fixture_row(cfg,tokenizer,r) for r in fixtures]
    mismatches=[(r["id"],r["expected_stop"],r["result"]["stop_reason"])
                for r in fixture_rows if not r["fixture_pass"]]
    require(not mismatches,f"CH35 fixture gate failed: {mismatches!r}")
    model,info,tokenizer=prepare_model(cfg)
    require(prompt_plan(cfg,tokenizer,tasks)==prompts,"CH35 tokenizer changed")
    expected=cfg["model"]["model_sha256"]
    checkpoint_before=file_meta(path(cfg,"grpo_checkpoint"))
    rng_before=torch.get_rng_state().clone(); py_before=random.getstate()
    generator=CachedGenerator(CachedInferenceEngine(model,tokenizer,
                        tokenizer_path=path(cfg,"tokenizer")),cfg["model"]["kv_bytes_per_position"])
    model_rows=[model_row(cfg,tokenizer,generator,r,prompts) for r in tasks]
    guard_model(model,expected)
    require(torch.equal(torch.get_rng_state(),rng_before) and random.getstate()==py_before
            and checkpoint_before==file_meta(path(cfg,"grpo_checkpoint")) and load_config()==cfg
            and load_data(cfg)==(tasks,fixtures),"CH35 frozen state altered")
    require(len({x["id"] for x in fixture_rows})==BUDGET["scripted_sessions"] and
            len({x["id"] for x in model_rows})==BUDGET["model_sessions"],"CH35 coverage")
    fixture_summary,model_summary,summary_csv=summarize(fixture_rows,model_rows)
    output.mkdir(parents=True,exist_ok=True)
    write_jsonl(output/FILES[1],fixture_rows)
    write_jsonl(output/FILES[2],model_rows)
    write_csv(output/FILES[3],summary_csv)
    engine_failed = any(r["result"]["stop_reason"] in ("generation_error","invalid_generation","tool_error")
                        for r in model_rows)
    report={"chapter":35,"version":1,"status":"FAIL" if engine_failed else "PASS",
            "quality_gate":"not_applied_no_model_selection",
            "config":cfg,"config_sha256":CONFIG_SHA256,
            "environment":{"device":"cpu","torch":str(torch.__version__),"python":platform.python_version(),
              "threads":torch.get_num_threads(),"interop_threads":torch.get_num_interop_threads(),
              "deterministic_algorithms":torch.are_deterministic_algorithms_enabled()},
            "model":info|{"model_sha256_after":model_digest(model),
                  "runtime_parameter_bytes":sum(p.numel()*p.element_size() for p in model.parameters())},
            "data":{"tasks_sha256":cfg["references"]["tasks"]["sha256"],
                    "fixtures_sha256":cfg["references"]["fixtures"]["sha256"],
                    "prompt_plan_sha256":digest(prompts),"prompt_plan":prompts},
            "fixture_summary":fixture_summary,"model_summary":model_summary,"summary_rows":summary_csv,
            "budget":BUDGET,"checkpoint_files_unchanged":True,
            "torch_rng_unchanged_during_evaluation":True,"python_rng_unchanged_during_evaluation":True,
            "limitations":cfg["limitations"]+[
               "A final reply is protocol-valid, not necessarily correct; joint success requires exactly the expected single tool call+value and exact final answer.",
               "Tool result in inherited CH24 template uses user-role framing; provenance is typed ledger metadata and only host-validated tool results execute.",
               "No file/network/shell tool; no genuine OS sandbox or wall-clock timeout. Local pure tools only."
            ],
            "artifacts":{f:file_meta(output/f) for f in FILES[1:]}}
    write_json(output/FILES[0],report)
    print(f"{report['status']} CH35 {fixture_summary['passed']}/{fixture_summary['sessions']} fixtures; model "
          f"joint {model_summary['all']['joint_success']}/{model_summary['all']['sessions']}; "
          f"stops {model_summary['all']['stop_reasons']}",flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    return 0 if execute(p.parse_args().output_dir)["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
