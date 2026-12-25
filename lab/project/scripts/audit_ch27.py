"""CH27: an independent audit with the standard library only, without running the model or tokenizing the test set.

It recomputes the problem, the tokenization and the reward from the IDs, and compares the generation summaries,
the fingerprints and the selection. It does not claim to rerun forward or to prove the inference.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import json
import re
import unicodedata
from pathlib import Path
from audit_ch22 import ROOT, canonical, load, meta, require, sha, verify_meta
from audit_ch23 import independent_bpe, audit_checkpoint
from audit_ch24 import normalize, read_jsonl, make_frames, audit_template, validate_data
from audit_ch25 import eq, raw_sft_checkpoint, read_csv, audit_generation_result
from audit_ch26 import raw_dpo_checkpoint
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

CONFIG=ROOT/"configs/evaluation/ch27.json"
CONFIG_SHA="7d9d4571ed154f797f12635c96147308339826d9ec5dc7befd80189d1d015b37"
DATA_SHA="24a9ffb4bf9c9f7f4e8498d1e22d56ed3b563908294e88a4631ec75e9fb17136"
COUNTS={"train":24,"val":8,"test":8}
SPLITS=("train","val","test")
MODELS=("base","sft","dpo")
REASONS=("correct","incorrect","malformed","invalid_utf8","incomplete","invalid_tokens")
FIELDS={"id","group_id","language","operation","operands","expected","messages","provenance","license"}
ROW_FIELDS={"model","split","id","group_id","language","operation","operands","expected","method",
            "sample_index","seed","temperature","top_k","prompt_ids","generated_ids","stop_reason",
            "text","utf8_valid","reward","reason","parsed"}

def audit_sources(cfg,report):
    eq(sha(CONFIG.read_bytes()),CONFIG_SHA,"config bytes")
    eq(report["config"],cfg,"reported independent config")
    eq(report["config_sha256"],CONFIG_SHA,"reported config SHA")
    eq(cfg["chapter"],27,"chapter"); eq(cfg["format"],"arabic_llm.rlvr_probe","format")
    eq(cfg["seed"],202627,"seed");eq(cfg["split_counts"],COUNTS,"split budget")
    eq(cfg["budget"],{"greedy":96,"model_updates":0,"models":list(MODELS),"rollouts":480,
                      "sample":384,"splits":["train","val"]},"generation budget")
    eq(cfg["model"],{"context_length":128,"parameters":147776,"vocab_size":768},"model geometry")
    for k,v in {"max_new_tokens":8,"samples_per_prompt":4,"greedy_temperature":0.0,
                "sample_temperature":1.0,"top_k":None}.items():
        eq(cfg["generation"][k],v,k)
    refs=cfg["references"]
    expected={"base_checkpoint":"artifacts/ch23_pretrained.ckpt","base_config":"configs/tensor/ch23.json",
              "base_report":"artifacts/ch23_train_report.json","dataset_manifest":"data/ch27/manifest.json",
              "dpo_checkpoint":"artifacts/ch26_dpo.ckpt","dpo_config":"configs/training/ch26.json",
              "dpo_report":"artifacts/ch26_report.json","sft_checkpoint":"artifacts/ch25_sft.ckpt",
              "sft_config":"configs/training/ch25.json","sft_report":"artifacts/ch25_report.json",
              "template":"artifacts/ch24_chat_template.json","tokenizer":"artifacts/tokenizer_ch02.json"}
    eq(set(refs),set(expected),"dependency names")
    for k,p in expected.items():
        eq(refs[k]["path"],p,"dependency name "+k)
        eq(refs[k]["sha256"],sha((ROOT/p).read_bytes()),"dependency SHA "+k)
    models={}
    for model in MODELS:
        p=ROOT/expected[model+"_checkpoint"]
        source=load(ROOT/expected[model+"_report"])
        verify_meta(p,source["checkpoint"])
        if model=="base":
            raw=audit_checkpoint(p,source)
        elif model=="sft":
            raw=raw_sft_checkpoint(p,source["checkpoint"]["binding"])
        else:
            raw=raw_dpo_checkpoint(p,source["checkpoint"]["binding"])
        digest=raw["model_sha256"]
        record=report["models"][model]
        eq(digest,source["checkpoint"]["model_sha256"],"raw source model fingerprint")
        eq(record["model_sha256_before"],digest,"reported before fingerprint")
        eq(record["model_sha256_after"],digest,"reported after fingerprint")
        eq(record["selected_epoch"],source["checkpoint"]["selected_epoch"],"source epoch")
        eq(record["parameter_count"],147776,"reported parameter count")
        eq(record["checkpoint_path"],expected[model+"_checkpoint"],"probe source path")
        eq(record["checkpoint_sha256"],refs[model+"_checkpoint"]["sha256"],"checkpoint hash")
        eq(record["source_report_sha256"],refs[model+"_report"]["sha256"],"source report hash")
        for field in ("frozen","eval_mode","gradients_absent","python_rng_unchanged",
                      "torch_rng_unchanged","checkpoint_file_unchanged"):
            eq(record[field],True,"recorded guard "+field)
        models[model]={"checkpoint":meta(p),"model_sha256":digest,
                       "parameter_count":raw["model_parameters"],"selected_epoch":record["selected_epoch"]}
    return models


def oracle(op,args):
    require(type(args) is list and len(args)==2 and all(type(x) is int and -99<=x<=99 for x in args),
            "bounded operands")
    a,b=args
    if op=="add": return sum(args)
    if op=="sub": return a+(-b)
    if op=="mul": return a*b
    require(op=="exact_div" and b!=0,"exact division")
    q,r=divmod(a,b);require(r==0,"exact division remainder")
    return q


def independent_messages(op,args,language):
    sym={"add":"+","sub":"-","mul":"×","exact_div":"÷"}[op]
    a,b=[str(x) if x>=0 else "("+str(x)+")" for x in args]
    expr=" ".join((a,sym,b))
    if language=="ar":
        system,user=ar("audit_ch27_101"),ar("audit_ch27_101_2")+expr+"."
    else:
        system,user="Return only the integer.","Find the value of "+expr+"."
    return [{"role":"system","content":system},{"role":"user","content":user}]


def audit_data(cfg,report):
    data=ROOT/"data/ch27"
    eq(sha((data/"manifest.json").read_bytes()),DATA_SHA,"dataset manifest")
    m=load(data/"manifest.json")
    eq(set(m),{"format","version","files","validation"},"manifest fields")
    eq(m["format"],"arabic_llm.rlvr_data","manifest format");eq(m["version"],1,"manifest version")
    eq(set(m["files"]),set(SPLITS),"split inventory")
    prior_cfg=load(ROOT/"configs/data/ch24.json");prior_report=load(ROOT/"artifacts/ch24_report.json")
    instruction,_=validate_data(prior_cfg,prior_report)
    p26=ROOT/"data/ch26"
    m26=load(p26/"manifest.json")
    eq(sha((p26/"manifest.json").read_bytes()),"a10f871a97a48b994b9b8aa26283d6d273427646b390940cd0e0873053f268cc","prior manifest")
    preference={}
    for s in SPLITS:
        path=p26/(s+".jsonl")
        eq(sha(path.read_bytes()),m26["files"][s]["sha256"],"prior raw")
        preference[s]=read_jsonl(path)
        eq(sha(canonical(preference[s])),m26["files"][s]["fingerprint"],"prior content digest")
    p26fp=sha(canonical({"manifest":sha((p26/"manifest.json").read_bytes()),
                        "splits":{s:m26["files"][s]["fingerprint"] for s in SPLITS}}))
    prior_ids=set();prior_groups=set();prior_users=set()
    for source,field in ((instruction,"messages"),(preference,"prompt")):
        for rows in source.values():
            for r in rows:
                prior_ids.add(r["id"]);prior_groups.add(r["group_id"])
                prior_users.update(normalize(x["content"]) for x in r[field] if x["role"]=="user")
    records={};fps={};ids=set();groups={};members=defaultdict(list);specs={};task_keys={};prompts=set();counts={}
    for split in SPLITS:
        path=data/(split+".jsonl")
        rows=read_jsonl(path)
        eq(len(rows),COUNTS[split],"row count")
        fps[split]=sha(canonical(rows))
        eq(m["files"][split],{"sha256":sha(path.read_bytes()),"fingerprint":fps[split]},"split meta")
        records[split]=rows
        local_groups=set();langs=Counter();ops=Counter();results=Counter()
        for r in rows:
            eq(set(r),FIELDS,"RLVR exact schema")
            for name in ("id","group_id","language","provenance","license"):
                text=r[name];require(type(text) is str and text.strip()==text and text and
                not any(unicodedata.category(c) in ("Cc","Cs") for c in text),"valid metadata")
            lang=r["language"];op=r["operation"];args=r["operands"];gid=r["group_id"]
            require(lang in ("ar","en"),"language")
            want=oracle(op,args)
            eq(r["expected"],want,"independent arithmetic gold")
            eq(r["messages"],independent_messages(op,args,lang),"derived prompt")
            require(r["id"] not in ids|prior_ids and gid not in prior_groups,"ID/group disjoint")
            ids.add(r["id"]);eq(groups.setdefault(gid,split),split,"group assignment")
            local_groups.add(gid);members[gid].append(lang)
            eq(specs.setdefault(gid,[op,args]),[op,args],"same exact bilingual task")
            key=(op,*sorted(args)) if op in ("add","mul") else (op,*args)
            eq(task_keys.setdefault(key,gid),gid,"arithmetic key isolation")
            user=normalize(r["messages"][-1]["content"])
            require(user not in prompts|prior_users,"normalized prior or current user collision")
            prompts.add(user);langs[lang]+=1;ops[op]+=1;results[str(want)]+=1
        eq(dict(langs),{"ar":len(rows)//2,"en":len(rows)//2},"bilingual counts")
        eq(dict(ops),{op:len(rows)//4 for op in ("add","sub","mul","exact_div")},"operation balance")
        counts[split]={"records":len(rows),"groups":len(local_groups),"languages":dict(langs),
                       "operations":dict(ops),"expected_answer_counts":dict(results)}
    require(all(sorted(v)==["ar","en"] for v in members.values()),"bilingual groups")
    summary={"records":len(ids),"groups":len(groups),"splits":counts,"group_assignments":groups,
             "unique_normalized_user_prompts":len(prompts),"unique_arithmetic_keys":len(task_keys),
             "cross_split_group_overlap":0,"arithmetic_key_overlap_across_groups":0,
             "normalized_user_prompt_overlap":0,"prior_exact_user_prompt_overlap":0,
             "ch24_dataset_fingerprint":prior_report["dataset_fingerprint"],"ch26_dataset_fingerprint":p26fp,
             "semantic_independence_proven":False}
    eq(m["validation"],summary,"validation summary")
    f=report["frozen_data"]
    eq(f["fingerprint"],sha(canonical({"manifest":DATA_SHA,"splits":fps})),"dataset fingerprint")
    eq(f["split_fingerprints"],fps,"reported split fingerprints")
    eq(f["counts"],COUNTS,"reported count")
    for key in ("test","instruction_test","preference_test","pretraining_test"):
        for suffix in ("_tokens_encoded","_model_evaluations"):
            eq(f[key+suffix],0,"recorded held-out exclusion")
    # Do not pass test rows into BPE. Only the 32 train/val prompts are reconstructed.
    train_val={s:records[s] for s in ("train","val")}; del records
    e=independent_bpe()
    audit_template(ROOT/"artifacts",prior_report,prior_cfg,e)
    plan={}
    for rows in train_val.values():
        for r in rows:
            ids,*_=make_frames(r["messages"],e,prompt=True)
            require(len(ids)+8<=128,"prompt budget")
            plan[r["id"]]=ids
    eq(f["encoded_prompt_counts"],{"train":24,"val":8},"encoded prompts")
    eq(f["prompt_plan_sha256"],sha(canonical(plan)),"prompt plan")
    eq(f["max_prompt_tokens"],max(map(len,plan.values())),"prompt maximum")
    return train_val,plan,summary


def independent_answer(text,expected,*,completed,utf8_valid):
    """Independent regex + digit transliteration oracle, never eval or exec."""
    value=None
    if not completed:
        reason="incomplete"
    elif not utf8_valid:
        reason="invalid_utf8"
    else:
        try:
            raw=text.encode("utf-8",errors="strict")
        except UnicodeEncodeError:
            raw=None
        if raw is None:
            reason="invalid_utf8"
        elif len(raw)>64:
            reason="malformed"
        else:
            core=text.strip(" \t\r\n")
            # Regular-expression full match over only three fixed digit ranges.
            expressions=(
                (r"-?(?:0|[1-9][0-9]{0,3})","0123456789"),
                (r"-?(?:\u0660|[\u0661-\u0669][\u0660-\u0669]{0,3})","\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"),
                (r"-?(?:\u06f0|[\u06f1-\u06f9][\u06f0-\u06f9]{0,3})","\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9"),
            )
            for pattern,alphabet in expressions:
                if re.fullmatch(pattern,core):
                    ascii_number=core.translate(str.maketrans(alphabet,"0123456789"))
                    if ascii_number.startswith("-") and int(ascii_number)==0:
                        break
                    n=int(ascii_number)
                    if abs(n)<=9801:
                        value=n
                    break
            reason="malformed" if value is None else "correct" if value==expected else "incorrect"
    return {"expected":expected,"parsed":value,"reason":reason,"reward":int(reason=="correct")}


def audit_fixtures(fixtures):
    eq(len(fixtures),45,"explicit reward fixture inventory")
    names=set();counts=Counter()
    for f in fixtures:
        eq(set(f),{"name","spec","text","completed","utf8_valid","expected_reward",
                   "expected_reason","expected_parsed","actual","passed"},"fixture schema")
        require(f["name"] not in names,"duplicate fixture name");names.add(f["name"])
        require(type(f["text"]) is str and type(f["utf8_valid"]) is bool
                and type(f["completed"]) is bool,"fixture types")
        want=oracle(f["spec"]["operation"],f["spec"]["operands"])
        actual=independent_answer(f["text"],want,completed=f["completed"],utf8_valid=f["utf8_valid"])
        eq(f["actual"],actual,"independently scored fixture "+f["name"])
        eq([f["expected_reward"],f["expected_reason"],f["expected_parsed"]],
           [actual["reward"],actual["reason"],actual["parsed"]],"fixture label")
        eq(f["passed"],True,"recorded fixture pass")
        counts[actual["reason"]]+=1
    return {"fixture_count":len(fixtures),"reason_counts":dict(counts),"all_match":True}


def vocab_bytes():
    t=load(ROOT/"artifacts/tokenizer_ch02.json")
    eq(t["special_tokens"],{"pad":256,"bos":257,"eos":258},"token IDs")
    table={i:bytes([i]) for i in range(256)}
    for i,(a,b) in enumerate(t["merges"],259):
        require(a in table and b in table,"previous byte-merge IDs only")
        table[i]=table[a]+table[b]
    eq(len(table)+3,768,"byte table")
    return table


def check_rollouts(rows,records,plan,cfg):
    table=vocab_bytes()
    expected=[(model,split,r,i) for model in MODELS for split in ("train","val")
              for r in records[split] for i in range(5)]
    eq(len(rows),len(expected),"480 real generation rows")
    seed_set=set()
    for row,(model,split,r,i) in zip(rows,expected):
        eq(set(row),ROW_FIELDS,"rollout schema")
        for name in ("id","group_id","language","operation","operands","expected"):
            eq(row[name],r[name],"task provenance "+name)
        eq([row["model"],row["split"],row["sample_index"]],[model,split,i],"ordered rollout")
        eq(row["method"],"greedy" if i==0 else "sample","decoding method")
        eq(row["temperature"],0.0 if i==0 else 1.0,"temperature")
        eq(row["top_k"],None,"untruncated distribution top_k")
        seed=int(sha(f'{cfg["seed"]}|{r["id"]}|{i}'.encode("utf-8"))[:16],16) % (1<<63)
        eq(row["seed"],seed,"deterministic seed")
        if model=="base":
            require(seed not in seed_set,"unique task/sample seeds");seed_set.add(seed)
        eq(row["prompt_ids"],plan[r["id"]],"independently generated BPE prompt")
        gen=row["generated_ids"]
        require(type(gen) is list and 1<=len(gen)<=8 and
                all(type(k) is int and (k in table or k==258) for k in gen),"generated token budget/range")
        require(258 not in gen[:-1],"no interior EOS")
        complete=gen[-1]==258
        if complete:
            stop="eos";content=gen[:-1]
        else:
            eq(len(gen),8,"incomplete rollout reached token budget")
            stop="max_new_tokens";content=gen
        eq(row["stop_reason"],stop,"stop reason independently derived from IDs")
        raw=b"".join(table[k] for k in content)
        try:
            text=raw.decode("utf-8",errors="strict");valid=True
        except UnicodeDecodeError:
            text=raw.decode("utf-8",errors="replace");valid=False
        eq(row["text"],text,"displayed text")
        eq(row["utf8_valid"],valid,"decoded UTF8 flag")
        actual=independent_answer(text,oracle(r["operation"],r["operands"]),
                                  completed=complete,utf8_valid=valid)
        eq({k:row[k] for k in actual},actual,"independent reward "+r["id"])
    eq(len(seed_set),160,"seed count")
    return {"rollouts":len(rows),"greedy":96,"sample":384,"seed_count":len(seed_set),
            "test_tokens_encoded":0,"model_forwards":0}


def reconstruct_summaries(rows):
    summaries=[]
    for model in MODELS:
        for split in ("train","val"):
            for method in ("greedy","sample"):
                subset=[r for r in rows if (r["model"],r["split"],r["method"])==(model,split,method)]
                reasons=Counter(r["reason"] for r in subset)
                ids=defaultdict(list)
                for r in subset:
                    ids[r["id"]].append(r["reward"])
                width=1 if method=="greedy" else 4
                eq(len(ids),COUNTS[split],"summary prompt count")
                require(all(len(v)==width for v in ids.values()),"sample coverage")
                hits=sum(r["reward"] for r in subset)
                groups=[sum(v) for v in ids.values()] if method=="sample" else []
                summary={"model":model,"split":split,"method":method,"prompts":len(ids),
                         "attempts":len(subset),"correct":hits,"reward_mean":hits/len(subset)}
                summary.update({"reason_"+k:reasons[k] for k in REASONS})
                summary.update({"mixed_groups":sum(0<n<width for n in groups),
                                "all_zero_groups":groups.count(0),"all_one_groups":groups.count(width)})
                summaries.append(summary)
    return summaries


def independent_candidate(summaries,cfg):
    criteria=cfg["candidate_selection"]["criteria"]
    eq(criteria,["maximize mixed_groups","maximize correct","prefer sft on exact tie"],"selection criteria")
    eq(cfg["candidate_selection"]["eligible"],["sft","dpo"],"eligible candidates")
    eq(cfg["candidate_selection"]["split"],"train","selection split")
    eq(cfg["candidate_selection"]["method"],"sample","selection method")
    comp={r["model"]:{"mixed_groups":r["mixed_groups"],"correct":r["correct"]}
          for r in summaries if r["model"] in ("sft","dpo")
          and r["split"]=="train" and r["method"]=="sample"}
    a,b=comp["sft"],comp["dpo"]
    selected="dpo" if (b["mixed_groups"],b["correct"])>(a["mixed_groups"],a["correct"]) else "sft"
    return {k:cfg["candidate_selection"][k] for k in ("eligible","split","method","criteria")} | {
        "comparison":comp,"selected":selected,"selected_signal_present":comp[selected]["mixed_groups"]>0,
        "note":"Chapter 28 starting candidate only; reward variance at these sampled prompts does not establish reasoning, generalization, or future training success."}


def audit(artifacts):
    report=load(artifacts/"ch27_report.json")
    eq(report["chapter"],27,"report chapter");eq(report["status"],"PASS","report status")
    cfg=load(CONFIG)
    models=audit_sources(cfg,report)
    records,plan,data=audit_data(cfg,report)
    fixtures=audit_fixtures(report["reward_fixtures"])
    eq(set(report["artifacts"]),{"ch27_rollouts.jsonl","ch27_summary.csv"},"report artifact inventory")
    for f,m in report["artifacts"].items(): verify_meta(artifacts/f,m)
    rows=read_jsonl(artifacts/"ch27_rollouts.jsonl")
    rollouts=check_rollouts(rows,records,plan,cfg)
    eq(report["budget"],{"rollouts":480,"greedy":96,"sample":384,"model_updates":0},"report budget")
    summaries=reconstruct_summaries(rows)
    eq(report["summaries"],summaries,"independent aggregate summary")
    eq(read_csv(artifacts/"ch27_summary.csv"),[{k:str(v) for k,v in r.items()} for r in summaries],"CSV summary")
    chosen=independent_candidate(summaries,cfg)
    eq(report["candidate_selection"],chosen,"independent train-only selection")
    return {"chapter":27,"status":"PASS","method":"stdlib-only structural and numerical audit",
            "config_sha256":CONFIG_SHA,"dataset_manifest_sha256":DATA_SHA,
            "report":meta(artifacts/"ch27_report.json"),"rollout_file":meta(artifacts/"ch27_rollouts.jsonl"),
            "summary_file":meta(artifacts/"ch27_summary.csv"),"data_validation":data,
            "encoded_train_val_prompts":len(plan),"models":models,"fixtures":fixtures,
            "rollouts":rollouts,"summaries":summaries,"candidate_selection":chosen,
            "model_forward_calls_by_audit":0,"test_tokens_encoded_by_audit":0,
            "limitation":"Verifies recorded lineage, IDs, arithmetic, rewards and aggregation; no inference re-execution or reasoning/generalization claim."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=audit(args.artifacts)
    output=args.output or args.artifacts/"ch27_independent_audit.json"
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",
                      encoding="utf-8")
    print("PASS independent CH27 audit: 32 train/val prompts, 480 ordered rollouts, "
          "45 fixtures, three raw source-model fingerprints; no test encoding or model execution")
    print("SHA-256",sha(output.read_bytes()))


if __name__=="__main__":
    main()
