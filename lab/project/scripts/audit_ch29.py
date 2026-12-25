"""CH29: an independent audit with the standard library for the final comparison.

We restore the weight chain, pin the CH29 protocol, then re-tokenize the prompts, including
the held-out test, and compute the reward from the actual IDs without calling the model.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from audit_ch22 import ROOT, canonical, load, meta, require, sha, verify_meta
from audit_ch23 import independent_bpe
from audit_ch24 import make_frames, read_jsonl
from audit_ch25 import eq, read_csv
from audit_ch27 import (audit as audit27, audit_fixtures, DATA_SHA, FIELDS,
                         independent_messages, oracle, vocab_bytes, ROW_FIELDS, REASONS)
from audit_ch28 import audit as audit28, raw_reward

CONFIG = ROOT / "configs/evaluation/ch29.json"
CONFIG_SHA = "e19ea6a554467a14ab769427bf9cc7781ec2de6e9caad8a00277b065782cc171"
MODELS = ("base", "sft", "dpo", "bootstrap", "grpo")
COUNTS = {"train":24, "val":8, "test":8}
SPLITS = ("train", "val", "test")
METHODS = ("greedy", "sample")
CONTRASTS = (("base","sft"),("sft","dpo"),("sft","bootstrap"),("bootstrap","grpo"),("base","grpo"))


def check_protocol(cfg):
    eq(sha(CONFIG.read_bytes()), CONFIG_SHA, "predeclared CH29 protocol SHA-256")
    eq(cfg["chapter"], 29, "chapter")
    eq(cfg["seed"], 202627, "shared seed")
    eq(cfg["split_counts"], COUNTS, "split counts")
    eq(cfg["model"], {"context_length":128,"parameters":147776,"vocab_size":768}, "model geometry")
    eq(cfg["budget"], {"models":list(MODELS), "splits":list(SPLITS), "rollouts":1000,
                        "greedy":200, "sample":800, "model_updates":0,
                        "historical_train_val_rollouts":800,"test_rollouts":200}, "frozen evaluation budget")
    source = load(ROOT/"configs/evaluation/ch27.json")
    eq(cfg["generation"], source["generation"], "exact inherited decoding contract")
    eq(cfg["reward_contract"], source["reward_contract"], "exact inherited verifier contract")
    for name in ("threads", "device", "precision"):
        eq(cfg[name], source[name], "inherited execution " + name)
    for stem, entry in source["references"].items():
        eq(cfg["references"][stem], entry, "inherited source " + stem)
    required = {"artifacts/ch28_bootstrap.ckpt","artifacts/ch28_grpo.ckpt",
                "artifacts/ch27_report.json","artifacts/ch27_rollouts.jsonl",
                "artifacts/ch28_report.json","artifacts/ch28_eval_rollouts.jsonl",
                "configs/training/ch28.json"}
    paths = {d["path"] for d in cfg["references"].values()}
    require(required <= paths, "missing CH28 comparison sources")
    for name, ref in cfg["references"].items():
        path = ROOT / ref["path"]
        require(path.resolve().is_relative_to(ROOT.resolve()), "dependency path confinement")
        eq(sha(path.read_bytes()), ref["sha256"], "fixed input digest " + name)
    return {name: dict(ref) for name, ref in cfg["references"].items()}


def check_prior():
    """Rerun both independent predecessor audits, not model code."""
    past27, past28 = audit27(ROOT/"artifacts"), audit28(ROOT/"artifacts")
    eq(past27, load(ROOT/"artifacts/ch27_independent_audit.json"), "exact previous CH27 audit")
    eq(past28, load(ROOT/"artifacts/ch28_independent_audit.json"), "exact previous CH28 audit")
    fingerprints = {m:past27["models"][m]["model_sha256"] for m in MODELS[:3]}
    fingerprints["bootstrap"] = past28["bootstrap_checkpoint"]["model_sha256"]
    fingerprints["grpo"] = past28["terminal_checkpoint"]["model_sha256"]
    eq(past27["model_forward_calls_by_audit"], 0, "prior model execution")
    eq(past28["model_forwards_by_audit"], 0, "prior model execution")
    return fingerprints, {str(c):meta(ROOT/f"artifacts/ch{c}_independent_audit.json") for c in (27,28)}


def build_prompts(cfg):
    """Opening test here is allowed only after check_protocol() and check_prior()."""
    data = ROOT/"data/ch27"
    eq(sha((data/"manifest.json").read_bytes()), DATA_SHA, "original heldout manifest hash")
    manifest = load(data/"manifest.json")
    eq(set(manifest["files"]), set(SPLITS), "split inventory")
    encode = independent_bpe()
    records, ids, prompt_map = {}, set(), {}
    group_split, group_languages = {}, defaultdict(list)
    split_fingerprints = {}
    for split in SPLITS:
        rows = read_jsonl(data/(split+".jsonl"))
        eq(len(rows),COUNTS[split],"original split inventory")
        fp = sha(canonical(rows))
        split_fingerprints[split] = fp
        eq(manifest["files"][split], {"sha256":sha((data/(split+".jsonl")).read_bytes()),
                                     "fingerprint":fp}, "split bytes and data digest")
        records[split] = rows
        for r in rows:
            eq(set(r),FIELDS,"dataset exact fields")
            require(r["id"] not in ids,"duplicate dataset ID")
            ids.add(r["id"])
            eq(group_split.setdefault(r["group_id"],split),split,"group disjointness")
            group_languages[r["group_id"]].append(r["language"])
            eq(r["expected"],oracle(r["operation"],r["operands"]),"oracle gold")
            eq(r["messages"], independent_messages(r["operation"],r["operands"],r["language"]),
               "oracle derived message")
            prompt, *_ = make_frames(r["messages"],encode,prompt=True)
            require(len(prompt)+cfg["generation"]["max_new_tokens"]<=cfg["model"]["context_length"],
                    "fixed prompt length budget")
            prompt_map[r["id"]] = prompt
    require(all(sorted(v)==["ar","en"] for v in group_languages.values()),"bilingual pair coverage")
    data_fp = sha(canonical({"manifest":DATA_SHA,"splits":split_fingerprints}))
    result = {"counts":COUNTS,"split_fingerprints":split_fingerprints,"fingerprint":data_fp,
              "encoded_prompt_counts":COUNTS,"prompt_plan_sha256":sha(canonical(prompt_map)),
              "max_prompt_tokens":max(map(len,prompt_map.values())),"bilingual_groups":len(group_split)}
    return records,prompt_map,result


def check_rollouts(rows, records, prompts, cfg):
    table = vocab_bytes()
    inventory = {(m,s,r["id"],i):r for m in MODELS for s in SPLITS for r in sorted(records[s],key=lambda rec:rec["id"]) for i in range(5)}
    eq(len(rows),len(inventory),"1000 evaluation rows")
    order = list(inventory)
    actual_order = [(r["model"],r["split"],r["id"],r["sample_index"]) for r in rows]
    eq(actual_order,order,"ordered, unique complete evaluation inventory")
    seeds, gen_tokens, reasons, stop = set(),0,Counter(),Counter()
    for row,key in zip(rows,order):
        r=inventory[key]
        m,s,rid,i=key
        eq(set(row),ROW_FIELDS,"exact row fields")
        for name in ("id","group_id","language","operation","operands","expected"):
            eq(row[name],r[name],"row provenance "+name)
        eq(row["method"], "greedy" if i==0 else "sample","method")
        eq(row["temperature"],0.0 if i==0 else 1.0,"temperature")
        eq(row["top_k"],None,"full legal action support")
        seed=int(sha(f'{cfg["seed"]}|{rid}|{i}'.encode("utf-8"))[:16],16) % (1<<63)
        eq(row["seed"],seed,"paired deterministic seed")
        if m=="base":
            require(seed not in seeds,"seed collisions across prompt/sample")
            seeds.add(seed)
        gen_tokens += raw_reward(row,r,prompts[rid],table,cfg["generation"]["max_new_tokens"],
                                 cfg["model"]["context_length"],display=True)
        reasons[row["reason"]] += 1
        stop[row["stop_reason"]] += 1
    eq(len(seeds),200,"unique prompt/index seeds")
    return {"rollouts":len(rows),"greedy":200,"sample":800,"test_rollouts":200,
            "distinct_paired_seeds":len(seeds),"generated_token_count":gen_tokens,
            "all_reason_counts":dict(reasons),"all_stop_counts":dict(stop)}


def check_prior_parity(rows):
    idx={(r["model"],r["split"],r["id"],r["sample_index"]):r for r in rows}
    counts=Counter()
    for file in ("ch27_rollouts.jsonl","ch28_eval_rollouts.jsonl"):
        for r in read_jsonl(ROOT/"artifacts"/file):
            m = "sft" if r["model"] == "control_sft" else r["model"]
            original = {**r,"model":m}
            k=(m,r["split"],r["id"],r["sample_index"])
            require(k in idx,"missing previous comparison row")
            eq({f:idx[k][f] for f in original},original,"previous exact row "+str(k))
            counts[file] += 1
    eq(dict(counts),{"ch27_rollouts.jsonl":480,"ch28_eval_rollouts.jsonl":480},"previous row coverage")
    return {"prior_rows_compared":sum(counts.values()),"unique_train_val_rows":800,
            "matched_all_recorded_fields":True,"comparisons_by_source":dict(counts)}


def old_style_summaries(rows):
    """Independent CH27-compatible table, now all 5 x 3 x 2 combinations."""
    result=[]
    for m in MODELS:
        for s in SPLITS:
            for mode in METHODS:
                subset=[r for r in rows if (r["model"],r["split"],r["method"])==(m,s,mode)]
                by_prompt=defaultdict(list)
                for r in subset:
                    by_prompt[r["id"]].append(r["reward"])
                width=1 if mode=="greedy" else 4
                eq(len(by_prompt),COUNTS[s],"summary prompt count")
                require(all(len(v)==width for v in by_prompt.values()),"summary width")
                hits=sum(sum(v) for v in by_prompt.values())
                hist=Counter(r["reason"] for r in subset)
                entry={"model":m,"split":s,"method":mode,"prompts":len(by_prompt),
                       "attempts":len(subset),"correct":hits,"reward_mean":hits/len(subset)}
                entry.update({"reason_"+k:hist[k] for k in REASONS})
                groups=[sum(x) for x in by_prompt.values()] if mode=="sample" else []
                entry.update({"mixed_groups":sum(0<n<width for n in groups),
                              "all_zero_groups":groups.count(0),"all_one_groups":groups.count(width)})
                result.append(entry)
    return result


STOPS = ("eos","max_new_tokens","context_limit")


def metric_stats(rows):
    successes = sum(x["reward"] for x in rows)
    reasons = Counter(x["reason"] for x in rows)
    stop = Counter(x["stop_reason"] for x in rows)
    count = len(rows)
    tok = sum(len(x["generated_ids"]) for x in rows)
    return {"total":count,"successes":successes,"mean_reward":successes/count,
            "reason_counts":{r:reasons[r] for r in REASONS},"stop_counts":{k:stop[k] for k in STOPS},
            "eos_count":stop["eos"],"truncated_count":count-stop["eos"],
            "generated_token_count":tok,"mean_generated_tokens":tok/count}


def prompt_metric_map(rows):
    by_prompt=defaultdict(list)
    for row in rows:
        by_prompt[row["id"]].append(row)
    return {rid:sorted(entries,key=lambda x:x["sample_index"]) for rid,entries in sorted(by_prompt.items())}


def subset_summary(rows):
    entries=prompt_metric_map(rows)
    successful=sum(any(x["reward"] for x in values[1:]) for values in entries.values())
    return {"prompt_count":len(entries),"group_count":len({x["group_id"] for x in rows}),
            "greedy":metric_stats([x for x in rows if x["method"]=="greedy"]),
            "sample":metric_stats([x for x in rows if x["method"]=="sample"]),
            "pass_at_k":{"success_prompts":successful,"total_prompts":len(entries),
                         "rate":successful/len(entries),"k":4}}


def rich_model_metrics(rows):
    result={}
    for m in MODELS:
        result[m]={}
        for s in SPLITS:
            sub=[r for r in rows if r["model"]==m and r["split"]==s]
            pm=prompt_metric_map(sub)
            summary=subset_summary(sub)
            summary["languages"]={l:subset_summary([x for x in sub if x["language"]==l]) for l in ("ar","en")}
            summary["prompts"]=[]
            for rid,values in pm.items():
                hits=sum(x["reward"] for x in values[1:])
                summary["prompts"].append({"id":rid,"group_id":values[0]["group_id"],
                                           "language":values[0]["language"],"greedy_reward":values[0]["reward"],
                                           "sample_successes":hits,"sample_count":4,
                                           "sample_mean_reward":hits/4,"pass_at_k":int(hits>0)})
            result[m][s]=summary
    return result


def paired_bootstrap(group_counts, seed, reps):
    """Independent cluster resampling, preserving language-pair correlation."""
    data=[group_counts[k] for k in sorted(group_counts)]
    rng=random.Random(seed)
    values=[]
    for _ in range(reps):
        draws=[data[rng.randrange(len(data))] for _ in data]
        values.append(sum(x[0] for x in draws)/sum(x[1] for x in draws))
    values.sort()
    lower=(reps*25+999)//1000-1
    upper=(reps*975+999)//1000-1
    return {"method":"paired_bilingual_group_resampling","replicates":reps,"groups":len(data),
            "seed":seed,"lower":values[lower],"upper":values[upper],
            "percentile_interval":[0.025,0.975],"descriptive_only":True}


def paired_stat(pairs, cfg, label, split, mode):
    """Pairs: (old reward,new reward,bilingual group,IDs match or None)."""
    outcomes=Counter((a,b) for a,b,_,_ in pairs)
    count=len(pairs)
    good0=sum(x[0] for x in pairs)
    good1=sum(x[1] for x in pairs)
    cluster=defaultdict(lambda:[0,0])
    for a,b,g,_ in pairs:
        cluster[g][0]+=b-a
        cluster[g][1]+=1
    seed=int(sha(f'{cfg["metrics"]["bootstrap_seed"]}|{label}|{split}|{mode}'.encode())[:16],16)
    ci=paired_bootstrap(cluster,seed,cfg["metrics"]["bootstrap_replicates"])
    result={"total":count,"both_correct":outcomes[1,1],"both_wrong":outcomes[0,0],
            "improved":outcomes[0,1],"regressed":outcomes[1,0],
            "delta_rate":(good1-good0)/count,"mean_reward_before":good0/count,
            "mean_reward_after":good1/count,"cluster_bootstrap":ci}
    if mode!="pass_at_k":
        same=sum(bool(x[3]) for x in pairs)
        result.update({"same_generated_ids":same,"different_generated_ids":count-same})
    return result


def rich_pair_metrics(rows,cfg):
    result={}
    for m0,m1 in CONTRASTS:
        label=m0+"->"+m1
        result[label]={}
        for s in SPLITS:
            old=prompt_metric_map([r for r in rows if r["split"]==s and r["model"]==m0])
            new=prompt_metric_map([r for r in rows if r["split"]==s and r["model"]==m1])
            pairs={"greedy":[],"sample":[],"pass_at_k":[]}
            prompts=[]
            eq(set(old),set(new),"paired prompt set")
            for rid in old:
                a,b=old[rid],new[rid]
                group=a[0]["group_id"]
                local=[]
                for j in range(5):
                    eq(a[j]["sample_index"],j,"sample order")
                    eq(b[j]["sample_index"],j,"paired sample order")
                    row=(a[j]["reward"],b[j]["reward"],group,a[j]["generated_ids"]==b[j]["generated_ids"])
                    pairs["greedy" if j==0 else "sample"].append(row)
                    if j!=0: local.append(row)
                hits0=sum(x[0] for x in local);hits1=sum(x[1] for x in local)
                p0=int(hits0>0);p1=int(hits1>0)
                pairs["pass_at_k"].append((p0,p1,group,None))
                outcomes=Counter((x[0],x[1]) for x in local)
                prompts.append({"id":rid,"group_id":group,"language":a[0]["language"],
                                "greedy_before":a[0]["reward"],"greedy_after":b[0]["reward"],
                                "sample_successes_before":hits0,"sample_successes_after":hits1,
                                "sample_delta_rate":(hits1-hits0)/4,
                                "sample_both_correct":outcomes[1,1],"sample_both_wrong":outcomes[0,0],
                                "sample_improved":outcomes[0,1],"sample_regressed":outcomes[1,0],
                                "sample_same_generated_ids":sum(bool(x[3]) for x in local),
                                "pass_at_k_before":p0,"pass_at_k_after":p1})
            block={mode:paired_stat(pairs[mode],cfg,label,s,mode) for mode in pairs}
            block["prompts"]=prompts
            result[label][s]=block
    return result


def reconstruct_metrics(rows,cfg):
    return {"models":rich_model_metrics(rows),"paired":rich_pair_metrics(rows,cfg),
            "protocol":{"samples_per_prompt":4,"bootstrap_replicates":cfg["metrics"]["bootstrap_replicates"],
                        "bootstrap_seed":cfg["metrics"]["bootstrap_seed"],
                        "pass_at_k_definition":"observed_any_correct_among_fixed_samples",
                        "cluster_unit":"bilingual_problem_group_id","model_selection":False,"split_pooling":False,
                        "uncertainty":"descriptive_only_small_group_counts"}}


def audit(artifacts):
    cfg=load(CONFIG)
    fixed=check_protocol(cfg)
    digests, prior=check_prior()
    report=load(artifacts/"ch29_report.json")
    eq(report["chapter"],29,"report chapter")
    eq(report["status"],"PASS","report status")
    eq(report["config"],cfg,"the report has exact predeclared config")
    eq(report["config_sha256"],CONFIG_SHA,"report protocol hash")
    eq(report["budget"], {"rollouts":1000,"greedy":200,"sample":800,"model_updates":0,
                           "test_rollouts":200}, "reported budget")
    eq(report["handoff"],cfg["handoff"],"chronological handoff fixed before test")
    records,prompts,data=build_prompts(cfg)
    for k,v in data.items():
        if k!="bilingual_groups":
            eq(report["frozen_data"][k],v,"reported data lineage "+k)
    eq(report["frozen_data"]["test_tokens_encoded"],sum(len(prompts[r["id"]]) for r in records["test"]),
       "test prompt token count")
    eq(report["frozen_data"]["test_model_evaluations"],200,"test evaluation count")
    for flag in ("test_training_updates","instruction_test_model_evaluations","preference_test_model_evaluations",
                 "pretraining_test_model_evaluations"):
        eq(report["frozen_data"][flag],0,"heldout usage exclusion "+flag)
    eq(report["frozen_data"]["historical_prompt_plan_sha256"],
       load(ROOT/"artifacts/ch27_report.json")["frozen_data"]["prompt_plan_sha256"],"previous prompt plan hash")
    eq(report["test_gate"],{"all_models_preloaded":True,"prior_references_verified":True,
                            "historical_parity_before_test_encoding":True,"test_opened_after_gate":True,
                            "selected_from_test":False},"reported preflight gate and nonselection")
    eq(report["environment"],{"torch":"2.5.1+cpu","device":"cpu","dtype":"float32",
                              "threads":1,"deterministic_algorithms":True},"recorded evaluation environment")
    eq(set(report["models"]),set(MODELS),"reported model inventory")
    model_checks={}
    for name in MODELS:
        rec=report["models"][name]
        eq(rec["checkpoint_sha256"],fixed[name+"_checkpoint"]["sha256"],"recorded source weight file")
        eq(rec["model_sha256_before"],digests[name],"raw weight digest before")
        eq(rec["model_sha256_after"],digests[name],"raw weight digest after")
        eq(rec["parameter_count"],147776,"parameter count")
        eq(rec["checkpoint_path"],fixed[name+"_checkpoint"]["path"],"checkpoint path")
        source_name=name+"_report" if name in MODELS[:3] else "ch28_report"
        source_report=load(ROOT/fixed[source_name]["path"])
        source_ckpt=source_report["checkpoint"] if name in MODELS[:3] else source_report[name]["checkpoint"]
        eq(rec["binding"],source_ckpt["binding"],"recorded inherited checkpoint binding")
        eq(rec["source_report_sha256"],fixed[source_name]["sha256"],"recorded source report digest")
        eq(rec["checkpoint_bytes"],source_ckpt["bytes"],"recorded checkpoint size")
        for flag in ("frozen","eval_mode","gradients_absent","python_rng_unchanged",
                     "torch_rng_unchanged","checkpoint_file_unchanged"):
            eq(rec[flag],True,"reported inference guard "+flag)
        model_checks[name]={"weight_payload_sha256":digests[name],
                            "checkpoint":meta(ROOT/fixed[name+"_checkpoint"]["path"]),
                            "reported_model_guard_flags":{k:rec[k] for k in ("frozen","eval_mode","gradients_absent",
                           "python_rng_unchanged","torch_rng_unchanged","checkpoint_file_unchanged")}}
    eq(set(report["artifacts"]),{"ch29_rollouts.jsonl","ch29_summary.csv"},"output inventory")
    for name,metadata in report["artifacts"].items():
        verify_meta(artifacts/name,metadata)
    rows=read_jsonl(artifacts/"ch29_rollouts.jsonl")
    runtime=check_rollouts(rows,records,prompts,cfg)
    parity=check_prior_parity(rows)
    h=report["historical_parity"]
    eq(h["checked_rows"],800,"reported prior coverage")
    eq(h["matched_rows"],800,"reported exact prior coverage")
    eq(h["all_exact"],True,"reported prior parity")
    eq(h["by_model"],{m:160 for m in MODELS},"prior coverage by model")
    eq(h["ch28_sft_alias_rows"],160,"prior duplicate SFT alias")
    basic=old_style_summaries(rows)
    eq(report["summaries"],basic,"independent legacy summary")
    eq(read_csv(artifacts/"ch29_summary.csv"),[{k:str(v) for k,v in r.items()} for r in basic],
       "independent CSV table")
    metrics=reconstruct_metrics(rows,cfg)
    eq(report["metrics"],metrics,"independent model, language, prompt & paired-group metrics")
    fixtures=audit_fixtures(report["reward_fixtures"])
    # Hash all preregistered sources again, including all five checkpoints.
    eq(check_protocol(cfg),fixed,"source bytes unchanged during audit")
    test_metrics={}
    for name in MODELS:
        bench=metrics["models"][name]["test"]
        test_metrics[name]={"greedy_success":bench["greedy"]["successes"],
                            "greedy_total":bench["greedy"]["total"],
                            "sample_success":bench["sample"]["successes"],
                            "sample_total":bench["sample"]["total"],
                            "pass_at_4":bench["pass_at_k"]}
    return {"chapter":29,"status":"PASS","config_sha256":CONFIG_SHA,
            "method":"independent stdlib reconstruction, no model/runner/metrics import",
            "preregistered_source_hashes_verified":len(fixed),"prior_audits":prior,
            "raw_model_weight_checks":model_checks,"data":data,"rollouts":runtime,
            "historical_parity":parity,"audited_artifacts":report["artifacts"],
            "report":meta(artifacts/"ch29_report.json"),"verifier_fixtures":fixtures,
            "legacy_summary_rows_verified":len(basic),"full_nested_metrics_match":True,
            "paired_contrasts":metrics["paired"],"test_results":test_metrics,
            "model_forward_calls_by_audit":0,"optimizer_updates_by_audit":0,
            "test_prompts_tokenized_by_audit":8,"test_rows_reward_reconstructed":200,
            "scope_limitations":[
                "Source hashes, stored prior audits and raw model payload lineage are independently verified.",
                "Independent tokenization, reward, UTF-8, legal IDs, seed, parity and full aggregation checks do not execute inference.",
                "Logged runtime checks and ordering claims are cross-checked for consistency, not independently observed.",
                "No inference re-execution, optimizer activity, model selection, generalization or causal inference claimed.",
                "Only four bilingual test problem groups; the cluster intervals are descriptive and do not prove a population effect."
            ]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=ROOT/"artifacts")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=audit(args.artifacts)
    output=args.output or args.artifacts/"ch29_independent_audit.json"
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n",
                      encoding="utf-8")
    print("PASS independent CH29 audit: 5 raw weight payloads; 40 prompts; 1000 rows incl. 200 test; "
          "960 historical row checks (800 unique); 45 verifier fixtures; all legacy and rich paired metrics.")
    print("SHA-256",sha(output.read_bytes()))


if __name__=="__main__":
    main()
