"""CH26: direct preference fine-tuning DPO from the SFT weight and a frozen matching reference."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from shutil import copyfile
from tempfile import TemporaryDirectory
import torch
from run_ch23 import ROOT, digest, file_meta, require, write_csv, write_json
from run_ch25 import prepare as prepare_sft, open_sft_selected_checkpoint
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.chat_generation import generate_chat
from arabic_llm.chat_template import Message
from arabic_llm.dpo import DPOTrainer, evaluate_dpo
from arabic_llm.dpo_checkpoint import DPOBinding, save_dpo_checkpoint, load_dpo_checkpoint
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.preference_data import load_preference_splits, collate_preference_records
from arabic_llm.sft_checkpoint import model_digest

CONFIG = ROOT / "configs/training/ch26.json"
CONFIG_SHA256 = "1a47785d10f19dfe34bfac66984e5c90d70fb61a3bef50b11754cfaa2f777216"
REPORT, HISTORY, EPOCHS, CHECKPOINT, GENERATIONS = (
    "ch26_report.json", "ch26_history.csv", "ch26_epochs.csv",
    "ch26_dpo.ckpt", "ch26_generations.json")
FILES = (REPORT, HISTORY, EPOCHS, CHECKPOINT, GENERATIONS)

def chunks(records, size):
    return tuple(tuple(records[i:i + size]) for i in range(0, len(records), size))

def length_rows(batches):
    """The answer length in the tokens counted in the loss (with EOS)."""
    return [{"id": rid, "chosen": int(c), "rejected": int(r)}
            for b in batches
            for rid, c, r in zip(b.record_ids, b.chosen.assistant_candidate_mask.sum(dim=1).tolist(),
                                b.rejected.assistant_candidate_mask.sum(dim=1).tolist())]

def length_summary(rows):
    c, r = [x["chosen"] for x in rows], [x["rejected"] for x in rows]
    return {"pair_count": len(rows), "chosen_targets": sum(c), "rejected_targets": sum(r),
            "chosen_min": min(c), "chosen_max": max(c), "chosen_mean": sum(c)/len(c),
            "rejected_min": min(r), "rejected_max": max(r), "rejected_mean": sum(r)/len(r),
            "chosen_longer_pairs": sum(x > y for x,y in zip(c,r)),
            "rejected_longer_pairs": sum(x < y for x,y in zip(c,r)),
            "equal_length_pairs": sum(x == y for x,y in zip(c,r))}

def reference_guard(reference, policy=None):
    """No shared memory between the two copies of the model."""
    require(not any(p.requires_grad or p.grad is not None for p in reference.parameters())
            and not any(m.training for m in reference.modules()), "reference not frozen/eval")
    if policy is not None:
        require(all(p.requires_grad for p in policy.parameters()), "policy must be trainable")
        ptrs = {p.untyped_storage().data_ptr() for p in reference.parameters()}
        require(not any(p.untyped_storage().data_ptr() in ptrs for p in policy.parameters()),
                "shared reference and policy storage")

def prepare():
    """Check the identity, restore the two copies independently, then tokenize train/val only."""
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH26 config SHA-256 mismatch")
    cfg = json.loads(raw)
    refs = cfg["references"]
    for key, ref in refs.items():
        require(file_meta(ROOT / ref["path"])["sha256"] == ref["sha256"], f"dependency: {key}")
    def path(key):
        return ROOT / refs[key]["path"]
    # CH25.prepare sets CPU determinism once; the same plan is used for the two independent loads.
    sp = prepare_sft()
    policy, sft_report, _ = open_sft_selected_checkpoint(path("sft_checkpoint"),path("sft_report"),
                                                         prepared=sp)
    reference, ref_report, _ = open_sft_selected_checkpoint(path("sft_checkpoint"),path("sft_report"),
                                                            prepared=sp)
    tokenizer = sp["tokenizer"]
    require(sft_report == ref_report, "SFT report drift")
    del sp
    reference.requires_grad_(False)
    reference.eval()
    reference_guard(reference, policy)
    policy_sha, reference_sha = model_digest(policy), model_digest(reference)
    require(policy_sha == reference_sha == sft_report["checkpoint"]["model_sha256"],
            "initial policy and reference must be bit-identical SFT")
    profile = policy.config
    require(profile.context_length == cfg["batching"]["context_length"]
            and profile == reference.config and torch.get_num_threads() == cfg["threads"]
            and torch.are_deterministic_algorithms_enabled()
            and all(p.dtype == torch.float32 and p.device.type == "cpu"
                    for model in (policy, reference) for p in model.parameters()),
            "wrong geometry or runtime")
    data = load_preference_splits(ROOT)  # test: a check of the schema and fingerprints alone
    records = {s: data.splits[s] for s in ("train","val")}
    budget = cfg["budget"]
    require({s: len(v) for s,v in data.splits.items()} ==
            {"train":budget["train_pairs"],"val":budget["val_pairs"],
             "test":budget["test_pairs"]}, "split counts")
    require(all({r.language for r in rows} == {"ar","en"} for rows in records.values()),
            "language coverage")
    size, accumulation = cfg["batching"]["batch_size"], cfg["batching"]["accumulation_steps"]
    def collate(recs):
        return collate_preference_records(recs,tokenizer,max_context=profile.context_length)
    fixed_batches = {s:tuple(collate(b) for b in chunks(recs,size)) for s,recs in records.items()}
    lengths = {s:length_rows(batches) for s,batches in fixed_batches.items()}
    targets = {s:length_summary(rows) for s,rows in lengths.items()}
    plan, plan_batches = [], []
    for epoch in range(1,cfg["epochs"]+1):
        order = list(range(len(records["train"])))
        random.Random(cfg["data_order_seed"]+epoch).shuffle(order)
        groups = chunks(chunks(order,size),accumulation)
        windows, specs = [], []
        for i,microbatches in enumerate(groups,1):
            batches = tuple(collate(tuple(records["train"][j] for j in mb)) for mb in microbatches)
            specs.append({"window":i,"microbatch_record_ids":[list(b.record_ids) for b in batches],
                          "microbatch_pair_counts":[b.pair_count for b in batches],
                          "microbatch_chosen_targets":[b.chosen.assistant_candidate_count for b in batches],
                          "microbatch_rejected_targets":[b.rejected.assistant_candidate_count for b in batches],
                          "pair_count":sum(b.pair_count for b in batches)})
            windows.append(batches)
        ids = [rid for spec in specs for mb in spec["microbatch_record_ids"] for rid in mb]
        require(Counter(ids)==Counter(r.id for r in records["train"]), "pair coverage")
        require(len(windows)==budget["windows_per_epoch"]
                and sum(len(w) for w in windows)==budget["micro_batches_per_epoch"]
                and sum(x["pair_count"] for x in specs)==budget["train_pairs"]
                and sum(sum(x["microbatch_chosen_targets"]) for x in specs)==targets["train"]["chosen_targets"]
                and sum(sum(x["microbatch_rejected_targets"]) for x in specs)==targets["train"]["rejected_targets"],
                "window budget")
        plan.append({"epoch":epoch,"shuffle_seed":cfg["data_order_seed"]+epoch,"windows":specs})
        plan_batches.append(tuple(windows))
    require(sum(len(x["windows"]) for x in plan)==budget["total_attempted_windows"]
            and cfg["epochs"]*budget["train_pairs"]==budget["total_train_pairs"],"total budget")
    frozen = {"dataset_fingerprint":data.fingerprint,"split_fingerprints":dict(data.split_fingerprints),
              "references":refs,"records":{s:len(rs) for s,rs in data.splits.items()},
              "assistant_target_lengths":lengths,"assistant_targets_per_pass":targets,
              "valid_targets_per_pass":{s:{"chosen":sum(b.chosen.target_count for b in batches),
                                           "rejected":sum(b.rejected.target_count for b in batches)}
                                        for s,batches in fixed_batches.items()},
              "test_policy":"schema/hash validation only; no test tokenization or forwarding",
              "preference_test_tokens_encoded":0,"preference_test_model_evaluations":0,
              "instruction_test_tokens_encoded":0,"instruction_test_model_evaluations":0,
              "pretraining_test_tokens_encoded":0,"pretraining_test_model_evaluations":0,
              "plan_sha256":digest(plan)}
    return dict(cfg=cfg,tokenizer=tokenizer,records=records,profile=profile,policy=policy,
                reference=reference,initial_sha=policy_sha,sft_report=sft_report,
                fixed_batches=fixed_batches,data_plan=plan,plan_batches=plan_batches,frozen=frozen)

def make_binding(prepared, observation):
    refs = prepared["cfg"]["references"]
    return DPOBinding(model_config=prepared["profile"],tokenizer_sha256=refs["tokenizer"]["sha256"],
        template_sha256=refs["template"]["sha256"],
        dataset_manifest_sha256=refs["dataset_manifest"]["sha256"],
        dataset_fingerprint=prepared["frozen"]["dataset_fingerprint"],
        sft_checkpoint_sha256=refs["sft_checkpoint"]["sha256"],
        reference_model_sha256=prepared["initial_sha"],dpo_config_sha256=CONFIG_SHA256,
        beta=prepared["cfg"]["beta"],selected_epoch=observation["epoch"],
        selected_updates=observation["successful_updates"],selected_val_loss=observation["val"]["mean_loss"])

def generation_records(model, prepared):
    cfg, tokenizer = prepared["cfg"], prepared["tokenizer"]
    g = cfg["generation"]
    require(g["split"]=="val","only predetermined validation prompts")
    by_id = {r.id:r for r in prepared["records"]["val"]}
    rows = [by_id[rid] for rid in g["record_ids"]]
    require(len(rows)==2 and {r.language for r in rows}=={"ar","en"}
            and len({r.group_id for r in rows})==1,"generation bilingual group")
    out = []
    for r in rows:
        kw = dict(max_new_tokens=g["max_new_tokens"],
                  tokenizer_path=ROOT/cfg["references"]["tokenizer"]["path"])
        out.append({"id":r.id,"language":r.language,"split":"val",
                    "messages":[asdict(m) for m in r.prompt],"chosen":r.chosen,"rejected":r.rejected,
                    "greedy":asdict(generate_chat(model,tokenizer,r.prompt,**kw,temperature=0.0)),
                    "sampling":asdict(generate_chat(model,tokenizer,r.prompt,**kw,**g["sampling"]))})
    return out

def fixed_eval(model, prepared):
    reference_guard(prepared["reference"],model)
    return {s:asdict(evaluate_dpo(model,prepared["reference"],batches,beta=prepared["cfg"]["beta"]))
            for s,batches in prepared["fixed_batches"].items()}

def select_epoch(observations, epochs):
    """Completed training epochs only; the baseline and generation are not used in the selection."""
    require(type(epochs) is int and epochs>=1 and len(observations)==epochs+1
            and all(type(o["epoch"]) is int and o["epoch"]==i for i,o in enumerate(observations)),
            "invalid epoch history")
    for o in observations:
        value=o["val"]["mean_loss"]
        require(type(value) in (float,int) and math.isfinite(value) and value>=0,
                "validation pair loss must be finite and nonnegative")
    return min(observations[1:],key=lambda o:(o["val"]["mean_loss"],o["epoch"]))["epoch"]

def selected_metadata(trace, observations, prepared):
    epoch=select_epoch(observations,prepared["cfg"]["epochs"])
    t=trace[epoch-1]
    return {"filename":CHECKPOINT,"sha256":t["candidate_sha256"],"bytes":t["candidate_bytes"],
            "selected_epoch":epoch,"successful_updates":t["successful_updates"],
            "attempted_windows":t["attempted_windows"],"model_sha256":t["model_sha256"],
            "val_loss":t["val_loss"],"binding":make_binding(prepared,observations[epoch]).to_dict(),
            "weights_only":True,"resumable_training":False}

def epoch_csv_row(e):
    return {"epoch":e["epoch"],"attempted_windows":e["attempted_windows"],
            "successful_updates":e["successful_updates"],"skipped_windows":e["skipped_windows"],
            "consumed_pairs":e["consumed_pairs"],"updated_pairs":e["updated_pairs"],
            **{f"{s}_{k}":v for s in ("train","val") for k,v in e[s].items()}}

def open_dpo_selected_checkpoint(path, report_path, *, prepared=None):
    """Rebuilds the link from the pinned artifacts outside the DPO checkpoint."""
    if prepared is None:
        prepared=prepare()
    cfg=prepared["cfg"]
    report=json.loads(Path(report_path).read_bytes())
    require(report["chapter"]==26 and report["status"]=="PASS"
            and report["config_sha256"]==CONFIG_SHA256 and report["config"]==cfg
            and report["frozen_data"]==prepared["frozen"]
            and report["model"]==prepared["profile"].to_dict()
            and report["initial_model_sha256"]==prepared["initial_sha"]
            and report["run"]["data_plan"]==prepared["data_plan"]
            and all(report["reference"][k]==prepared["initial_sha"] for k in
                    ("initial_model_sha256","terminal_model_sha256","selected_reload_model_sha256")),
            "CH26 report identity mismatch")
    observations,trace=report["run"]["observations"],report["run"]["selection_trace"]
    require(len(trace)==cfg["epochs"],"wrong candidate trace length")
    epoch=select_epoch(observations,cfg["epochs"])
    best=math.inf
    for i,t in enumerate(trace,1):
        o=observations[i]
        loss=o["val"]["mean_loss"]
        require(t["epoch"]==i and t["val_loss"]==loss and t["selected_at_epoch"] is (loss<best)
                and t["attempted_windows"]==i*cfg["budget"]["windows_per_epoch"]
                and o["attempted_windows"]==t["attempted_windows"]
                and type(t["successful_updates"]) is int and o["successful_updates"]==t["successful_updates"]
                and 0<=t["successful_updates"]<=o["attempted_windows"]
                and o["val"]["pair_count"]==cfg["budget"]["val_pairs"]
                and all(type(t[k]) is str and len(t[k])==64
                        and all(c in "0123456789abcdef" for c in t[k])
                        for k in ("candidate_sha256","model_sha256"))
                and type(t["candidate_bytes"]) is int and t["candidate_bytes"]>0,
                "invalid candidate trace")
        best=min(best,loss)
    expected=selected_metadata(trace,observations,prepared)
    require(report["checkpoint"]==expected,"inconsistent selected checkpoint")
    meta=file_meta(Path(path))
    require(meta["sha256"]==expected["sha256"] and meta["bytes"]==expected["bytes"],
            "selected checkpoint bytes mismatch")
    model=load_dpo_checkpoint(path,make_binding(prepared,observations[epoch]),
                              tokenizer_path=ROOT/cfg["references"]["tokenizer"]["path"])
    require(model_digest(model)==expected["model_sha256"],"loaded weight digest mismatch")
    require(fixed_eval(model,prepared)=={s:observations[epoch][s] for s in ("train","val")},
            "loaded DPO metrics mismatch")
    return model,report,prepared

def execute_run(prepared, output):
    cfg,model,reference=prepared["cfg"],prepared["policy"],prepared["reference"]
    h,lr,budget=cfg["optimizer"],cfg["lr"],cfg["budget"]
    profile=prepared["profile"]
    require(sum(p.numel() for p in model.parameters())==147776,"unexpected parameter count")
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    optimizer=ReferenceAdamW(model.parameters(),lr=lr["peak_lr"],betas=tuple(h["betas"]),
                             eps=h["eps"],weight_decay=h["weight_decay"])
    initial_optimizer_states=len(optimizer.state)
    require(initial_optimizer_states==0,"DPO optimizer state is not fresh")
    schedule=WarmupCosineSchedule(total_steps=budget["total_attempted_windows"],
                                  warmup_steps=h["warmup_steps"],**lr)
    trainer=DPOTrainer(model,reference,optimizer,schedule,beta=cfg["beta"],
                       accumulation_steps=cfg["batching"]["accumulation_steps"],
                       max_grad_norm=cfg["max_grad_norm"])
    history,observations,trace=[],[],[]
    def observe(epoch):
        return {"epoch":epoch,"attempted_windows":trainer.attempted_windows,
                "successful_updates":trainer.completed_updates,
                "skipped_windows":trainer.attempted_windows-trainer.completed_updates,
                "consumed_pairs":sum(w["pair_count"] for w in history),
                "updated_pairs":sum(w["pair_count"] for w in history if not w["skipped"]),
                **fixed_eval(model,prepared)}
    observations.append(observe(0))
    for s in ("train","val"):
        baseline=observations[0][s]
        require(abs(baseline["mean_loss"]-math.log(2.0))<1e-6 and baseline["mean_margin"]==0.0
                and baseline["accuracy"]==0.5 and baseline["tie_count"]==budget[f"{s}_pairs"],
                "identical reference/policy should give log(2), zero margin and all ties")
    gen_before=generation_records(model,prepared)
    require(model_digest(model)==prepared["initial_sha"],"diagnostics mutated SFT policy")
    ref_initial_sha=model_digest(reference)
    require(ref_initial_sha==prepared["initial_sha"],"diagnostics mutated SFT reference")
    best=math.inf
    with TemporaryDirectory(prefix="ch26-candidate-",dir=output) as scratch:
        candidate=Path(scratch)/CHECKPOINT
        for ep,(plan,windows) in enumerate(zip(prepared["data_plan"],prepared["plan_batches"]),1):
            for spec,batches in zip(plan["windows"],windows):
                result=trainer.train_window(batches)
                require(result.pair_count==spec["pair_count"],"pair count drift")
                history.append({"epoch":ep,"window":spec["window"],
                    **{k:json.dumps(spec[k],separators=(",",":")) for k in
                       ("microbatch_record_ids","microbatch_pair_counts",
                        "microbatch_chosen_targets","microbatch_rejected_targets")},
                    **asdict(result),"successful_updates_after":trainer.completed_updates,
                    "attempted_windows_after":trainer.attempted_windows})
            o=observe(ep)
            observations.append(o)
            require(o["attempted_windows"]==budget["windows_per_epoch"]*ep
                    and o["consumed_pairs"]==budget["train_pairs"]*ep,"epoch coverage")
            require(model_digest(reference)==ref_initial_sha,"reference weights mutated")
            save_dpo_checkpoint(candidate,model,make_binding(prepared,o))
            candidate_meta=file_meta(candidate)
            loss=o["val"]["mean_loss"]
            improves=loss<best
            trace.append({"epoch":ep,"val_loss":loss,"selected_at_epoch":improves,
                          "attempted_windows":trainer.attempted_windows,
                          "successful_updates":trainer.completed_updates,"model_sha256":model_digest(model),
                          "candidate_sha256":candidate_meta["sha256"],"candidate_bytes":candidate_meta["bytes"]})
            if improves:
                best=loss
                copyfile(candidate,output/CHECKPOINT)
            candidate.unlink()
            print(f"epoch={ep:02d} train_loss={o['train']['mean_loss']:.6f} val_loss={loss:.6f} "
                  f"val_accuracy={o['val']['accuracy']:.3f} updates={trainer.completed_updates}",flush=True)
    selected=selected_metadata(trace,observations,prepared)
    terminal_sha=model_digest(model)
    reference_guard(reference,model)
    ref_terminal_sha=model_digest(reference)
    require(ref_terminal_sha==ref_initial_sha,"reference weights mutated")
    winning=observations[selected["selected_epoch"]]
    # reloading the winning weight after the epochs are over, not a choice by generation.
    selected_model=load_dpo_checkpoint(output/CHECKPOINT,make_binding(prepared,winning),
                                       tokenizer_path=ROOT/cfg["references"]["tokenizer"]["path"])
    require(model_digest(selected_model)==selected["model_sha256"],"wrong selected weights")
    metrics=fixed_eval(selected_model,prepared)
    require(all(metrics[s]==winning[s] for s in ("train","val")),"reloaded metrics differ")
    selected_generation=generation_records(selected_model,prepared)
    require(model_digest(selected_model)==selected["model_sha256"],"generation mutated weights")
    ref_reloaded_sha=model_digest(reference)
    require(ref_reloaded_sha==ref_initial_sha,"reference mutated during selected reload")
    reference_guard(reference,selected_model)
    write_csv(output/HISTORY,history)
    write_csv(output/EPOCHS,[epoch_csv_row(o) for o in observations])
    write_json(output/GENERATIONS,{"chapter":26,
        "selection_scope":"minimum validation pair loss; generation not a selection metric",
        "config":cfg["generation"],"base_model_sha256":prepared["initial_sha"],
        "selected_model_sha256":selected["model_sha256"],"selected_epoch":selected["selected_epoch"],
        "before":gen_before,"selected":selected_generation,
        "limitations":"raw completions, including malformed UTF-8 if flagged; no capability claim"})
    terminal=observations[-1]
    train_lengths=prepared["frozen"]["assistant_targets_per_pass"]["train"]
    report={"chapter":26,"status":"PASS","config_sha256":CONFIG_SHA256,"config":cfg,
            "model":profile.to_dict(),"parameters":sum(p.numel() for p in model.parameters()),
            "environment":{"torch":str(torch.__version__),"device":"cpu","precision":"fp32",
                           "threads":torch.get_num_threads(),"interop_threads":torch.get_num_interop_threads(),
                           "deterministic_algorithms":torch.are_deterministic_algorithms_enabled()},
            "frozen_data":prepared["frozen"],"initial_model_sha256":prepared["initial_sha"],
            "base":{"selected_epoch":prepared["sft_report"]["checkpoint"]["selected_epoch"],
                    "model_sha256":prepared["initial_sha"],
                    "checkpoint_sha256":cfg["references"]["sft_checkpoint"]["sha256"],
                    "new_optimizer_initial_state_count":initial_optimizer_states},
            "reference":{"initial_model_sha256":ref_initial_sha,"terminal_model_sha256":ref_terminal_sha,
                         "selected_reload_model_sha256":ref_reloaded_sha,
                         "all_parameters_frozen":True,"eval_mode":True,"storage_disjoint_checked":True,
                         "optimizer_excluded":True,"verified_unchanged_at_each_epoch":True},
            "run":{"data_plan":prepared["data_plan"],"observations":observations,"selection_trace":trace,
                   "planned_windows":budget["total_attempted_windows"],
                   "attempted_windows":terminal["attempted_windows"],
                   "successful_updates":terminal["successful_updates"],
                   "skipped_windows":terminal["skipped_windows"],"consumed_pairs":terminal["consumed_pairs"],
                   "updated_pairs":terminal["updated_pairs"],
                   "consumed_chosen_targets":cfg["epochs"]*train_lengths["chosen_targets"],
                   "consumed_rejected_targets":cfg["epochs"]*train_lengths["rejected_targets"],
                   "terminal_model_sha256":terminal_sha,
                   "optimizer_final_state_count":len(optimizer.state),"selected_reload_metrics_exact":True},
            "checkpoint":selected,
            "outputs":{name:file_meta(output/name) for name in (HISTORY,EPOCHS,GENERATIONS)},
            "limitations":["Tiny Frozen educational model and 24 train/8 val preference pairs.",
                           "Sum of assistant log-probabilities including EOS; lengths differ.",
                           "DPO reward accuracy compares policy-vs-reference gaps; ties count as one half.",
                           "DPO pair loss is not language-model token NLL or perplexity.",
                           "Validation used for selection, not untouched estimate of generalization.",
                           "No test model evaluation here; no capability or deployment claim.",
                           "Checkpoint is weights-only, not resumable optimizer/RNG state."]}
    write_json(output/REPORT,report)
    print(f"PASS CH26 selected epoch={selected['selected_epoch']} val_loss={selected['val_loss']:.6f}",
          flush=True)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    parser.add_argument("--generate-from",type=Path)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--temperature",type=float,default=0.0)
    parser.add_argument("--top-k",type=int)
    parser.add_argument("--seed",type=int,default=202626)
    parser.add_argument("--max-new-tokens",type=int,default=16)
    args=parser.parse_args()
    if args.generate_from is not None:
        model,report,prepared=open_dpo_selected_checkpoint(
            args.generate_from,args.report or args.generate_from.parent/REPORT)
        if args.prompt is None:
            generated=generation_records(model,prepared)
        else:
            generated=[asdict(generate_chat(model,prepared["tokenizer"],(Message("user",args.prompt),),
                max_new_tokens=args.max_new_tokens,temperature=args.temperature,top_k=args.top_k,
                seed=args.seed,tokenizer_path=ROOT/prepared["cfg"]["references"]["tokenizer"]["path"]))]
        print(json.dumps({"selected_epoch":report["checkpoint"]["selected_epoch"],
                          "checkpoint":file_meta(args.generate_from),"generated":generated},
                         ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False))
        return
    if (args.prompt is not None or args.report is not None or args.temperature!=0.0
            or args.top_k is not None or args.seed!=202626 or args.max_new_tokens!=16):
        parser.error("generation options require --generate-from")
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    require(not any((output/name).exists() for name in FILES),
            "CH26 artifacts already exist; use a fresh --output-dir")
    execute_run(prepare(),output)

if __name__=="__main__":
    main()
