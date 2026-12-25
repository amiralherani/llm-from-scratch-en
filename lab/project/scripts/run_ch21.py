"""CH21: continuous training against a real save and resume in a new Python process."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import torch
from arabic_llm.accumulation import AccumulationEngine
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.checkpoint_io import read_checkpoint
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import build_packed_dataset, make_packed_loader
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.precision import LossScaler, PrecisionPolicy
from arabic_llm.pretrain_steps import evaluate_packed
from arabic_llm.training_checkpoint import (
    CheckpointBinding, DataCursor, fingerprint_windows,
    load_training_checkpoint, save_training_checkpoint,
)

CONFIG = ROOT/"configs/tensor/ch21.json"
CONFIG_SHA256 = "6d6c4b0cc389101ef22e8d0a5af2efde1012fef83dbc612fec99537e1c67f202"
PROFILE_SHA256 = "6cf47ef05c427b2a49ad6734b1f523b30ae035d49e818bfae6d977903a93597c"
REPORT = "ch21_report.json"
HISTORY = "ch21_history.csv"
CHECKPOINT = "ch21_resume.ckpt"
RESUMED = "ch21_resumed_final.ckpt"
WORKER_REPORT = "ch21_resume_worker.json"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def json_bytes(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,
                      separators=(",",":"),allow_nan=False).encode("utf-8")


def digest(value):
    return sha256(json_bytes(value)).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,
                               sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


def tensor_bytes(t):
    return bytes(t.detach().cpu().contiguous().view(torch.uint8).flatten().tolist())


def tensor_record(t):
    return {"dtype":str(t.dtype),"shape":list(t.shape),
            "sha256":sha256(tensor_bytes(t)).hexdigest()}


def rng_snapshot():
    return {"python_sha256":digest(random.getstate()),
            "torch_cpu_sha256":sha256(tensor_bytes(torch.random.get_rng_state())).hexdigest()}


def optimizer_snapshot(engine):
    names = {id(p):name for name,p in engine.model.named_parameters()}
    groups = [{**{k:v for k,v in group.items() if k!="params"},
               "params":[names[id(p)] for p in group["params"]]}
              for group in engine.optimizer.param_groups]
    states = {name:{"step":state["step"],"exp_avg":tensor_record(state["exp_avg"]),
                    "exp_avg_sq":tensor_record(state["exp_avg_sq"])}
              for p,state in engine.optimizer.state.items() if state
              for name in (names[id(p)],)}
    # JSON roundtrip unifies tuple/list representation for comparing worker records.
    return json.loads(json_bytes({"groups":groups,"states":states}))


def model_snapshot(engine):
    return {name:tensor_record(p) for name,p in engine.model.state_dict().items()}


def snapshot(engine,cursor):
    return {
        "cursor":asdict(cursor),
        "attempted_windows":engine.attempted_windows,
        "completed_updates":engine.completed_updates,
        "model_sha256":digest(model_snapshot(engine)),
        "optimizer_sha256":digest(optimizer_snapshot(engine)),
        "group_lrs":[g["lr"] for g in engine.optimizer.param_groups],
        "step_numbers":sorted({s["step"] for s in engine.optimizer.state.values() if s}),
        "optimizer_state_tensors":2*len(engine.optimizer.state),
        "scale":engine.loss_scale,
        "growth_tracker":engine.scaler.growth_tracker if engine.scaler is not None else None,
        "schedule":asdict(engine.schedule),
        "rng":rng_snapshot(),
        "model_training":engine.model.training,
        "weights_tied":engine.model.lm_head_weight is engine.model.token_embedding.weight,
    }


def make_loader(dataset,cfg,epoch=0):
    b=cfg["batching"]
    return make_packed_loader(dataset,max_slots=b["max_slots"],max_batch_size=b["max_batch_size"],
                              seed=cfg["seed"],epoch=epoch,shuffle=dataset.split=="train",
                              num_workers=b["num_workers"])


def window_batches(batches,n):
    it=iter(batches)
    while group := tuple(islice(it,n)):
        yield group


def row_key(row):
    return tuple((s.doc_id,s.offset,s.length) for s in row.segments)


def trace_window(window,row_index):
    return [{"rows":[row_index[row_key(row)] for row in b.rows],
             "shape":list(b.input_ids.shape),"target_count":b.target_count,
             "input_sha256":digest(b.input_ids.tolist()),
             "labels_sha256":digest(b.labels.tolist())} for b in window]


def prepare():
    raw=CONFIG.read_bytes()
    require(sha256(raw).hexdigest()==CONFIG_SHA256,"frozen CH21 config mismatch")
    cfg=json.loads(raw)
    require(sha256((ROOT/cfg["profile"]).read_bytes()).hexdigest()==PROFILE_SHA256,
            "frozen model profile mismatch")
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data=load_frozen_data(ROOT)
    ids={s:{d.id for d in docs} for s,docs in data.splits.items()}
    groups={s:{d.group_id for d in docs} for s,docs in data.splits.items()}
    for a,b in (("train","val"),("train","test"),("val","test")):
        require(not(ids[a]&ids[b] or groups[a]&groups[b]),"frozen split overlap")
    profile=load_model_config(ROOT/cfg["profile"],tokenizer_path=ROOT/"artifacts/tokenizer_ch02.json")
    b=cfg["batching"]
    train,val=(build_packed_dataset(data,split,context_length=b["context_length"],
                                    chunk_length=b["chunk_length"],pack=b["pack"])
               for split in ("train","val"))
    # we rebuild the window plan from the frozen corpus in each process; no checkpoint for the batches.
    epochs=tuple(tuple(window_batches(make_loader(train,cfg,e),cfg["accumulation_steps"]))
                 for e in range(cfg["epochs"]))
    row_index={row_key(row):i for i,row in enumerate(train.rows)}
    require(len(row_index)==len(train),"duplicate train row")
    traces=tuple(tuple(trace_window(window,row_index) for window in epoch) for epoch in epochs)
    total_targets=sum(row.length for row in train.rows)
    epoch_stats=[]
    for e,epoch in enumerate(traces):
        indices=[idx for window in epoch for batch in window for idx in batch["rows"]]
        require(Counter(indices)==Counter(range(len(train))),"epoch row coverage mismatch")
        n=sum(batch["target_count"] for window in epoch for batch in window)
        require(n==total_targets,"epoch target coverage mismatch")
        epoch_stats.append({"epoch":e,"planned_windows":len(epoch),
                            "micro_batches":sum(len(w) for w in epoch),"targets":n,
                            "tail_micro_batches":len(epoch[-1]),
                            "tail_targets":sum(b["target_count"] for b in epoch[-1]),
                            "trace_sha256":digest(epoch)})
    order_sha,window_counts=fingerprint_windows(epochs)
    require(tuple(window_counts)==tuple(len(e) for e in epochs),"window fingerprint count mismatch")
    binding=CheckpointBinding(config=profile,data_sha256=CONTRACT_SHA256,
                              order_sha256=order_sha,windows_per_epoch=tuple(window_counts),
                              run_sha256=CONFIG_SHA256)
    frozen={"contract_sha256":CONTRACT_SHA256,"artifact_hashes":dict(data.hashes),
            "split_document_counts":{k:len(v) for k,v in ids.items()},
            "split_id_sha256":{k:digest(sorted(v)) for k,v in ids.items()},
            "disjoint_document_and_group_ids":True,"train_rows":len(train),"val_rows":len(val),
            "train_targets_per_epoch":total_targets,
            "val_targets_per_pass":sum(r.length for r in val.rows),
            "test_model_evaluations":0,"test_policy":cfg["policies"]["test"]}
    return cfg,profile,epochs,traces,binding,val,epoch_stats,frozen


def make_engine(cfg,profile,binding):
    h=cfg["optimizer"]
    model=PackedDecoderLM(profile,seed=cfg["seed"],dtype=torch.float32,device="cpu",backend="sdpa_math")
    opt=ReferenceAdamW(model.parameters(),lr=h["peak_lr"],betas=tuple(h["betas"]),
                       eps=h["eps"],weight_decay=h["weight_decay"])
    schedule=WarmupCosineSchedule(total_steps=sum(binding.windows_per_epoch),
                                    warmup_steps=h["warmup_steps"],peak_lr=h["peak_lr"],
                                    min_lr=h["min_lr"])
    scaler=LossScaler(**cfg["loss_scaler"])
    engine=AccumulationEngine(model,opt,schedule,precision=PrecisionPolicy("fp32"),
                               scaler=scaler,accumulation_steps=cfg["accumulation_steps"],
                               max_grad_norm=cfg["max_grad_norm"])
    random.seed(cfg["rng_seed"])
    torch.manual_seed(cfg["rng_seed"])
    return engine


def evaluate(engine,val,cfg):
    before=snapshot(engine,DataCursor(0,0))
    metrics=evaluate_packed(engine.model,make_loader(val,cfg))
    require(metrics.target_count==sum(r.length for r in val.rows),"validation target coverage mismatch")
    require(metrics.mean_nll==metrics.sum_nll/metrics.target_count,"weighted validation mismatch")
    require(math.isclose(metrics.perplexity,math.exp(metrics.mean_nll),rel_tol=1e-12),"perplexity mismatch")
    require(snapshot(engine,DataCursor(0,0))==before,"validation changed training state")
    return asdict(metrics)


def run_until(engine,cursor,cfg,binding,epochs,traces,stop_after):
    require(cursor.consumed(binding)==engine.attempted_windows,"cursor / attempted window mismatch")
    require(engine.attempted_windows<=stop_after<=sum(binding.windows_per_epoch),"invalid stop")
    records=[]
    while engine.attempted_windows<stop_after:
        next_attempt=engine.attempted_windows+1
        window=epochs[cursor.epoch][cursor.next_window]
        trace=traces[cursor.epoch][cursor.next_window]
        py_draw=random.random()
        torch_draw=float(torch.rand((),dtype=torch.float32))
        inject=next_attempt==cfg["fault_attempt"]
        hook_calls=0
        hook_name=None
        old_updates=engine.completed_updates
        old_lrs=[g["lr"] for g in engine.optimizer.param_groups]
        prior=snapshot(engine,cursor) if inject else None
        handle=None
        if inject:
            # choosing the parameter with two RNG draws, and injecting a synthetic Inf in both paths.
            params=list(engine.model.named_parameters())
            index=int(((py_draw+torch_draw)%1.)*len(params))
            hook_name,param=params[index]
            def injector(grad):
                nonlocal hook_calls
                hook_calls+=1
                return torch.full_like(grad,float("inf"))
            handle=param.register_hook(injector)
        try:
            result=engine.train_window(window)
        finally:
            if handle is not None:
                handle.remove()
        require(result.attempt==next_attempt and result.skipped==inject,"unexpected update/skip")
        require(result.target_count==sum(b["target_count"] for b in trace),"target count mismatch")
        require(result.micro_batches==len(trace) and result.processed_micro_batches==len(trace),
                "microbatch count mismatch")
        require(result.lr==engine.schedule.lr_at(old_updates+1),"LR cursor mismatch")
        require(result.mean_nll==result.sum_nll/result.target_count,"weighted NLL mismatch")
        if inject:
            after=snapshot(engine,cursor)
            require(hook_calls>0 and result.update is None and engine.completed_updates==old_updates,
                    "fault did not skip update")
            require(after["model_sha256"]==prior["model_sha256"]
                    and after["optimizer_sha256"]==prior["optimizer_sha256"]
                    and [g["lr"] for g in engine.optimizer.param_groups]==old_lrs,
                    "skipped window changed parameters, moments or LR")
            require(all(p.grad is None for p in engine.model.parameters()),"failed gradients not cleared")
            require(after["scale"]==max(cfg["loss_scaler"]["min_scale"],prior["scale"]*cfg["loss_scaler"]["backoff_factor"])
                    and after["growth_tracker"]==0,"loss scaler backoff mismatch")
        else:
            require(result.update==old_updates+1 and engine.completed_updates==old_updates+1,
                    "successful update counter mismatch")
            require(result.clipped_grad_norm<=cfg["max_grad_norm"]*(1+1e-6),"clip exceeded bound")
            require(all(s["step"]==engine.completed_updates for s in engine.optimizer.state.values()),
                    "AdamW step mismatch")
        next_cursor=cursor.advance(binding)
        require(next_cursor.consumed(binding)==engine.attempted_windows,"cursor did not consume one window")
        records.append({
            "epoch":cursor.epoch,"window":cursor.next_window,"next_epoch":next_cursor.epoch,
            "next_window":next_cursor.next_window,"window_sha256":digest(trace),
            "micro_target_counts":";".join(str(b["target_count"]) for b in trace),
            "tail":len(window)<cfg["accumulation_steps"],
            "python_draw":py_draw,"torch_draw":torch_draw,"fault_parameter":hook_name,
            "fault_hook_calls":hook_calls,"growth_tracker":engine.scaler.growth_tracker,
            **asdict(result),
            "attempted_windows":engine.attempted_windows,"completed_updates":engine.completed_updates,
            "rng_after_sha256":digest(rng_snapshot())
        })
        cursor=next_cursor
    return cursor,records


def run_worker(path,output,cfg,profile,epochs,traces,binding,val,parent_pid=None):
    if parent_pid is not None:
        require(os.getpid()!=parent_pid and os.getppid()==parent_pid,"resume is not a new child process")
    # the new process starts with a different RNG state on purpose; proof that restoring works.
    random.seed(103)
    torch.manual_seed(104)
    pre_restore=rng_snapshot()
    restored=load_training_checkpoint(path,binding)
    engine,cursor=restored.engine,restored.cursor
    require(restored.binding==binding,"restore contract mismatch")
    require(all(p.grad is None for p in engine.model.parameters()),"grads should not be persisted")
    start=snapshot(engine,cursor)
    require(all(start["rng"][key]!=pre_restore[key] for key in pre_restore),
            "restore did not replace both worker RNG states")
    cursor,records=run_until(engine,cursor,cfg,binding,epochs,traces,sum(binding.windows_per_epoch))
    validation=evaluate(engine,val,cfg)
    final=snapshot(engine,cursor)
    output.mkdir(parents=True,exist_ok=True)
    save_training_checkpoint(output/RESUMED,engine,binding,cursor)
    write_json(output/WORKER_REPORT,{"start":start,"final":final,"records":records,"validation":validation,
                                    "pre_restore_rng":pre_restore,"restored_rng":True,
                                    "worker_process_distinct":parent_pid is not None})
    print(f"PASS subprocess resumed {len(records)} windows; final successful updates={engine.completed_updates}",flush=True)


def compare_checkpoints(reference,resumed):
    meta_a,tensors_a=read_checkpoint(reference)
    meta_b,tensors_b=read_checkpoint(resumed)
    require(meta_a==meta_b,"final checkpoint metadata differs")
    require(tensors_a.keys()==tensors_b.keys(),"final checkpoint tensor key mismatch")
    max_abs=0.
    for key,a in tensors_a.items():
        b=tensors_b[key]
        require(a.shape==b.shape and a.dtype==b.dtype and torch.equal(a,b),f"final tensor differs: {key}")
        if a.is_floating_point():
            max_abs=max(max_abs,float((a.double()-b.double()).abs().max()))
    ra,rb=reference.read_bytes(),resumed.read_bytes()
    require(ra==rb,"final checkpoint bytes differ")
    return {"metadata_equal":True,"tensor_count":len(tensors_a),"tensor_elements_equal":True,
            "floating_tensor_max_abs_difference":max_abs,"files_byte_identical":True,
            "final_checkpoint_sha256":sha256(ra).hexdigest(),"final_checkpoint_bytes":len(ra)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    parser.add_argument("--resume-from",type=Path,help="resume the checkpoint in a new process until the end of the plan")
    parser.add_argument("--parent-pid",type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    cfg,profile,epochs,traces,binding,val,epoch_stats,frozen=prepare()
    if args.resume_from is not None:
        run_worker(args.resume_from,args.output_dir,cfg,profile,epochs,traces,binding,val,args.parent_pid)
        return

    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    count=sum(binding.windows_per_epoch)
    stop=cfg["checkpoint_after_attempt"]
    require(1<=cfg["fault_attempt"]<stop<count,"experiment needs fault before a nonterminal checkpoint")
    checkpoint_path=output/CHECKPOINT
    with TemporaryDirectory(prefix="arabic-llm-ch21-") as scratch:
        scratch=Path(scratch)
        baseline=make_engine(cfg,profile,binding)
        initial=snapshot(baseline,DataCursor(0,0))
        initial_val=evaluate(baseline,val,cfg)
        cursor,prefix=run_until(baseline,DataCursor(0,0),cfg,binding,epochs,traces,stop)
        baseline_boundary=snapshot(baseline,cursor)
        cursor_a,suffix=run_until(baseline,cursor,cfg,binding,epochs,traces,count)
        baseline_val=evaluate(baseline,val,cfg)
        baseline_end=snapshot(baseline,cursor_a)
        final_ref=scratch/"ch21_reference_final.ckpt"
        save_training_checkpoint(final_ref,baseline,binding,cursor_a)

        interrupted=make_engine(cfg,profile,binding)
        require(snapshot(interrupted,DataCursor(0,0))==initial,"initial states differ")
        cursor_b,prefix_b=run_until(interrupted,DataCursor(0,0),cfg,binding,epochs,traces,stop)
        require(prefix==prefix_b and snapshot(interrupted,cursor_b)==baseline_boundary,
                "prefix trajectory differs")
        save_training_checkpoint(checkpoint_path,interrupted,binding,cursor_b)
        require(snapshot(interrupted,cursor_b)==baseline_boundary,"save mutated training state")
        raw=checkpoint_path.read_bytes()
        checkpoint_sha=sha256(raw).hexdigest()
        print(f"PASS saved attempt {stop}, updates={interrupted.completed_updates}, next cursor={asdict(cursor_b)}",flush=True)
        # we do not pass the model or optimizer object: restoring from the file alone, in a separate process.
        worker_out=scratch/"worker"
        subprocess.run([sys.executable,str(ROOT/"scripts/run_ch21.py"),"--resume-from",
                        str(checkpoint_path.resolve()),"--output-dir",str(worker_out),
                        "--parent-pid",str(os.getpid())],
                       cwd=ROOT,check=True)
        worker=json.loads((worker_out/WORKER_REPORT).read_text(encoding="utf-8"))
        require(worker["start"]==baseline_boundary and worker["restored_rng"]
                and worker["worker_process_distinct"],"resume boundary/process mismatch")
        require(worker["records"]==suffix,"post-resume loss/LR/RNG trajectory differs")
        require(worker["final"]==baseline_end and worker["validation"]==baseline_val,"final training state differs")
        comparison=compare_checkpoints(final_ref,worker_out/RESUMED)
        require(checkpoint_path.read_bytes()==raw,"resume modified source checkpoint")

    history=prefix+suffix
    require(len(history)==count and sum(r["skipped"] for r in history)==1,"fault/window count mismatch")
    attempted_targets=sum(r["target_count"] for r in history)
    success_targets=sum(r["target_count"] for r in history if not r["skipped"])
    skipped_targets=attempted_targets-success_targets
    require(attempted_targets==sum(e["targets"] for e in epoch_stats),"target coverage mismatch")
    require(baseline_end["completed_updates"]==count-1 and baseline_end["attempted_windows"]==count,
            "final attempted/success clocks mismatch")
    require(baseline_end["cursor"]=={"epoch":len(epochs),"next_window":0},"final cursor not terminal")
    require(initial["model_sha256"]!=baseline_end["model_sha256"],"training did not alter weights")
    csv_path=output/HISTORY
    csv_records=[{**r,"phase":"before_checkpoint" if r["attempt"]<=stop else "after_restart",
                  "uninterrupted_and_restarted_exact":True} for r in history]
    with csv_path.open("w",encoding="utf-8",newline="") as sink:
        writer=csv.DictWriter(sink,fieldnames=list(csv_records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_records)
    report={
        "chapter":21,"status":"PASS","config":cfg,"config_sha256":CONFIG_SHA256,
        "model":asdict(profile),"profile_sha256":PROFILE_SHA256,
        "environment":{"python":sys.version.split()[0],"torch":torch.__version__,"device":"cpu",
                       "backend":"sdpa_math","threads":torch.get_num_threads(),
                       "inter_op_threads":torch.get_num_interop_threads(),
                       "deterministic":torch.are_deterministic_algorithms_enabled()},
        "frozen_data":frozen,
        "data_plan":{"ordered_window_sha256":binding.order_sha256,"windows_per_epoch":list(binding.windows_per_epoch),
                     "epochs":epoch_stats,"total_attempted_targets":attempted_targets,
                     "updated_targets":success_targets,"skipped_targets":skipped_targets,
                     "planned_windows":count,"successful_updates":count-1,"unused_scheduler_steps":1},
        "boundary":{"checkpoint_filename":CHECKPOINT,"sha256":checkpoint_sha,"bytes":len(raw),
                    "snapshot":baseline_boundary,"saved_after_attempt":stop,
                    "loader_cursor":"next unapplied window, zero-based; attempted skip consumes window",
                    "resumed_from_file_only_in_subprocess":True,"input_checkpoint_unchanged":True,
                    "rng_restored_from_different_start":worker["restored_rng"]},
        "trace_comparison":{"before_checkpoint_exact":True,"after_restart_exact":True,
                            "full_loss_and_lr_and_rng_trace_exact":True,
                            "before_checkpoint_windows":len(prefix),"after_restart_windows":len(suffix),
                            "fault":history[cfg["fault_attempt"]-1]},
        "final_comparison":comparison,
        "initial_snapshot":initial,"final_snapshot":baseline_end,
        "validation":{"before":initial_val,"uninterrupted_final":baseline_val,
                      "restarted_final":worker["validation"],"final_exact":True},
        "history":{"filename":HISTORY,"rows":len(history),"sha256":sha256(csv_path.read_bytes()).hexdigest()},
        "notes":["The emitted checkpoint is at the declared window boundary, not at a mid-backward point.",
                 "The injected overflow uses a diagnostic LossScaler in CPU FP32, not actual FP16.",
                 "A skipped window advances data cursor but not successful update, AdamW step or committed LR.",
                 "Python and Torch RNG draws are traced, and choose the injected fault parameter; the model has no dropout.",
                 "Both arms use identical frozen data order in the same CPU runtime. Bitwise equality is not a cross-device guarantee.",
                 "No test scoring; no claim of production checkpoint scale, GPU correctness or language quality."]
    }
    report_path=output/REPORT
    write_json(report_path,report)
    print(f"PASS exact final checkpoint bytes; {count} attempts, {count-1} updates, skipped targets={skipped_targets}",flush=True)
    print(f"PASS checkpoint SHA-256={checkpoint_sha}",flush=True)
    print(f"PASS report SHA-256={sha256(report_path.read_bytes()).hexdigest()}",flush=True)
    print(f"PASS history SHA-256={report['history']['sha256']}",flush=True)


if __name__=="__main__":
    main()
