"""CH34: a frozen, unified evaluation that measures ability without reselecting or updating the model."""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import random
from typing import Sequence
import torch

import run_ch29 as lineage
from run_ch23 import ROOT, require, digest, file_meta, write_json, write_csv
from run_ch27 import guard_model, rollout_seed
from arabic_llm.cached_inference_engine import CachedInferenceEngine
from arabic_llm.chat_template import encode_prompt, template_manifest
from arabic_llm.evaluation_data import load_evaluation_data
from arabic_llm.evaluation_harness import score_task, summarize_task_runs, summarize_language_model
from arabic_llm.quantized_checkpoint import load_quantized_checkpoint
from arabic_llm.sampling import SamplingConfig
from arabic_llm.sft_checkpoint import model_digest

CONFIG = ROOT / "configs/evaluation/ch34.json"
CONFIG_SHA256 = "0c1a4a9ec89dec18fccec2f86a1017be895825ff257a215f9692d47640b30689"
MODELS = ("base", "sft", "dpo", "grpo", "int8", "int4")
FILES = ("ch34_report.json", "ch34_task_runs.jsonl", "ch34_text_runs.jsonl", "ch34_summary.csv")
COUNTERS = ("forward_calls", "forward_token_positions", "prefill_calls", "decode_calls",
            "prefill_token_positions", "decode_token_positions", "peak_cache_bytes")
GENERATION = {"method": "greedy", "engine": "CH31 CachedInferenceEngine",
              "max_new_tokens": 16, "temperature": 0.0, "top_k": None, "top_p": 1.0,
              "samples_per_prompt": 1, "pad_bos_excluded": True}
CONTRASTS = (("base", "sft"), ("sft", "dpo"), ("sft", "grpo"),
             ("base", "grpo"), ("grpo", "int8"), ("grpo", "int4"))
BUDGET = {"task_records": 24, "text_records": 8, "task_runs": 144,
          "passage_runs": 48, "model_updates": 0, "historical_test_forwards": 0}


def path(cfg, key):
    return ROOT / cfg["references"][key]["path"]


def load_config():
    """The fingerprints and the budget are pinned before any inference on CH34."""
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH34 config SHA-256 mismatch")
    cfg = json.loads(raw)
    for k, ref in cfg["references"].items():
        p = ROOT / ref["path"]
        require(p.resolve().is_relative_to(ROOT.resolve()) and
                file_meta(p)["sha256"] == ref["sha256"], f"CH34 frozen reference {k}")
    require(cfg["chapter"] == 34 and cfg["version"] == 1 and cfg["device"] == "cpu"
            and cfg["precision"] == "float32" and cfg["threads"] == 1 and cfg["seed"] == 202634
            and cfg["models"] == list(MODELS) and cfg["budget"] == BUDGET
            and cfg["generation"] == GENERATION
            and cfg["contrasts"] == [list(pair) for pair in CONTRASTS],
            "CH34 protocol mismatch")
    require(cfg["references"]["ch29_config"]["sha256"] == lineage.CONFIG_SHA256,
            "CH34 inherited CH29 config mismatch")
    return cfg


def prepare_models(cfg):
    """Restore the weights with the documented lineage from CH29/32; do not evaluate the old test."""
    require(cfg == load_config(), "untrusted CH34 config")
    historical, info, tokenizer = lineage.prepare_models(lineage.load_config())
    r29 = json.loads(path(cfg, "ch29_report").read_bytes())
    r32 = json.loads(path(cfg, "ch32_report").read_bytes())
    require(r29["chapter"] == 29 and r29["status"] == "PASS"
            and r29["config_sha256"] == lineage.CONFIG_SHA256
            and r32["chapter"] == 32 and r32["status"] == "PASS"
            and r32["original_model_sha256_after"] == info["grpo"]["model_sha256_before"],
            "CH34 historical lineage mismatch")
    require(template_manifest(tokenizer) == json.loads(path(cfg, "template").read_bytes())["template"],
            "CH34 template/tokenizer mismatch")
    models = {name: historical[name] for name in MODELS[:4]}
    metadata = {}
    for name, model in models.items():
        old = info[name]
        require(old["model_sha256_before"] == r29["models"][name]["model_sha256_before"]
                == cfg["model_sha256"][name]
                and old["checkpoint_sha256"] == file_meta(path(cfg, name+"_checkpoint"))["sha256"],
                "CH34 source model mismatch")
        metadata[name] = {**old, "weight_representation": "fp32", "runtime_dtype": "float32"}
    for name, bits in (("int8", 8), ("int4", 4)):
        checkpoint = path(cfg, name+"_checkpoint")
        model, loaded = load_quantized_checkpoint(
            checkpoint, model_config=models["grpo"].config, bits=bits, group_size=32,
            source_checkpoint_sha256=metadata["grpo"]["checkpoint_sha256"],
            source_model_sha256=metadata["grpo"]["model_sha256_before"],
            tokenizer_path=path(cfg, "tokenizer"))
        ref = r32["variants"][name]
        require(loaded == ref["metadata"] and file_meta(checkpoint) == ref["checkpoint"]
                and loaded["reconstructed_model_sha256"] == cfg["model_sha256"][name],
                "CH34 quantized lineage mismatch")
        models[name] = model
        metadata[name] = {"model_sha256_before": loaded["reconstructed_model_sha256"],
                          "checkpoint_sha256": file_meta(checkpoint)["sha256"],
                          "checkpoint_bytes": file_meta(checkpoint)["bytes"],
                          "checkpoint_path": cfg["references"][name+"_checkpoint"]["path"],
                          "source_report_sha256": cfg["references"]["ch32_report"]["sha256"],
                          "weight_representation": name+"_group32_dequantized", "runtime_dtype": "float32",
                          "quantized_metadata": loaded, "frozen": True, "eval_mode": True}
    # bootstrap is needed only to document GRPO's parent; no new request passes through it here.
    del historical, info
    seen = set()
    profile = models["base"].config
    for name, model in models.items():
        params = tuple(model.parameters())
        require(model.config == profile
                and model.config.context_length == cfg["model"]["context_length"]
                and model.config.vocab_size == cfg["model"]["vocab_size"]
                and sum(p.numel() for p in params) == cfg["model"]["parameters"]
                and all(p.device.type == "cpu" and p.dtype == torch.float32 for p in params),
                "CH34 common topology/runtime")
        ptrs = {p.untyped_storage().data_ptr() for p in params}
        require(not ptrs & seen, "CH34 model storage alias")
        seen |= ptrs
        guard_model(model, cfg["model_sha256"][name])
        metadata[name]["parameter_count"] = sum(p.numel() for p in params)
        metadata[name]["runtime_parameter_bytes"] = sum(p.numel()*p.element_size() for p in params)
    require(tuple(models) == MODELS and torch.get_num_threads() == 1
            and torch.are_deterministic_algorithms_enabled(), "CH34 runtime not deterministic")
    return models, metadata, tokenizer


def encode_plans(cfg, tokenizer, data):
    """We pin the full IDs before the first forward; no truncation of the prompt."""
    require(data.manifest_sha256 == cfg["references"]["dataset_manifest"]["sha256"],
            "CH34 manifest identity mismatch")
    require(len(data.tasks) == BUDGET["task_records"] and len(data.texts) == BUDGET["text_records"],
            "CH34 dataset count mismatch")
    context = cfg["model"]["context_length"]
    prompts, texts = {}, {}
    for rec in data.tasks:
        require(rec.id not in prompts, "duplicate task ID")
        p = encode_prompt(tokenizer, rec.messages, max_tokens=context).ids
        require(len(p) + cfg["generation"]["max_new_tokens"] <= context,
                f"CH34 prompt cannot carry full output budget: {rec.id}")
        prompts[rec.id] = tuple(p)
    for rec in data.texts:
        require(rec.id not in texts, "duplicate passage ID")
        text_ids = tuple(tokenizer.encode(rec.text, add_bos=True, add_eos=True))
        _validate_passage_ids(tokenizer, rec.text, text_ids)
        texts[rec.id] = text_ids
    return prompts, texts


def _validate_passage_ids(tokenizer, text, ids):
    require(isinstance(ids, (tuple, list)) and len(ids) >= 3
            and all(type(i) is int and 0 <= i < tokenizer.vocab_size for i in ids)
            and ids[0] == tokenizer.BOS_ID and ids[-1] == tokenizer.EOS_ID
            and not (set(ids[1:-1]) & tokenizer.SPECIAL_IDS)
            and tuple(ids) == tuple(tokenizer.encode(text, add_bos=True, add_eos=True))
            and tokenizer.decode(ids) == text, "CH34 passage token contract")


def run_task(cfg, name, engine, rec, prompt_ids):
    """We keep the failure and the real ID sequence even if the UTF-8 is not valid."""
    seed = rollout_seed(cfg, rec.id, 0)
    row = {"model_name": name, "id": rec.id, "group_id": rec.group_id,
           "language": rec.language, "category": rec.category,
           "answer_kind": rec.answer_kind, "expected": rec.expected,
           "sample_index": 0, "seed": seed, "prompt_ids": list(prompt_ids)}
    try:
        result = engine.generate_ids(prompt_ids, sampling=SamplingConfig(),
                                     max_new_tokens=cfg["generation"]["max_new_tokens"], seed=seed)
    except Exception as exc:
        # we do not invent partial-pass counters that the engine did not return.
        row.update(status="timeout" if isinstance(exc, TimeoutError) else "failed",
                   error_type=type(exc).__name__, error=str(exc), output_text=None,
                   output_ids=None, stop_reason=None, utf8_valid=None,
                   **{k: None for k in COUNTERS})
    else:
        n, p = len(result.generated_ids), len(prompt_ids)
        eos = engine.tokenizer.EOS_ID
        context = cfg["model"]["context_length"]
        want_stop = ("eos" if n and result.generated_ids[-1] == eos
                     else "context_limit" if p+n == context else "max_new_tokens")
        require(result.prompt_ids == tuple(prompt_ids) and result.ids == result.prompt_ids+result.generated_ids
                and 0 < n <= cfg["generation"]["max_new_tokens"] and p+n <= context
                and result.stop_reason == want_stop and eos not in result.generated_ids[:-1]
                and all(type(i) is int and 0 <= i < engine.tokenizer.vocab_size
                        and i not in (engine.tokenizer.PAD_ID, engine.tokenizer.BOS_ID)
                        for i in result.generated_ids), "CH34 generation framing")
        require(want_stop != "max_new_tokens" or n == cfg["generation"]["max_new_tokens"],
                "CH34 premature generation stop")
        # check the text display independently of the flag the engine returned.
        try:
            text, valid_utf8 = engine.tokenizer.decode(result.generated_ids), True
        except UnicodeDecodeError:
            text, valid_utf8 = engine.tokenizer.decode(result.generated_ids,errors="replace"), False
        require(type(result.utf8_valid) is bool and result.utf8_valid == valid_utf8
                and result.text == text, "CH34 raw IDs/decode mismatch")
        c = cfg["model"]
        bytes_per_position = 2*c["n_layers"]*c["n_kv_heads"]*c["head_dim"]*c["dtype_bytes"]
        require(result.forward_calls == n and result.forward_token_positions == p+n-1
                and result.prefill_calls == 1 and result.decode_calls == n-1
                and result.prefill_token_positions == p and result.decode_token_positions == n-1
                and result.peak_cache_bytes == (p+n-1)*bytes_per_position, "CH34 cache accounting")
        status = ("invalid" if not result.utf8_valid else
                  "completed" if result.stop_reason == "eos" else "incomplete")
        row.update(status=status, error_type=None, error=None, output_text=result.text,
                   output_ids=list(result.generated_ids), stop_reason=result.stop_reason,
                   utf8_valid=result.utf8_valid, **{k: getattr(result,k) for k in COUNTERS})
    row.update(score_task(rec,row))
    return row


@torch.inference_mode()
def passage_nll(model, token_ids: Sequence[int]):
    """[1,T]->[1,T,V]->[T], then one target for each extra sliding window.

    Every token after BOS is counted once, including EOS. Softmax over all of V
    (no sampler mask). FP32 logits, and FP64 logsumexp/gather operations.
    """
    ids = tuple(token_ids)
    context, v = model.config.context_length, model.config.vocab_size
    require(len(ids)>=2 and all(type(i) is int and 0 <= i < v for i in ids)
            and type(context) is int and context>0, "CH34 invalid teacher-forcing sequence")
    require(not any(m.training for m in model.modules()), "CH34 passage requires eval")
    token_nll, calls, positions = [], 0, 0

    def forward(input_ids, target_ids, last_only=False):
        nonlocal calls, positions
        x = torch.tensor([input_ids], dtype=torch.long, device="cpu")
        logits = model(x, segment_ids=torch.zeros_like(x),
                       position_ids=torch.arange(x.shape[1],dtype=torch.long).unsqueeze(0),
                       valid_mask=torch.ones_like(x,dtype=torch.bool))
        require(logits.shape == (1,x.shape[1],v) and logits.dtype == torch.float32
                and logits.device.type == "cpu" and torch.isfinite(logits).all().item(),
                "CH34 teacher forcing logits invalid")
        z = logits[0,-1:,:].double() if last_only else logits[0].double()
        y = torch.tensor(target_ids,dtype=torch.long).unsqueeze(-1)
        require(z.shape[0] == y.shape[0],"CH34 teacher forcing shape")
        values = torch.logsumexp(z,dim=-1) - z.gather(-1,y).squeeze(-1)
        require(torch.isfinite(values).all().item() and (values >= 0).all().item(),
                "CH34 teacher forcing NLL invalid")
        calls += 1
        positions += x.numel()
        token_nll.extend(values.tolist())

    first = min(context,len(ids)-1)
    forward(ids[:first], ids[1:first+1])
    # each later context is the last context tokens just before it; we do not repeat its inner targets.
    for i in range(first+1,len(ids)):
        forward(ids[i-context:i], (ids[i],), last_only=True)
    require(len(token_nll)==len(ids)-1 and calls == 1+max(0,len(ids)-1-context)
            and positions == first+context*(calls-1), "CH34 target coverage mismatch")
    return {"token_nll":token_nll, "target_count":len(token_nll),
            "sum_nll":math.fsum(token_nll), "content_target_count":len(token_nll)-1,
            "content_sum_nll":math.fsum(token_nll[:-1]),
            "forward_calls":calls, "forward_token_positions":positions}


def evaluate_passage(model, tokenizer, rec, text_ids):
    """The content is followed by one EOS; BPB leaves out EOS and does not include BOS."""
    _validate_passage_ids(tokenizer, rec.text, text_ids)
    return {"id":rec.id, "group_id":rec.group_id, "language":rec.language,
            "text_ids":list(text_ids), "utf8_bytes":len(rec.text.encode("utf-8")),
            **passage_nll(model,text_ids)}


def run_passage(name, model, tokenizer, rec, text_ids):
    try:
        metrics = evaluate_passage(model,tokenizer,rec,text_ids)
    except Exception as exc:
        metrics = {"id":rec.id,"group_id":rec.group_id,"language":rec.language,
                   "text_ids":list(text_ids),"status":"timeout" if isinstance(exc,TimeoutError) else "failed",
                   "error_type":type(exc).__name__,"error":str(exc),
                   "token_nll":None,"target_count":None,"sum_nll":None,
                   "content_target_count":None,"content_sum_nll":None,
                   "utf8_bytes":None,"forward_calls":None,"forward_token_positions":None}
    else:
        metrics.update(status="completed",error_type=None,error=None)
    return {"model_name":name,**metrics}


def write_jsonl(path, rows):
    with path.open("x",encoding="utf-8",newline="\n") as out:
        for r in rows:
            out.write(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")


def summary_rows(tasks, texts, models):
    """The CSV puts each metric next to its denominator; the full detail is in JSON."""
    out = []
    for name in models:
        a,b = tasks["methods"][name],texts["methods"][name]
        for lang in ("all","ar","en"):
            t = a["overall"] if lang=="all" else a["by_language"][lang]
            lm = b["overall"] if lang=="all" else b["by_language"][lang]
            out.append({"model":name, "language":lang,
                        "tasks_expected":t["expected"],"tasks_observed":t["observed"],
                        "tasks_correct":t["correct"],"task_accuracy":t["accuracy"],
                        "tasks_invalid":t["invalid"],"tasks_incomplete":t["incomplete"],
                        "tasks_failed":t["failed"],"tasks_timeout":t["timeout"],"tasks_missing":t["missing"],
                        "passages_expected":lm["expected"],"passages_observed":lm["observed"],
                        "passages_completed":lm["completed_valid"],
                        "target_count":lm["expected_target_count"],
                        "mean_nll":lm.get("mean_nll"),"perplexity":lm.get("perplexity"),
                        "content_bpb":lm.get("bits_per_byte")})
    return out


def execute(output):
    output = Path(output)
    require(not any((output/f).exists() for f in FILES),"CH34 outputs already exist; use fresh directory")
    cfg = load_config()
    data = load_evaluation_data(ROOT)
    models, metadata, tokenizer = prepare_models(cfg)
    prompts, texts = encode_plans(cfg,tokenizer,data)
    plans = {"prompt_ids":prompts, "text_ids":texts}
    plan_sha = digest(plans)
    require(plan_sha == cfg["token_plan_sha256"], "CH34 frozen token plan mismatch")
    checkpoint_before = {name:file_meta(path(cfg,name+"_checkpoint")) for name in MODELS}
    rng_before, py_before = torch.get_rng_state().clone(), random.getstate()
    task_rows,text_rows = [],[]
    for name, model in models.items():
        guard_model(model,cfg["model_sha256"][name])
        engine = CachedInferenceEngine(model,tokenizer,tokenizer_path=path(cfg,"tokenizer"))
        t = [run_task(cfg,name,engine,rec,prompts[rec.id]) for rec in data.tasks]
        p = [run_passage(name,model,tokenizer,rec,texts[rec.id]) for rec in data.texts]
        task_rows.extend(t)
        text_rows.extend(p)
        guard_model(model,cfg["model_sha256"][name])
        metadata[name]["model_sha256_after"] = model_digest(model)
        print(f"CH34 {name}: {sum(x['score'] for x in t)}/{len(t)} correct; "
              f"task outcomes={dict(Counter(x['outcome'] for x in t))}; "
              f"{sum(x['status']=='completed' for x in p)}/{len(p)} passages scored",flush=True)
    require(len(task_rows)==BUDGET["task_runs"] and len(text_rows)==BUDGET["passage_runs"],
            "CH34 record coverage")
    require(checkpoint_before == {name:file_meta(path(cfg,name+"_checkpoint")) for name in MODELS}
            and digest(plans)==plan_sha and load_config()==cfg
            and torch.equal(rng_before,torch.get_rng_state()) and py_before==random.getstate(),
            "CH34 state/files/RNG changed")
    final_data = load_evaluation_data(ROOT)
    require(final_data.manifest_sha256==data.manifest_sha256
            and final_data.tasks==data.tasks and final_data.texts==data.texts,"CH34 evaluation data changed")
    task_summary = summarize_task_runs(data.tasks,task_rows,methods=MODELS,samples_per_prompt=1,
                        contrasts=CONTRASTS,bootstrap_replicates=2000,bootstrap_seed=202634)
    text_summary = summarize_language_model(data.texts,text_rows,methods=MODELS,
                        expected_target_counts={k:len(v)-1 for k,v in texts.items()})
    summaries = summary_rows(task_summary,text_summary,MODELS)
    output.mkdir(parents=True,exist_ok=True)
    write_jsonl(output/FILES[1],task_rows)
    write_jsonl(output/FILES[2],text_rows)
    write_csv(output/FILES[3],summaries)
    task_work = {k:sum(r[k] for r in task_rows if r[k] is not None) for k in COUNTERS[:-1]}
    task_work["peak_cache_bytes"] = max((r["peak_cache_bytes"] or 0 for r in task_rows),default=0)
    passage_work = {k:sum(r[k] for r in text_rows if r[k] is not None)
                    for k in ("forward_calls","forward_token_positions")}
    failures = sum(r["status"] in ("failed","timeout") for r in task_rows+text_rows)
    report = {"chapter":34, "version":1, "status":"PASS" if not failures else "FAIL",
              "quality_gate":"not_applied_no_model_selection",
              "config":cfg,"config_sha256":CONFIG_SHA256,
              "environment":{"device":"cpu","torch":str(torch.__version__),
                             "python":platform.python_version(),"threads":torch.get_num_threads(),
                             "interop_threads":torch.get_num_interop_threads(),
                             "deterministic_algorithms":torch.are_deterministic_algorithms_enabled()},
              "models":metadata,
              "data":{"manifest_sha256":data.manifest_sha256,"overlap_audit":data.audit,
                      "token_plan_sha256":plan_sha,"token_plan":plans,
                      "task_count":len(data.tasks),"text_count":len(data.texts)},
              "tasks":task_summary,"language_model":text_summary,"summaries":summaries,
              "budget":{"task_runs":len(task_rows),"passage_runs":len(text_rows),
                        "model_updates":0,"historical_test_forwards":0,
                        "known_task_work":task_work,"known_passage_work":passage_work,
                        "runtime_failed_or_timeout_runs":failures,
                        "task_runs_without_work_counters":sum(r["forward_calls"] is None for r in task_rows),
                        "passage_runs_without_work_counters":sum(r["forward_calls"] is None for r in text_rows)},
              "checkpoint_files_unchanged":True,"torch_rng_unchanged_during_evaluation":True,
              "python_rng_unchanged_during_evaluation":True,
              "limitations":["Synthetic small local heldout; no population-level or general safety claim.",
                             "Exact answer-only evaluation; correct reasoning with extra prose can be scored invalid.",
                             "All six models use identical tokenizer and CPU FP32 kernels; INT8/INT4 are storage formats only.",
                             "DPO and GRPO branches share SFT ancestor; DPO->GRPO is not a chronological weight lineage.",
                             "Passages include EOS in PPL; content-only byte metric excludes EOS. Long contexts use rolling windows.",
                             "No runtime latency in reproducible report; KV bytes count stored K/V only, not process RAM.",
                             "Failures are logged and not excluded from fixed task denominators. No external wall-clock timeout."],
              "artifacts":{f:file_meta(output/f) for f in FILES[1:]}}
    write_json(output/FILES[0],report)
    print(f"{report['status']} CH34: {len(task_rows)} task rows + {len(text_rows)} passage rows; frozen weights intact",flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT/"artifacts")
    args = p.parse_args()
    if execute(args.output_dir)["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
