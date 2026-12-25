"""The CH35 numeric reference: greedy generation from the full pass, independent of the tools loop and KV.

We restore the model only from the loader pinned in run_ch35. We do not call the generation path,
the parser or the tool executor. We recompute on every real CH35 request, and compare
the IDs, the text and the stop. The architecture, weights and tokenizer are shared with the experiment.
"""
from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
import random

import torch

import run_ch35 as core
from arabic_llm.chat_template import Message, encode_prompt
from arabic_llm.sft_checkpoint import model_digest


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@torch.inference_mode()
def direct_greedy(model, tokenizer, prompt, budget):
    """[1,T] -> [1,T,V] -> [V] -> argmax, without a cache or a sampling function."""
    ids = list(prompt)
    output = []
    prefix_positions = 0
    min_margin = math.inf
    context = model.config.context_length
    vocab = model.config.vocab_size
    _require(len(ids) + budget <= context and budget > 0, "oracle context")
    for _ in range(budget):
        x = torch.tensor([ids], dtype=torch.long, device="cpu")
        logits = model(x,
                       segment_ids=torch.zeros_like(x),
                       position_ids=torch.arange(x.shape[1], dtype=torch.long)[None, :],
                       valid_mask=torch.ones_like(x, dtype=torch.bool))
        _require(logits.shape == (1, len(ids), vocab)
                 and logits.dtype == torch.float32 and logits.device.type == "cpu",
                 "oracle logits shape/dtype")
        scores = logits[0, -1].tolist()
        _require(all(math.isfinite(z) for z in scores), "oracle non-finite logit")
        ranked = sorted((i for i in range(vocab) if i not in
                         (tokenizer.PAD_ID, tokenizer.BOS_ID)),
                        key=lambda i: (-scores[i], i))
        chosen = ranked[0]  # tie: the smallest ID
        min_margin = min(min_margin, scores[chosen] - scores[ranked[1]])
        prefix_positions += len(ids)
        ids.append(chosen)
        output.append(chosen)
        if chosen == tokenizer.EOS_ID:
            break
    stop = ("eos" if output[-1] == tokenizer.EOS_ID else
            "context_limit" if len(ids) == context else "max_new_tokens")
    try:
        text = tokenizer.decode(output, errors="strict")
        utf8 = True
    except UnicodeDecodeError:
        text = tokenizer.decode(output, errors="replace")
        utf8 = False
    return {
        "generated_ids": output,
        "stop_reason": stop,
        "text": text,
        "utf8_valid": utf8,
        "forward_calls": len(output),
        "forward_token_positions": prefix_positions,
        "minimum_top1_top2_logit_margin": min_margin,
    }


def verify(artifacts: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg = core.load_config()
    tasks, _ = core.load_data(cfg)
    model, _, tokenizer = core.prepare_model(cfg)
    prompts = core.prompt_plan(cfg, tokenizer, tasks)
    rows_path = artifacts / "ch35_model_runs.jsonl"
    report_path = artifacts / "ch35_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    _require(report["chapter"] == 35 and report["status"] == "PASS"
             and report["config_sha256"] == core.CONFIG_SHA256, "oracle report contract")
    _require(report["artifacts"][rows_path.name]["sha256"] == _digest(rows_path),
             "oracle model JSONL report binding")
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    expected = {r["id"]: r for r in tasks}
    by_id = {r["id"]: r for r in rows}
    _require(len(by_id) == len(rows) == len(expected) == cfg["budget"]["model_sessions"]
             and set(by_id) == set(expected), "oracle session grid")
    before_weights = model_digest(model)
    checkpoint = core.path(cfg, "grpo_checkpoint")
    before_file = _digest(checkpoint)
    _require(before_weights == cfg["model"]["model_sha256"]
             and before_file == cfg["references"]["grpo_checkpoint"]["sha256"]
             and not any(m.training for m in model.modules()), "oracle model binding")
    rng_before, py_before = torch.get_rng_state().clone(), random.getstate()
    limits = cfg["model_limits"]
    records = []
    for task in tasks:
        row = by_id[task["id"]]
        _require(all(row[k] == v for k, v in task.items()), "oracle task identity")
        seed = core.rollout_seed(cfg, task["id"], 0)
        _require(row["seed"] == seed, "oracle seed identity")
        result = row["result"]
        history = [Message("system", cfg["model_system_text"]), Message("user", task["user_text"])]
        charged = 0
        session_calls = session_work = session_cached_work = 0
        margins = []
        _require(0 < len(result["turns"]) <= limits["max_turns"], "oracle turn count")
        for idx, logged in enumerate(result["turns"], 1):
            budget = min(limits["max_new_tokens_per_turn"],
                         limits["max_total_new_tokens"]-charged)
            prompt = list(encode_prompt(tokenizer, history, max_tokens=limits["context_length"]).ids)
            if idx == 1:
                _require(prompt == prompts[task["id"]], "oracle initial frozen prompt")
            _require(logged["prompt_ids"] == prompt and logged["turn_index"] == idx
                     and logged["max_new_tokens"] == budget
                     and logged["seed"] == (seed+idx-1) % 2**63, "oracle per-turn contract")
            got = direct_greedy(model, tokenizer, prompt, budget)
            _require(got["generated_ids"] == logged["generated_ids"]
                     and got["stop_reason"] == logged["generation_stop_reason"]
                     and got["text"] == logged["text"]
                     and got["utf8_valid"] is logged["utf8_valid"],
                     f"oracle IDs/text/stop divergence: {task['id']}/{idx}")
            n = len(got["generated_ids"])
            cached_positions = len(prompt)+n-1
            _require(logged["observed_tokens"] == logged["charged_tokens"] == n
                     and logged["forward_calls"] == n and logged["forward_token_positions"] == cached_positions
                     and logged["peak_cache_bytes"] == cached_positions*cfg["model"]["kv_bytes_per_position"],
                     "oracle CH31 accounting")
            charged += n
            session_calls += n
            session_work += got["forward_token_positions"]
            session_cached_work += cached_positions
            margins.append(got["minimum_top1_top2_logit_margin"])
            if idx < len(result["turns"]):
                # we do not run the tool in the numeric reference. We use the host's result
                # as recorded, only as input for the next turn (if there is one).
                _require(logged["outcome"] == "executed"
                         and type(logged["tool_result"]) is str and logged["tool_result"],
                         "oracle cannot reconstruct continuation")
                history.extend((Message("assistant", got["text"]),
                                Message("user", logged["tool_result"])))
        _require(result["generated_tokens"] == result["charged_tokens"] == charged
                 and result["forward_calls"] == session_calls
                 and result["forward_token_positions"] == session_cached_work,
                 "oracle cumulative counters")
        records.append({"id": task["id"],
                        "turns_checked":len(result["turns"]),
                        "greedy_decisions_checked":session_calls,
                        "full_prefix_forward_token_positions":session_work,
                        "cached_forward_token_positions":session_cached_work,
                        "min_top1_top2_logit_margin":min(margins)})
    _require(model_digest(model)==before_weights and _digest(checkpoint)==before_file
             and torch.equal(rng_before, torch.get_rng_state())
             and py_before==random.getstate(), "oracle mutated model/files/RNG")
    data = {
        "chapter":35, "status":"PASS",
        "config_sha256":core.CONFIG_SHA256,
        "source_sha256":{rows_path.name:_digest(rows_path),report_path.name:_digest(report_path)},
        "sessions_checked":len(records),
        "turns_checked":sum(r["turns_checked"] for r in records),
        "greedy_decisions_checked":sum(r["greedy_decisions_checked"] for r in records),
        "full_prefix_forward_token_positions":sum(r["full_prefix_forward_token_positions"] for r in records),
        "cached_forward_token_positions":sum(r["cached_forward_token_positions"] for r in records),
        "min_top1_top2_logit_margin":min(r["min_top1_top2_logit_margin"] for r in records),
        "same_prompt_generated_ids_text_utf8_stop":True,
        "model_sha256_before":before_weights,
        "model_sha256_after":model_digest(model),
        "checkpoint_sha256_before":before_file,
        "checkpoint_sha256_after":_digest(checkpoint),
        "model_updates":0, "historical_test_forwards":0, "external_tool_calls":0,
        "limitations":"Same model architecture/tokenizer and weights; independent full-prefix argmax, no KV, loop, parser, tool execution or assessment of semantic capability.",
        "sessions":records,
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(f"PASS {data['sessions_checked']} sessions / {data['greedy_decisions_checked']} greedy decisions"
          f"; {data['full_prefix_forward_token_positions']} full positions; sha256 {_digest(output)}")
    return data


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=core.ROOT/"artifacts")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    verify(args.artifacts,args.output)
