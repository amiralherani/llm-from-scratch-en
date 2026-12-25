"""CH39. Read-only, predeclared identical evaluation of Base, SFT and DPO.

Generation and assistant-only teacher-forced loss are separate metrics. All
attempts enter denominators; strict typed tool parsing never calls an executor.
The independent oracle shares model weights/Kernels, not cached sampling/loss.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
from dataclasses import asdict
from typing import Iterable
import json
import math
import re

import torch

from .cached_inference_engine import CachedInferenceEngine
from .chat_template import Message, encode_prompt, encode_chat
from .chat_batch import collate_chat_encodings
from .sft import sft_nll
from .sampling import SamplingConfig
from .sft_checkpoint import model_digest
from .tool_runtime import Call, ProtocolError, parse_envelope
from .ch38_data import load_ch38_data_config, split_ch38_documents
from .corpus import read_corpus
from .packed_data import chunk_content_ids

ROOT = Path(__file__).resolve().parents[2]
PLAN = "configs/capstone/ch39_evaluation.json"
PLAN_SHA256 = "de2256f96602f26a4aad288a52df4a89ec24f75b32f8c8e6d41bc405f5ad04de"
STAGES = ("base", "sft", "dpo")
KINDS = ("arithmetic", "format", "context", "tool")
LANGS = ("ar", "en")
BUDGET = 72
SEED = 3903
REASONS = ("correct", "incorrect", "malformed", "incomplete", "invalid_utf8")
STOPS = ("eos", "max_new_tokens", "context_limit")
INTEGER = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def file_sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def canonical_sha(value) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")
    return sha256(data).hexdigest()


def load_plan(root: Path = ROOT) -> dict:
    path = root / PLAN
    require(file_sha(path) == PLAN_SHA256, "CH39 evaluation plan changed")
    return json.loads(path.read_bytes())


def score_answer(kind: str, expected: str, text: str, *,
                 utf8_valid: bool, stop_reason: str) -> dict:
    """No correction or trim; JSON structurally equivalent by CH35, no execution.

    schema_valid is separate from the values being right, and null for non-structural tasks.
    We report on the structure's validity even when EOS is missing, but count no success without EOS.
    """
    require(kind in KINDS and type(expected) is str and bool(expected),
            "invalid evaluation reference")
    require(type(text) is str and type(utf8_valid) is bool and stop_reason in STOPS,
            "invalid generation record")
    valid_schema = None
    protocol_error = None
    exact = False
    malformed = False
    if kind == "tool":
        ref = parse_envelope(expected)
        require(isinstance(ref, Call), "tool expected to be a CH35 Call")
        valid_schema = False
        if utf8_valid:
            try:
                out = parse_envelope(text)
                if isinstance(out, Call):
                    valid_schema = True
                    exact = out.to_dict() == ref.to_dict()
                else:
                    protocol_error = "wrong_envelope_kind"
            except ProtocolError as err:
                protocol_error = err.code
        malformed = not valid_schema
    elif kind == "arithmetic":
        require(INTEGER.fullmatch(expected) is not None, "noncanonical integer target")
        valid_schema = bool(utf8_valid and INTEGER.fullmatch(text))
        malformed = not valid_schema
        exact = valid_schema and text == expected
    else:
        exact = text == expected
        malformed = not text  # empty completed responses distinct from wrong nonempty literal
    if not utf8_valid:
        reason = "invalid_utf8"
    elif stop_reason != "eos":
        reason = "incomplete"
    elif malformed:
        reason = "malformed"
    else:
        reason = "correct" if exact else "incorrect"
    return {"success": int(reason == "correct"), "reason": reason,
            "schema_valid": valid_schema, "protocol_error": protocol_error,
            "content_matches_reference": bool(utf8_valid and exact)}


def _logits(model, inputs: tuple[int, ...]) -> torch.Tensor:
    require(bool(inputs) and len(inputs) <= model.config.context_length, "invalid context")
    x = torch.tensor([inputs], dtype=torch.long, device="cpu")
    logits = model(x, segment_ids=torch.zeros_like(x),
                   position_ids=torch.arange(x.shape[1], dtype=torch.long)[None, :],
                   valid_mask=torch.ones_like(x, dtype=torch.bool))
    require(logits.shape == (1, len(inputs), model.config.vocab_size) and
            logits.dtype == torch.float32 and logits.device.type == "cpu" and
            torch.isfinite(logits).all().item(), "invalid evaluation logits")
    return logits


def stable_nll_terms(logits: torch.Tensor, labels: tuple[int, ...]) -> list[float]:
    """FP64 logsumexp for an independent measurement, no softmax before log and no FP32 reduction."""
    require(logits.ndim == 2 and len(labels) == logits.shape[0] and len(labels) > 0,
            "shape mismatch in standalone NLL")
    target = torch.tensor(labels, dtype=torch.long)
    require((target >= 0).all().item() and (target < logits.shape[1]).all().item(),
            "invalid NLL labels")
    z = logits.double()
    costs = (torch.logsumexp(z, dim=-1) - z[torch.arange(len(labels)), target]).tolist()
    require(all(math.isfinite(n) and n >= 0 for n in costs), "invalid NLL terms")
    return costs


@torch.inference_mode()
def teacher_forced(model, tok, prompt: tuple[Message, ...], answer: str) -> dict:
    """Only the last assistant content and EOS, not user, system, header or PAD.

    An independent check of a full CH24 input, then compared with the CH25 loss on the same logits.
    """
    ctx = model.config.context_length
    # All heldout tasks have exactly one user turn, optional system, no
    # prior assistant examples. This makes the final answer mask unambiguous.
    require(all(m.role != "assistant" for m in prompt), "prior assistant not allowed")
    encoded_prompt = encode_prompt(tok, prompt, max_tokens=ctx)
    reference = (*tuple(tok.encode(answer)), tok.EOS_ID)
    encoded_chat = encode_chat(tok, (*prompt, Message("assistant", answer)), max_tokens=ctx)
    ids = encoded_chat.ids
    require(ids == (*encoded_prompt.ids, *reference), "unexpected answer boundary")
    logits = _logits(model, ids[:-1])
    start = len(encoded_prompt.ids)-1
    costs = stable_nll_terms(logits[0, start:], reference)
    independent = math.fsum(costs)
    batch = collate_chat_encodings([encoded_chat], vocab_size=tok.vocab_size,
                                  max_context=ctx, tokenizer=tok)
    total_ch25, n, _ = sft_nll(logits, batch)
    require(n == len(reference), "teacher forced target mask differs from CH25")
    delta = abs(independent - float(total_ch25))/n
    require(delta <= 2e-6, "independent FP64 NLL differs from CH25")
    return {"target_count": n, "sum_nll": independent,
            "mean_nll": independent/n, "perplexity": math.exp(independent/n),
            "max_abs_mean_nll_ch25_delta": delta,
            "answer_ids": list(reference)}


@torch.inference_mode()
def direct_greedy(model, tok, prompt_ids: tuple[int, ...], budget: int = BUDGET) -> dict:
    """Full-prefix oracle, independent from KVCache and package sample_token."""
    require(1 <= budget <= model.config.context_length-len(prompt_ids), "invalid oracle budget")
    ids, output = list(prompt_ids), []
    positions, margin = 0, math.inf
    for _ in range(budget):
        scores = _logits(model, tuple(ids))[0, -1].tolist()
        ranked = sorted((i for i in range(len(scores))
                         if i not in (tok.PAD_ID, tok.BOS_ID)), key=lambda i: (-scores[i], i))
        top, next_best = ranked[:2]
        margin = min(margin, scores[top]-scores[next_best])
        positions += len(ids)
        output.append(top)
        ids.append(top)
        if top == tok.EOS_ID:
            break
    reason = ("eos" if output[-1] == tok.EOS_ID else
              "context_limit" if len(ids) == model.config.context_length else "max_new_tokens")
    return {"generated_ids": output, "stop_reason": reason, "positions": positions,
            "min_top1_top2_margin": margin}


def _summary(rows: list[dict]) -> dict:
    require(bool(rows) and len({r["id"] for r in rows}) == len(rows), "empty or duplicate scores")
    reasons = dict.fromkeys(REASONS, 0)
    stops = dict.fromkeys(STOPS, 0)
    successes = total_targets = schemas_valid = schemas_scored = tools_valid = tool_n = 0
    sums_nll = []
    utf8 = eos = generated = 0
    for row in rows:
        score = row["score"]
        reasons[score["reason"]] += 1
        stops[row["stop_reason"]] += 1
        successes += score["success"]
        utf8 += int(row["utf8_valid"])
        eos += int(row["stop_reason"] == "eos")
        generated += len(row["generated_ids"])
        total_targets += row["teacher_forced"]["target_count"]
        sums_nll.append(row["teacher_forced"]["sum_nll"])
        if score["schema_valid"] is not None:
            schemas_scored += 1
            schemas_valid += int(score["schema_valid"])
        if row["kind"] == "tool":
            tool_n += 1
            tools_valid += int(score["schema_valid"])
    total_nll = math.fsum(sums_nll)
    return {"attempts": len(rows), "successes": successes, "accuracy": successes/len(rows),
            "reason_counts": reasons, "stop_counts": stops, "eos_count": eos,
            "valid_utf8_count": utf8, "generated_token_count": generated,
            "schema_denominator": schemas_scored, "valid_schema_count": schemas_valid,
            "tool_denominator": tool_n, "valid_tool_schema_count": tools_valid,
            "teacher_forced_target_count": total_targets, "teacher_forced_sum_nll": total_nll,
            "teacher_forced_mean_nll": total_nll/total_targets,
            "teacher_forced_perplexity": math.exp(total_nll/total_targets)}


@torch.inference_mode()
def evaluate_tasks(model, tok, tasks, *, tokenizer_path: Path) -> dict:
    """Measuring all the test tasks; no dropping of long tasks or editing of outputs."""
    tasks = tuple(sorted(tasks, key=lambda t: t.id))
    require(len(tasks) == 24 and len({t.id for t in tasks}) == 24, "fixed task count")
    require(Counter(t.kind for t in tasks) == dict.fromkeys(KINDS, 6), "kind balance")
    require(Counter(t.language for t in tasks) == dict.fromkeys(LANGS, 12), "language balance")
    model.eval()
    before = model_digest(model)
    engine = CachedInferenceEngine(model, tok, tokenizer_path=tokenizer_path)
    plan, oracle_ids = [], {next(t.id for t in tasks if t.kind == k) for k in KINDS}
    # Preflight every prompt and target against fixed budget before any forward.
    for task in tasks:
        prompt_ids = encode_prompt(tok, task.prompt, max_tokens=model.config.context_length).ids
        reference = (*tuple(tok.encode(task.expected)), tok.EOS_ID)
        require(len(prompt_ids)+BUDGET <= model.config.context_length, "prompt reservation exceeded")
        require(0 < len(reference) <= BUDGET, "reference exceeds generation budget")
        score_answer(task.kind, task.expected, task.expected,
                     utf8_valid=True, stop_reason="eos")  # validates reference schema
        plan.append((task, prompt_ids))
    records, oracle_rows = [], []
    for task, prompt_ids in plan:
        result = engine.generate_ids(prompt_ids, sampling=SamplingConfig(),
                                     max_new_tokens=BUDGET, seed=SEED)
        require(result.prompt_ids == prompt_ids, "cached prompt altered")
        generated = tuple(result.generated_ids)
        require(generated and len(generated) <= BUDGET and
                all(i not in (tok.BOS_ID,tok.PAD_ID) for i in generated) and
                tok.EOS_ID not in generated[:-1], "invalid generated token trace")
        try:
            decoded, valid = tok.decode(generated, errors="strict"), True
        except UnicodeDecodeError:
            decoded, valid = tok.decode(generated, errors="replace"), False
        require(decoded == result.text and valid == result.utf8_valid, "utf8 decode mismatch")
        require((generated[-1] == tok.EOS_ID) == (result.stop_reason == "eos"), "EOS trace mismatch")
        cache_positions = len(prompt_ids)+len(generated)-1
        expected_kv = 2*model.config.n_layers*model.config.n_kv_heads*model.config.head_dim*4
        require(result.forward_calls == len(generated) and
                result.forward_token_positions == cache_positions and
                result.peak_cache_bytes == cache_positions*expected_kv, "KV accounting mismatch")
        score = score_answer(task.kind, task.expected, decoded,
                             utf8_valid=valid, stop_reason=result.stop_reason)
        teacher = teacher_forced(model, tok, task.prompt, task.expected)
        record = {"id": task.id, "group_id": task.group_id, "language": task.language,
                  "kind": task.kind, "messages": [asdict(m) for m in task.prompt],
                  "expected": task.expected, "prompt_ids": list(prompt_ids),
                  "generated_ids": list(generated), "text": decoded, "utf8_valid": valid,
                  "stop_reason": result.stop_reason, "score": score,
                  "teacher_forced": teacher, "cached_positions": cache_positions,
                  "peak_cache_bytes": result.peak_cache_bytes}
        records.append(record)
        if task.id in oracle_ids:
            check = direct_greedy(model, tok, prompt_ids)
            require(check["generated_ids"] == list(generated) and
                    check["stop_reason"] == result.stop_reason, "independent greedy divergence")
            oracle_rows.append({"id": task.id, "status": "PASS", **check,
                                "cached_positions": cache_positions})
    require(model_digest(model) == before, "evaluation mutated model")
    return {"summary": _summary(records),
            "by_kind": {k: _summary([r for r in records if r["kind"] == k]) for k in KINDS},
            "by_language": {l: _summary([r for r in records if r["language"] == l]) for l in LANGS},
            "records": records, "oracle": {"cases": oracle_rows,
                "greedy_decisions": sum(len(r["generated_ids"]) for r in oracle_rows),
                "max_abs_teacher_forced_nll_ch25_delta":
                    max(r["teacher_forced"]["max_abs_mean_nll_ch25_delta"] for r in records)},
            "weights_mutated": False}


@torch.inference_mode()
def evaluate_ch38_reserved(model, tok, root: Path = ROOT) -> dict:
    """The raw CH38 held-out set for the descriptive comparison in CH39 only, not a blind test.

    Chunk original shifted pairs, evaluate each segment separately in same context.
    Evaluate just test; avoid any train/val tokenization here.
    """
    cfg = load_ch38_data_config(root)
    path = root / cfg["data"]["path"]
    require(file_sha(path) == cfg["data"]["sha256"], "CH38 corpus changed")
    splits = split_ch38_documents(read_corpus(path), cfg).splits
    old_manifest = json.loads((root/"artifacts/ch38/data_manifest.json").read_bytes())
    documents = tuple(sorted(splits["test"], key=lambda d: d.id))
    require(len(documents) == 14 and {d.id for d in documents} ==
            set(old_manifest["split_document_ids"]["test"]), "CH38 test membership changed")
    require(model.config.context_length == 256, "CH38 context mismatch")
    records = []
    for doc in documents:
        content = tuple(tok.encode(doc.text))
        segments = chunk_content_ids(doc.id, content, vocab_size=tok.vocab_size,
                                     chunk_length=256, split="test")
        costs = []
        for seg in segments:
            costs.extend(stable_nll_terms(_logits(model, seg.input_ids)[0], seg.labels))
        require(len(costs) == len(content)+1, "CH38 document target coverage")
        records.append({"id": doc.id, "language": doc.language, "target_count": len(costs),
                        "segments": len(segments), "sum_nll": math.fsum(costs),
                        "content_sum_nll": math.fsum(costs[:-1]),
                        "content_bytes": len(doc.text.encode("utf-8")),
                        "target_ids_sha256": canonical_sha([*content, tok.EOS_ID])})

    def metrics(rows):
        targets = sum(r["target_count"] for r in rows)
        total = math.fsum(r["sum_nll"] for r in rows)
        bytes_n = sum(r["content_bytes"] for r in rows)
        return {"document_count": len(rows), "target_count": targets, "sum_nll": total,
                "mean_nll": total/targets, "perplexity": math.exp(total/targets),
                "content_bytes": bytes_n, "content_bits_per_byte":
                    math.fsum(r["content_sum_nll"] for r in rows)/math.log(2)/bytes_n}
    return {"scope": "CH38 reserved visible raw test; not blind; evaluated only in CH39",
            "summary": metrics(records),
            "by_language": {l: metrics([r for r in records if r["language"] == l]) for l in LANGS},
            "records": records}


def compare_reports(reports: Iterable[dict]) -> dict:
    """The groups, prompts, targets and denominators fixed for each stage; no weight selection."""
    reports = tuple(reports)
    require(tuple(r["stage"] for r in reports) == STAGES, "missing or reordered stages")
    for field in ("training_config_sha256", "evaluation_plan_sha256", "data_manifest_sha256",
                  "tokenizer_sha256"):
        require(len({r[field] for r in reports}) == 1, f"inconsistent stage binding: {field}")
    first = reports[0]
    reference = first["evaluation"]["records"]
    fields = ("id", "group_id", "language", "kind", "messages", "expected", "prompt_ids")
    for candidate in reports[1:]:
        rows = candidate["evaluation"]["records"]
        require(len(rows) == len(reference) == 24, "incomplete task denominator")
        require(all(all(a[f] == b[f] for f in fields) and
                    a["teacher_forced"]["answer_ids"] == b["teacher_forced"]["answer_ids"]
                    for a,b in zip(reference, rows)), "task/reference changed between stages")
        a = first["ch38_reserved"]["records"]
        b = candidate["ch38_reserved"]["records"]
        require(len(a) == len(b) == 14 and all(
            x["id"] == y["id"] and x["target_count"] == y["target_count"] and
            x["target_ids_sha256"] == y["target_ids_sha256"] for x,y in zip(a,b)),
            "plain LM denominator changed")
    paired = {}
    for a,b in ((reports[0], reports[1]),(reports[1],reports[2]),(reports[0],reports[2])):
        rows_a, rows_b = a["evaluation"]["records"], b["evaluation"]["records"]
        counts = Counter((x["score"]["success"], y["score"]["success"]) for x,y in zip(rows_a,rows_b))
        paired[a["stage"]+"_to_"+b["stage"]] = {"both_correct": counts[1,1],
            "both_wrong": counts[0,0], "improved": counts[0,1], "regressed": counts[1,0]}
    return {"chapter": 39, "status": "PASS", "stages": list(STAGES),
            "evaluation_plan_sha256": first["evaluation_plan_sha256"],
            "training_config_sha256": first["training_config_sha256"],
            "data_manifest_sha256": first["data_manifest_sha256"],
            "tokenizer_sha256": first["tokenizer_sha256"],
            "same_tasks_and_targets": True, "fixed_terminal_selection": True,
            "by_stage": {r["stage"]: {"model_sha256": r["model_sha256"],
                "checkpoint_sha256": r["checkpoint_sha256"],
                "tasks": r["evaluation"]["summary"], "by_kind": r["evaluation"]["by_kind"],
                "by_language": r["evaluation"]["by_language"],
                "ch38_reserved": r["ch38_reserved"]["summary"],
                "oracle_greedy_decisions": r["evaluation"]["oracle"]["greedy_decisions"]}
                for r in reports},
            "paired_success_counts": paired,
            "limitations": "Same 24 visible authored tasks; two languages in 12 groups are correlated. No confidence/generalization claim. Tool requests parsed only, no execution."}
