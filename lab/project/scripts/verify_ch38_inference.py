"""CH38: standalone NLL oracle and greedy full-prefix versus KV verification.

Uses the verified CH38 checkpoint and same model implementation, but no
project sampler or cache in the full-prefix oracle. Authored prompts only.
Two independent reloads agree; the report is not a language quality score.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from arabic_llm.capstone_inference import (
    CapstoneBackend, frame_continuation, full_logits, tensor_sha,
)
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.serving_protocol import ServingRequest
from arabic_llm.serving_worker import WorkerRequestError
from arabic_llm.sft_checkpoint import model_digest
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

ROOT = Path(__file__).resolve().parents[1]
# New demonstration prompts specified independently of corpus inspection.
# They are NOT scored or claimed as heldout evaluation.
PROMPTS = (
    ("demo-ar", ar("verify_ch38_inference_30"), 24),
    ("demo-en", "An engineer opens a clean notebook and", 24),
    ("demo-bilingual", ar("verify_ch38_inference_32"), 24),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def exact_length_prompt(tokenizer, length):
    """Construct synthetic boundary prompt from a repeated unmerged byte."""
    for c in ("~", "@", "%", "#", "Z", "|", "^"):
        for n in range(1, 4*length+1):
            text = c*n
            got = len(frame_continuation(tokenizer, text))
            if got == length:
                return text
            if got > length:
                break
    raise ValueError("cannot construct deterministic boundary")


def request_plan(tokenizer, context):
    exact = exact_length_prompt(tokenizer, context-1)
    too_long = exact_length_prompt(tokenizer, context+1)
    return [
        (ServingRequest(i, p, min(k, context-len(frame_continuation(tokenizer, p)))), "ok")
        for i,p,k in PROMPTS
    ] + [
        (ServingRequest("boundary-exact", exact, 1), "ok"),
        (ServingRequest("reject-reserve", exact, 2), "context_limit"),
        (ServingRequest("reject-length", too_long, 1), "context_limit"),
        (ServingRequest("repeat-ar", PROMPTS[0][1], min(PROMPTS[0][2],
                         context-len(frame_continuation(tokenizer, PROMPTS[0][1])))), "ok")
    ]


@torch.inference_mode()
def direct_greedy(model, tokenizer, prompt_ids, budget):
    """Full prefix, independent argmax + deterministic smallest-index tie."""
    ctx = model.config.context_length
    v = model.config.vocab_size
    ids = list(prompt_ids)
    require(1 <= budget <= ctx-len(ids), "full-prefix context budget")
    new, positions, min_margin = [], 0, math.inf
    for _ in range(budget):
        x = torch.tensor([ids], dtype=torch.long, device="cpu")
        logits = model(x, segment_ids=torch.zeros_like(x),
                       position_ids=torch.arange(len(ids), dtype=torch.long)[None, :],
                       valid_mask=torch.ones_like(x, dtype=torch.bool))
        require(logits.shape == (1, len(ids), v) and logits.dtype == torch.float32 and
                logits.device.type == "cpu" and torch.isfinite(logits).all().item(),
                "full-prefix shape/numerics")
        scores = logits[0, -1].tolist()
        ranking = sorted((i for i in range(v) if i not in (tokenizer.PAD_ID, tokenizer.BOS_ID)),
                         key=lambda i: (-scores[i], i))
        chosen = ranking[0]
        min_margin = min(min_margin, scores[chosen]-scores[ranking[1]])
        positions += len(ids)
        new.append(chosen)
        ids.append(chosen)
        if chosen == tokenizer.EOS_ID:
            break
    try:
        text = tokenizer.decode(new, errors="strict")
        valid = True
    except UnicodeDecodeError:
        text = tokenizer.decode(new, errors="replace")
        valid = False
    stop = ("eos" if new[-1] == tokenizer.EOS_ID else
            "context_limit" if len(ids) == ctx else "max_new_tokens")
    return {"generated_ids": new, "text": text, "utf8_valid": valid, "stop_reason": stop,
            "forward_calls": len(new), "forward_token_positions": positions,
            "minimum_top1_top2_logit_margin": min_margin}


@torch.inference_mode()
def standalone_nll(model, dataset):
    """Each packed segment alone; no padding, packed-mask cross talk or loss helper."""
    costs = []
    segments = 0
    for row in dataset.rows:
        for seg in row.segments:
            x = torch.tensor([seg.input_ids], dtype=torch.long, device="cpu")
            y = torch.tensor(seg.labels, dtype=torch.long, device="cpu")
            logits = model(x, segment_ids=torch.zeros_like(x),
                           position_ids=torch.arange(x.shape[1], dtype=torch.long)[None, :],
                           valid_mask=torch.ones_like(x, dtype=torch.bool))[0].double()
            require(logits.shape == (len(y), model.config.vocab_size) and
                    torch.isfinite(logits).all().item(), "NLL shape/numerics")
            costs.extend((torch.logsumexp(logits, dim=-1)-logits[torch.arange(len(y)), y]).tolist())
            segments += 1
    require(len(costs) == dataset.target_count and len(costs) > 0, "NLL target coverage")
    return {"targets": len(costs), "segments": segments,
            "standalone_fp64_mean_nll": math.fsum(costs)/len(costs)}


def verify(bundle, output, *, root=ROOT):
    from arabic_llm.ch38_data import prepare_ch38_data
    from arabic_llm.ch38_train import build_plan, restore_model

    checkpoint_path = bundle/"terminal.ckpt"
    report = json.loads((bundle/"training_report.json").read_bytes())
    sha_ckpt = file_sha(checkpoint_path)
    require(sha_ckpt == report["checkpoint_sha256"], "report checkpoint SHA")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)
    with TemporaryDirectory(prefix="ch38_rebind_") as t:
        tmp = Path(t)
        prepared = prepare_ch38_data(tmp, root=root)
        plan = build_plan(prepared, root=root)
        for n in ("data_manifest.json", "model_config.json", "tokenizer.json"):
            require((tmp/n).read_bytes() == (bundle/n).read_bytes(), "rebind artifact differs: "+n)
        require(plan.binding.to_dict() == report["binding"], "trusted rebuild binding")
        initial = restore_model(plan, checkpoint_path, expected_sha256=sha_ckpt).engine.model
        second = restore_model(plan, checkpoint_path, expected_sha256=sha_ckpt).engine.model
        before = model_digest(initial)
        require(before == model_digest(second) == report["final_model_sha256"],
                "restored weight identity")
        # Independently regenerate the claimed seed's initial tensors, never load
        # historical weights. This checks initial identity, not a replay of updates.
        seeded = PackedDecoderLM(prepared.profile, seed=3801, dtype=torch.float32,
                                 device="cpu", backend="sdpa_math", base=10000.0, eps=1e-5)
        seeded_digest = model_digest(seeded)
        require(seeded_digest == report["initial_model_sha256"] != before,
                "seeded initialization fingerprint mismatch")
        del seeded
        tok, context = prepared.tokenizer, prepared.profile.context_length
        backend = CapstoneBackend(second, tok, prepared.tokenizer_path, before, sha_ckpt)
        records, rejects = [], []
        for request, expect in request_plan(tok, context):
            ids = frame_continuation(tok, request.prompt)
            if expect != "ok":
                try:
                    backend(request)
                except WorkerRequestError as err:
                    require(err.code == expect, "incorrect rejection")
                    rejects.append({"request_id": request.request_id, "code": err.code,
                                    "prompt_tokens": len(ids),
                                    "max_new_tokens": request.max_new_tokens})
                    continue
                raise ValueError("over-context request unexpectedly accepted")
            a, b = full_logits(initial, ids), full_logits(second, ids)
            require(torch.equal(a, b), "independent reload exact logits")
            original = direct_greedy(initial, tok, ids, request.max_new_tokens)
            reloaded = direct_greedy(second, tok, ids, request.max_new_tokens)
            require(original == reloaded, "independent reload exact generation")
            cached = backend(request)
            fields = ("generated_ids", "text", "utf8_valid", "stop_reason", "forward_calls")
            require(all(original[k] == cached[k] for k in fields), "cached/full-prefix divergence")
            p, n = len(ids), len(original["generated_ids"])
            cp = p+n-1
            per_position = 2*prepared.profile.n_layers*prepared.profile.n_kv_heads*prepared.profile.head_dim*4
            require(n >= 1 and cached["forward_token_positions"] == cp and
                    original["forward_token_positions"] == n*p+n*(n-1)//2 and
                    cached["peak_cache_bytes"] == cp*per_position, "inference accounting")
            records.append({"request": request.to_dict(), "prompt_ids": list(ids),
                            "logits_shape": list(a.shape), "logits_sha256_reload1": tensor_sha(a),
                            "logits_sha256_reload2": tensor_sha(b), "reload_exact_logits": True,
                            "reload_exact_generation": True, "direct_full_prefix": original,
                            "cached": cached})
        require(len(records) == 5 and len(rejects) == 2 and records[0]["cached"] == records[-1]["cached"],
                "repeat and rejection coverage")
        nll = {}
        for split, ds in (("train", plan.train), ("val", plan.val)):
            got = standalone_nll(initial, ds)
            expected = report["observations"][-1][split]
            diff = abs(got["standalone_fp64_mean_nll"]-expected["mean_nll"])
            require(got["targets"] == expected["target_count"] and diff <= 2e-6,
                    "independent FP64 NLL differs: "+split)
            nll[split] = {**got, "reported_mean_nll": expected["mean_nll"], "absolute_delta": diff}
        require(model_digest(initial) == model_digest(second) == before and
                file_sha(checkpoint_path) == sha_ckpt, "verification mutated weights")
    result = {"chapter": 38, "status": "PASS", "model_sha256": before, "checkpoint_sha256": sha_ckpt,
              "initial_model_sha256_recomputed": seeded_digest, "seeded_initial_identity_verified": True,
              "reloads": 2, "exact_reload_logits_cases": len(records),
              "exact_reload_generation_cases": len(records), "cached_matches_full_cases": len(records),
              "greedy_decisions": sum(r["cached"]["generated_tokens"] for r in records),
              "full_prefix_positions": sum(r["direct_full_prefix"]["forward_token_positions"] for r in records),
              "cached_positions": sum(r["cached"]["forward_token_positions"] for r in records),
              "minimum_logit_margin": min(r["direct_full_prefix"]["minimum_top1_top2_logit_margin"] for r in records),
              "valid_utf8_cases": sum(r["cached"]["utf8_valid"] for r in records),
              "max_stored_kv_bytes": max(r["cached"]["peak_cache_bytes"] for r in records),
              "records": records, "context_rejections": rejects, "standalone_nll": nll,
              "reserved_test_model_forwards": 0, "weights_mutated": False,
              "limitations": "Two reloads share model/tokenizer implementation. Full-prefix argmax and FP64 standalone NLL are independent of serving sampler and packed loss. Authored prompts are demonstrations, not a heldout quality score; local in-process serving backend only."}
    with output.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(f"CH38 independent NLL and KV oracle PASS: {result['greedy_decisions']} greedy decisions")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=ROOT/"artifacts/ch38")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    verify(a.bundle, a.output)
