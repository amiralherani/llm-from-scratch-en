"""CH25: independent numeric evidence for the assistant loss on train/val, with no update and no test.

We use only the runner's lineage-checked artifact loading. Unlike the training path,
no chat_forward, make_sft_labels, sft_nll or cross_entropy.
We derive the target positions from spans, and compute logsumexp(z)-z_y in FP64.
We also check that the padded rows equal, numerically, passing each conversation alone.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from run_ch25 import ROOT, CHECKPOINT, REPORT, prepare, open_sft_selected_checkpoint
from run_ch22 import require, write_json
import torch
from arabic_llm.sft_checkpoint import model_digest

ORACLE = "ch25_loss_oracle.json"
MEAN_ABS_TOL = 2e-6
TOKEN_ABS_TOL = 2e-5  # the FP32 order of operations differs between a batch and a single row.
PPL_REL_TOL = 3e-6
EXPECTED_COUNT = {"train": 154, "val": 44}


def independent_layout(encodings, vocab_size):
    """Rebuild X, Y and the mask by reading the original conversation's target positions directly."""
    lengths = [len(enc.ids) - 1 for enc in encodings]
    b, t = len(lengths), max(lengths)
    x = torch.full((b, t), 256, dtype=torch.long)
    y = torch.full((b, t), -100, dtype=torch.long)
    seg = torch.full((b, t), -1, dtype=torch.long)
    pos = torch.full((b, t), -1, dtype=torch.long)
    valid = torch.zeros((b, t), dtype=torch.bool)
    candidates = torch.zeros((b, t), dtype=torch.bool)
    for row, (enc, length) in enumerate(zip(encodings, lengths)):
        require(enc.mode == "complete" and enc.ids[0] == 257 and enc.ids[-1] == 258,
                "expected a full, BOS/EOS-framed chat")
        require(all(0 <= i < vocab_size and i != 256 for i in enc.ids), "invalid chat token")
        x[row, :length] = torch.tensor(enc.ids[:-1], dtype=torch.long)
        y[row, :length] = torch.tensor(enc.ids[1:], dtype=torch.long)
        seg[row, :length] = 0
        pos[row, :length] = torch.arange(length, dtype=torch.long)
        valid[row, :length] = True
        start = 0
        for span in enc.spans:
            require(span.start == start and span.start < span.end <= len(enc.ids),
                    "chat span coverage")
            start = span.end
            if span.role == "assistant" and span.kind in ("content", "eos"):
                require(span.start >= 1, "assistant target cannot be BOS")
                # the target position p in the full sequence matches the logit at p-1.
                candidates[row, span.start-1:span.end-1] = True
        require(start == len(enc.ids) and candidates[row].any().item(), "assistant coverage")
    require(not (candidates & ~valid).any().item(), "candidate on padding")
    return x, y, seg, pos, valid, candidates


def nll_values(logits, y, mask, vocab_size):
    require(tuple(logits.shape) == (*y.shape, vocab_size), "logit shape mismatch")
    require(logits.dtype == torch.float32 and torch.isfinite(logits).all().item(),
            "nonfinite or unexpected precision logits")
    z = logits[mask].double()
    target = y[mask]
    require(target.numel() > 0 and ((target >= 0) & (target < vocab_size)).all().item(),
            "invalid oracle target")
    # no CrossEntropy and no log_softmax; we sum by hand with the stable logsumexp.
    result = torch.logsumexp(z, dim=-1) - z.gather(1, target[:, None]).squeeze(1)
    require(torch.isfinite(result).all().item() and (result >= 0).all().item(), "invalid oracle NLL")
    return result


def compare_metrics(actual, reported, split):
    for field in ("target_count", "valid_target_count", "batches", "examples"):
        require(actual[field] == reported[field], f"{split} {field} mismatch")
    require(actual["target_count"] == EXPECTED_COUNT[split], f"{split} frozen target count mismatch")
    delta = {k: abs(actual[k] - reported[k]) for k in ("sum_nll", "mean_nll", "ppl")}
    require(delta["sum_nll"] <= MEAN_ABS_TOL * actual["target_count"]
            and delta["mean_nll"] <= MEAN_ABS_TOL
            and delta["ppl"] <= PPL_REL_TOL * actual["ppl"],
            f"{split} oracle/report numeric mismatch: {delta}")
    return delta


@torch.inference_mode()
def evaluate_independently(model, batches, reported, split):
    require(split in EXPECTED_COUNT, "oracle permits train/val only")
    v = model.config.vocab_size
    terms = []
    counts = dict(target_count=0, valid_target_count=0, batches=0, examples=0)
    max_token_delta = 0.0
    eos_targets = 0
    for batch in batches:
        x, y, seg, pos, valid, candidates = independent_layout(batch.encodings, v)
        # we check that our independent construction matches the CH24 positions; we do not use its mask in the computation.
        for actual, expected in ((x, batch.input_ids), (y, batch.target_ids),
                                 (seg, batch.segment_ids), (pos, batch.position_ids),
                                 (valid, batch.valid_mask), (candidates, batch.assistant_candidate_mask)):
            require(torch.equal(actual, expected), "independent batch layout mismatch")
        logits = model(x, segment_ids=seg, position_ids=pos, valid_mask=valid)
        batch_terms = nll_values(logits, y, candidates, v)
        # a second check: remove the padding and run each row alone without using the ChatBatch tensors.
        per_row = []
        for i, enc in enumerate(batch.encodings):
            t = len(enc.ids) - 1
            xr, yr = x[i:i+1, :t], y[i:i+1, :t]
            row_logits = model(xr, segment_ids=torch.zeros_like(xr),
                               position_ids=torch.arange(t)[None, :],
                               valid_mask=torch.ones_like(xr, dtype=torch.bool))
            per_row.append(nll_values(row_logits, yr, candidates[i:i+1, :t], v))
        unpadded = torch.cat(per_row)
        require(batch_terms.shape == unpadded.shape, "unpadded count mismatch")
        error = (batch_terms - unpadded).abs().max().item()
        require(error <= TOKEN_ABS_TOL, f"padded/unpadded token NLL mismatch: {error}")
        max_token_delta = max(max_token_delta, error)
        terms.extend(batch_terms.tolist())
        counts["target_count"] += int(candidates.sum().item())
        counts["valid_target_count"] += int(valid.sum().item())
        counts["batches"] += 1
        counts["examples"] += len(batch.encodings)
        eos_targets += int(((y == 258) & candidates).sum().item())
    require(len(terms) == counts["target_count"] > 0, "target count mismatch")
    summed = math.fsum(terms)
    mean = summed / len(terms)
    actual = {**counts, "sum_nll": summed, "mean_nll": mean, "ppl": math.exp(mean)}
    return {"oracle": actual, "reported": {k: reported[k] for k in actual},
            "abs_delta": compare_metrics(actual, reported, split),
            "assistant_eos_targets": eos_targets,
            "max_per_token_abs_delta_padded_vs_unpadded": max_token_delta}


def audit_model(model, batches, observation):
    require(set(batches) == set(EXPECTED_COUNT), "non-train/val batch inventory")
    before = model_digest(model)
    flags = [(m, m.training) for m in model.modules()]
    rng = torch.random.get_rng_state().clone()
    grads = [(p, None if p.grad is None else p.grad.clone()) for p in model.parameters()]
    try:
        model.eval()
        result = {split: evaluate_independently(model, batches[split], observation[split], split)
                  for split in ("train", "val")}
    finally:
        for module, training in flags:
            module.training = training
    after = model_digest(model)
    require(before == after, "oracle mutated model weights")
    require(all(module.training == flag for module, flag in flags), "oracle changed mode")
    require(torch.equal(rng, torch.random.get_rng_state()), "oracle changed global torch RNG")
    require(all((p.grad is None if g is None else p.grad is not None and torch.equal(g, p.grad))
                for p, g in grads), "oracle mutated model gradients")
    return {"model_sha256_before": before, "model_sha256_after": after,
            "weights_unchanged": True, "modes_unchanged": True,
            "gradients_unchanged": True, "torch_rng_unchanged": True,
            "epoch": observation["epoch"], "splits": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT/"artifacts")
    args = parser.parse_args()
    # prepare rebuilds train/val and checks the CH23/CH24 lineage, without tokenizing test.
    prepared = prepare()
    selected, report, _ = open_sft_selected_checkpoint(args.artifacts/CHECKPOINT,
                                                        args.artifacts/REPORT, prepared=prepared)
    observations = report["run"]["observations"]
    epoch = report["checkpoint"]["selected_epoch"]
    base = audit_model(prepared["base_model"], prepared["fixed_batches"], observations[0])
    tuned = audit_model(selected, prepared["fixed_batches"], observations[epoch])
    require(base["model_sha256_before"] == report["initial_model_sha256"]
            and tuned["model_sha256_before"] == report["checkpoint"]["model_sha256"],
            "oracle model hash differs from selected artifacts")
    record = {"chapter": 25, "status": "PASS",
              "method": "direct PackedDecoderLM FP32 forward; independent shifted assistant spans; FP64 logsumexp minus gather; padded vs unpadded token comparison",
              "no_sft_loss_helpers": True,
              "included_splits": ["train", "val"], "test_encoded": 0, "test_forward_calls": 0,
              "tolerance": {"mean_nll_abs": MEAN_ABS_TOL,
                            "sum_nll_abs_per_target": MEAN_ABS_TOL,
                            "ppl_relative": PPL_REL_TOL, "padded_unpadded_token_abs": TOKEN_ABS_TOL},
              "base": base, "selected": tuned}
    write_json(args.artifacts/ORACLE, record)
    for tag, model_record in (("base", base), ("selected", tuned)):
        for split, s in model_record["splits"].items():
            print(f"{tag} epoch={model_record['epoch']} {split} targets={s['oracle']['target_count']} "
                  f"mean_nll={s['oracle']['mean_nll']:.9f} "
                  f"report_abs_delta={s['abs_delta']['mean_nll']:.3g} "
                  f"padding_max_delta={s['max_per_token_abs_delta_padded_vs_unpadded']:.3g}")
    print("PASS independent CH25 loss oracle: 4 split/model checks; test untouched; weights unchanged")


if __name__ == "__main__":
    main()
