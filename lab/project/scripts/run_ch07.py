"""CH07 — deterministic CPU experiment: attention, differential checks, actual train batch."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.nn import functional as F

from arabic_llm.attention import QKVProjection, scaled_dot_product_attention
from arabic_llm.data_contract import CONTRACT_SHA256, iter_document_batches, load_frozen_data
from arabic_llm.embedding import TokenEmbedding
from arabic_llm.normalization import LayerNorm
from arabic_llm.tensor_batch import validate_batch

CONFIG = ROOT / "configs/tensor/ch07.json"
CONFIG_SHA256 = "9e77b9990b7b8e92950c03c9ea79faecf948c3ecb46bc5c6d89779ded229893d"


def compare(actual: torch.Tensor, reference: torch.Tensor, *, atol: float, rtol: float) -> dict:
    """Check the closeness, and keep the largest real error after converting to FP64."""
    if not torch.isfinite(actual).all().item() or not torch.isfinite(reference).all().item():
        raise RuntimeError("nonfinite comparison")
    torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
    a, r = actual.detach().double(), reference.detach().double()
    err = (a - r).abs()
    return {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype).removeprefix("torch."),
        "max_abs_error": err.max().item(),
        "max_reference_abs": r.abs().max().item(),
        "max_error_over_tolerance": (err / (atol + rtol * r.abs())).max().item(),
        "atol": atol, "rtol": rtol, "allclose": True,
    }


def hand_example() -> dict:
    """Two Q rows and three K/V; the reference is pure computation with Python lists and the chapter's equations."""
    q_rows = [[1.0, 0.0], [0.0, 1.0]]
    k_rows = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    v_rows = [[2.0, 0.0], [0.0, 4.0], [2.0, 4.0]]
    a = 1 / math.sqrt(2)
    e = math.exp(a)
    scores = [[a, 0.0, a], [0.0, a, a]]
    denominator = 2 * e + 1
    expected_w = [[e / denominator, 1 / denominator, e / denominator],
                  [1 / denominator, e / denominator, e / denominator]]
    expected_c = [[4 * e / denominator, 4 * (1 + e) / denominator],
                  [2 * (1 + e) / denominator, 8 * e / denominator]]
    q, k, v = (torch.tensor([rows], dtype=torch.float64) for rows in (q_rows, k_rows, v_rows))
    context, weights = scaled_dot_product_attention(q, k, v)
    checks = {
        "weights": compare(weights, torch.tensor([expected_w], dtype=q.dtype), atol=1e-12, rtol=1e-12),
        "context": compare(context, torch.tensor([expected_c], dtype=q.dtype), atol=1e-12, rtol=1e-12),
    }
    print("PASS hand-computed rectangular attention (two queries, three keys)")
    return {"q": q_rows, "k": k_rows, "v": v_rows,
            "scale": a, "scaled_scores": scores, "expected_weights": expected_w,
            "expected_context": expected_c, "actual_weights": weights[0].tolist(),
            "actual_context": context[0].tolist(), "checks": checks}


def parity_probe(cfg: dict) -> dict:
    """Compare our output and the Q/K/V gradients with the independent PyTorch operation in two cases of each kind."""
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    shapes = cfg["parity_shapes"]
    raw = [torch.randn(shapes[name], generator=gen, dtype=torch.float64)
           for name in ("q", "k", "v")]
    # a non-constant upstream gradient, to avoid comparing a naive sum or artificial zero derivatives.
    upstream = torch.randn((2, 3, 6), generator=gen, dtype=torch.float64) * 0.65 + 0.2
    km = torch.tensor([[True, True, False, True], [False, True, False, True]])
    qm = torch.tensor([[True, False, True], [True, True, False]])
    results = {}
    for name in ("float64", "float32"):
        dtype = getattr(torch, name)
        tol = cfg["parity_tolerances"][name]
        for mode in ("unmasked", "masked"):
            key_mask, query_mask = (km, qm) if mode == "masked" else (None, None)
            q, k, v = (r.to(dtype).detach().clone().requires_grad_() for r in raw)
            qr, kr, vr = (r.detach().clone().requires_grad_() for r in (q, k, v))
            dy = upstream.to(dtype)
            out, weights = scaled_dot_product_attention(
                q, k, v, key_valid_mask=key_mask, query_valid_mask=query_mask)
            # the SDPA interface expects B,H,T,D; we add one explicit head.
            # True means allowed, and we broaden the key mask to all queries.
            attn_mask = (None if key_mask is None else
                         key_mask[:, None, None, :].expand(-1, 1, q.shape[1], -1))
            ref = F.scaled_dot_product_attention(
                qr.unsqueeze(1), kr.unsqueeze(1), vr.unsqueeze(1),
                attn_mask=attn_mask, dropout_p=0.0, is_causal=False).squeeze(1)
            # we do not pass rows whose keys are all masked to the reference; we mask the query after it.
            if query_mask is not None:
                ref = ref.masked_fill(~query_mask[..., None], 0)
            if out.dtype != dtype or weights.dtype != dtype:
                raise RuntimeError("attention output dtype must equal q/k/v dtype")
            actual_grad = torch.autograd.grad(out, (q, k, v), grad_outputs=dy)
            reference_grad = torch.autograd.grad(ref, (qr, kr, vr), grad_outputs=dy)
            checks = {"context": compare(out, ref, **tol)}
            for label, got, expected in zip(("q_grad", "k_grad", "v_grad"), actual_grad, reference_grad):
                checks[label] = compare(got, expected, **tol)
                if torch.count_nonzero(got).item() == 0:
                    raise RuntimeError(f"{label} is entirely zero in parity probe")
            zero_counts = {}
            if query_mask is not None and key_mask is not None:
                key_pad = ~key_mask[:, None, :].expand_as(weights)
                zero_counts = {
                    "invalid_query_context_nonzero_count": int(torch.count_nonzero(out[~query_mask])),
                    "invalid_query_weights_nonzero_count": int(torch.count_nonzero(weights[~query_mask])),
                    "invalid_key_weights_nonzero_count": int(torch.count_nonzero(weights[key_pad])),
                    "invalid_query_q_grad_nonzero_count": int(torch.count_nonzero(actual_grad[0][~query_mask])),
                    "invalid_key_k_grad_nonzero_count": int(torch.count_nonzero(actual_grad[1][~key_mask])),
                    "invalid_key_v_grad_nonzero_count": int(torch.count_nonzero(actual_grad[2][~key_mask])),
                }
                if any(zero_counts.values()):
                    raise RuntimeError(f"padding invariant failed: {zero_counts}")
            print(f"PASS parity {name}/{mode}: " +
                  ", ".join(f"{k}={v['max_abs_error']:.8g}" for k, v in checks.items()))
            results[f"{name}_{mode}"] = {
                "dtype": name, "mask_mode": mode,
                "shapes": {**shapes, "context": list(out.shape), "weights": list(weights.shape)},
                "torch_reference_mask_shape": None if attn_mask is None else list(attn_mask.shape),
                "key_valid_mask": None if key_mask is None else key_mask.tolist(),
                "query_valid_mask": None if query_mask is None else query_mask.tolist(),
                "checks": checks, "all_gradients_finite": True, "padding_checks": zero_counts,
                "status": "PASS",
            }
    return results


def train_probe(cfg: dict) -> tuple[dict, dict]:
    """The pinned CH04 data -> the CH03 embedding -> the CH06 normalization -> the CH07 projection and attention."""
    data = load_frozen_data(ROOT)
    if CONTRACT_SHA256 != cfg["data_contract_sha256"]:
        raise RuntimeError("unexpected CH04 contract SHA-256")
    if data.hashes["artifacts/tokenizer_ch02.json"] != cfg["tokenizer_sha256"]:
        raise RuntimeError("unexpected tokenizer SHA-256")
    if data.hashes["data/ch02/prepared/train.jsonl"] != cfg["train_split_sha256"]:
        raise RuntimeError("unexpected train split SHA-256")
    if data.tokenizer.vocab_size != cfg["actual_vocab_size"]:
        raise RuntimeError("unexpected vocabulary size")
    batch = next(iter_document_batches(data.tokenizer, data.splits["train"],
                 batch_size=cfg["batch_size"], max_context=cfg["max_context"]))
    validate_batch(batch, max_context=cfg["max_context"])
    mask = batch.valid_mask
    d, dk, dv = cfg["embedding_dim"], cfg["key_dim"], cfg["value_dim"]
    embedding = TokenEmbedding(cfg["actual_vocab_size"], d, pad_id=data.tokenizer.PAD_ID,
                               seed=cfg["seed"], init_std=cfg["embedding_init_std"],
                               dtype=torch.float32, device="cpu")
    norm = LayerNorm(d, eps=cfg["eps"], dtype=torch.float32, device="cpu")
    projection = QKVProjection(d, dk, dv, bias=cfg["projection_bias"],
                               seed=cfg["seed"], dtype=torch.float32, device="cpu")
    x = embedding(batch.input_ids)
    normalized = norm(x)
    q, k, v = projection(normalized)
    out, weights = scaled_dot_product_attention(q, k, v, key_valid_mask=mask, query_valid_mask=mask)
    actual_shapes = {name: list(t.shape) for name, t in
                     (("embedding", x), ("normalized", normalized), ("q", q), ("k", k),
                      ("v", v), ("weights", weights), ("context", out))}
    actual_shapes["scores"] = list(weights.shape)
    expected_shapes = {"embedding": [4, 108, 64], "normalized": [4, 108, 64],
                       "q": [4, 108, 16], "k": [4, 108, 16], "v": [4, 108, 16],
                       "weights": [4, 108, 108], "context": [4, 108, 16], "scores": [4, 108, 108]}
    if actual_shapes != expected_shapes:
        raise RuntimeError(f"unexpected CH04 train shapes: {actual_shapes}")
    valid_count, pad_count = int(mask.sum()), int((~mask).sum())
    if (valid_count, pad_count) != (403, 29):
        raise RuntimeError("CH04 frozen batch valid/padding counts changed")
    tol = cfg["real_probe_tolerances"]
    row_sums = weights.sum(dim=-1)
    row_sum_check = compare(row_sums, mask.to(weights.dtype), **tol)
    valid_pairs = mask[:, :, None] & mask[:, None, :]
    zero_counts = {
        "invalid_key_weights_nonzero_count": int(torch.count_nonzero(weights[~mask[:, None, :].expand_as(weights)])),
        "invalid_query_weights_nonzero_count": int(torch.count_nonzero(weights[~mask])),
        "invalid_query_context_nonzero_count": int(torch.count_nonzero(out[~mask])),
    }
    if any(zero_counts.values()):
        raise RuntimeError(f"frozen PAD invariant failed: {zero_counts}")

    # separate the effect of the mask from the zero PAD initialization: change the invalid K/V on purpose.
    with torch.no_grad():
        k_bad, v_bad = k.detach().clone(), v.detach().clone()
        k_bad[~mask] += torch.arange(1, dk + 1, dtype=k.dtype) * 11
        v_bad[~mask] -= torch.arange(1, dv + 1, dtype=v.dtype) * 13
        out_bad, w_bad = scaled_dot_product_attention(q.detach(), k_bad, v_bad,
                                                      key_valid_mask=mask, query_valid_mask=mask)
        masked_changes = {"context_valid_positions": compare(out_bad[mask], out[mask], **tol),
                          "all_weights": compare(w_bad, weights, **tol)}
        # CH07 is not causal: change a later token, then check the first position in the same document.
        changed_ids = batch.input_ids.clone()
        b, query_pos, future_pos = 0, 0, 1
        if not mask[b, future_pos].item():
            raise RuntimeError("noncausality probe requires a later valid token")
        old_id = int(changed_ids[b, future_pos])
        new_id = 0 if old_id != 0 else 1
        changed_ids[b, future_pos] = new_id
        q2, k2, v2 = projection(norm(embedding(changed_ids)))
        out2, w2 = scaled_dot_product_attention(q2, k2, v2, key_valid_mask=mask, query_valid_mask=mask)
        query_difference = (q2[b, query_pos] - q[b, query_pos]).abs().max().item()
        first_difference = (out2[b, query_pos] - out[b, query_pos]).abs().max().item()
        first_weights_difference = (w2[b, query_pos] - weights[b, query_pos]).abs().max().item()
        if query_difference > tol["atol"] or first_difference <= tol["atol"]:
            raise RuntimeError("noncausality probe failed")
        if first_weights_difference <= tol["atol"]:
            raise RuntimeError("future-token perturbation did not affect first weight row")

    # a gradient consistency test only; we build no optimizer and do not call optimizer.step.
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"] + 1)
    dy = torch.randn(out.shape, generator=gen, dtype=out.dtype)
    parameter_list = tuple(projection.named_parameters())
    leaves = (("q", q), ("k", k), ("v", v), ("embedding.weight", embedding.weight),
              ("layernorm.weight", norm.weight), ("layernorm.bias", norm.bias))
    leaves += tuple(("projection." + name, parameter) for name, parameter in parameter_list)
    gradients = torch.autograd.grad(out, tuple(t for _, t in leaves), grad_outputs=dy)
    gradient_summary = {}
    for (name, _), gradient in zip(leaves, gradients):
        if not torch.isfinite(gradient).all().item() or not torch.count_nonzero(gradient).item():
            raise RuntimeError(f"nonfinite or all-zero gradient: {name}")
        gradient_summary[name] = {"shape": list(gradient.shape), "all_finite": True,
                                  "max_abs": gradient.abs().max().item()}
    padded_grad_counts = {name: int(torch.count_nonzero(grad[~mask]))
                          for name, grad in zip(("q", "k", "v"), gradients[:3])}
    if any(padded_grad_counts.values()):
        raise RuntimeError("PAD q/k/v gradients must be zero")
    if int(torch.count_nonzero(gradients[3][data.tokenizer.PAD_ID])) != 0:
        raise RuntimeError("PAD embedding gradient must be zero")

    key_elements = math.prod(actual_shapes["scores"])
    memory = {
        "score_elements": key_elements,
        "score_bytes_fp32": key_elements * 4,
        "weights_elements": weights.numel(),
        "weights_bytes": weights.numel() * weights.element_size(),
        "score_plus_weights_bytes_fp32": key_elements * 8,
        "note": "Raw tensor payload only. No allocator peak, timing, or kernel benchmark.",
    }
    metrics = {
        "shapes": actual_shapes,
        "valid_rows": valid_count, "padded_rows": pad_count, "lengths": batch.lengths.tolist(),
        "valid_query_key_pairs": int(valid_pairs.sum()),
        "possible_query_key_pairs": weights.numel(),
        "projection_parameter_shapes": {name: list(param.shape) for name, param in parameter_list},
        "projection_trainable_parameters": sum(param.numel() for _, param in parameter_list),
        "padding": {"row_sum_vs_valid_mask": row_sum_check,
                    "valid_row_sum_min": row_sums[mask].min().item(),
                    "valid_row_sum_max": row_sums[mask].max().item(),
                    **zero_counts, "padded_qkv_grad_nonzero_counts": padded_grad_counts,
                    "padded_embedding_grad_nonzero_count": 0,
                    "masked_key_value_perturbation": masked_changes},
        "noncausal_future_token_probe": {
            "example_index": b, "earlier_query_index": query_pos, "later_token_index": future_pos,
            "old_token_id": old_id, "replacement_token_id": new_id,
            "earlier_q_max_abs_change": query_difference,
            "earlier_context_max_abs_change": first_difference,
            "earlier_weights_max_abs_change": first_weights_difference,
            "causal_mask_present": False,
        },
        "gradient_summary_no_optimizer": gradient_summary,
        "raw_memory_estimate": memory,
    }
    provenance = {
        "artifact_sha256": dict(data.hashes), "data_contract_sha256": CONTRACT_SHA256,
        "split_used_for_probe": "train",
        "validation_and_test_policy": ("CH04 loader verifies the frozen corpus structurally; "
                                       "CH07 does not tokenize, evaluate or fit validation/test examples."),
        "optimizer": None, "checkpoint": None,
    }
    print(f"PASS actual train attention {actual_shapes['context']}: {valid_count} valid, {pad_count} padded")
    print(f"PASS noncausal probe earlier output change={first_difference:.8g}; gradients finite; masked K/V ignored")
    return metrics, provenance


def numerical_probes() -> dict:
    """Deterministic examples; we do not claim they generalize to every distribution or every numeric type."""
    # raw exp fails on a large FP32 input; subtracting the largest element prevents overflow in this case.
    logits = torch.tensor([[1000.0, 1001.0, 1002.0]], dtype=torch.float32)
    raw_exp = logits.exp()
    naive = raw_exp / raw_exp.sum(dim=-1, keepdim=True)
    shifted = (logits - logits.amax(dim=-1, keepdim=True)).exp()
    stable = shifted / shifted.sum(dim=-1, keepdim=True)
    q = torch.ones((1, 1, 16), dtype=torch.float64)
    k = torch.tensor([[[1.0] * 16, [0.5] * 16, [0.0] * 16]], dtype=torch.float64)
    v = torch.tensor([[[1.0], [0.5], [0.0]]], dtype=torch.float64)
    s = q @ k.transpose(-1, -2)
    _, scaled_w = scaled_dot_product_attention(q, k, v)
    unscaled_w = torch.softmax(s, dim=-1)
    if torch.isfinite(naive).all().item() or not torch.isfinite(stable).all().item():
        raise RuntimeError("stable softmax demonstration did not show expected behavior")
    if not (unscaled_w.max().item() > scaled_w.max().item()):
        raise RuntimeError("scaling example did not reduce weight concentration")
    return {
        "stable_softmax_fp32": {"logits": logits[0].tolist(),
                               "naive_nonfinite_count": int((~torch.isfinite(naive)).sum()),
                               "stable_probabilities": stable[0].tolist()},
        "sqrt_scaling_fixed_example": {"key_dim": 16,
                                       "unscaled_logits": s[0, 0].tolist(),
                                       "scaled_logits": (s / 4)[0, 0].tolist(),
                                       "without_scale_weights": unscaled_w[0, 0].tolist(),
                                       "with_scale_weights": scaled_w[0, 0].tolist(),
                                       "note": "Fixed illustration; not a statement about all learned activation distributions."},
    }


def run(output_dir: Path) -> dict:
    raw = CONFIG.read_bytes()
    if sha256(raw).hexdigest() != CONFIG_SHA256:
        raise RuntimeError("CH07 fixed configuration SHA-256 mismatch")
    cfg = json.loads(raw)
    torch.set_num_threads(cfg["torch_threads"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    hand = hand_example()
    parity = parity_probe(cfg)
    train, provenance = train_probe(cfg)
    numeric = numerical_probes()
    report = {
        "format": "arabic_llm.ch07_report",
        "version": 1, "chapter": "CH07", "status": "PASS",
        "environment": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                        "device": "cpu", "torch_threads": torch.get_num_threads(),
                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
        "config_sha256": CONFIG_SHA256, "config": cfg, "hand_example": hand,
        "parity": parity, "train_attention": train, "numerical_probes": numeric,
        "data_contract": provenance,
        "limitations": [
            "Single-head noncausal attention, no optimizer, checkpoint, or language-model training.",
            "Independent differential checks compare values within numerical tolerances, not bitwise reference equality.",
            "No interpretation of attention weights as learned semantics; parameters are randomly initialized.",
            "Only FP32 and FP64 are compared on CPU; no GPU or mixed-precision benchmark.",
            "Raw score/weight payload is not allocator peak or total training memory.",
            "Next-token prediction requires a causal mask; PAD masking alone is insufficient.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ch07_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("PASS CH07 attention probe; report written")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    run(args.output_dir)
