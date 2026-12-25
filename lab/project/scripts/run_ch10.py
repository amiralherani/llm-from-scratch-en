"""CH10: a deterministic check of the classical causal transformer before any training."""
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

from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM
from arabic_llm.data_contract import CONTRACT_SHA256, iter_document_batches, load_frozen_data
from arabic_llm.tensor_batch import IGNORE_INDEX, validate_batch

CONFIG = ROOT / "configs/model/ch10_classical.json"
CONFIG_SHA256 = "d2e75cbe1a5a3ed51c53290bedd2c9b0ca17fb2867003c87a312bb370551a176"


def count_nonzero(x: torch.Tensor) -> int:
    return int(torch.count_nonzero(x))


def require(check: bool, message: str) -> None:
    if not check:
        raise RuntimeError(message)


def max_change(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.detach().double() - b.detach().double()).abs().max().item()


def compare(a: torch.Tensor, b: torch.Tensor, *, atol: float, rtol: float) -> dict:
    require(bool(torch.isfinite(a).all() and torch.isfinite(b).all()), "nonfinite comparison")
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    return {"shape": list(a.shape), "max_abs_error": max_change(a, b),
            "atol": atol, "rtol": rtol, "allclose": True}


def reference_forward(model: ClassicalDecoderLM, ids: torch.Tensor,
                      p: dict[str, torch.Tensor]) -> torch.Tensor:
    """A reference of PyTorch's built-in operations, with independent weights; it does not call the model."""
    cfg = model.config
    b, t = ids.shape
    d, h, dh = cfg.embedding_dim, cfg.num_heads, cfg.embedding_dim // cfg.num_heads
    valid = ids.ne(cfg.pad_id)

    def mask(x: torch.Tensor) -> torch.Tensor:
        return x.masked_fill(~valid[..., None], 0)

    x = mask(F.embedding(ids, p["token_embedding.weight"]) +
             p["position_weight"][:t].unsqueeze(0))
    # we let a masked query row see its diagonal only, to avoid softmax(-inf).
    # the output is masked later; a valid query does not reach the padding.
    pos = torch.arange(t, device=ids.device)
    keep = ((pos[:, None] >= pos[None, :])[None, None] &
            valid[:, None, :, None] & valid[:, None, None, :])
    keep = keep | ((~valid[:, None, :, None]) &
                   torch.eye(t, dtype=torch.bool, device=ids.device)[None, None])

    for i, block in enumerate(model.blocks):
        root = f"blocks.{i}."
        n = F.layer_norm(x, (d,), p[root+"norm1.weight"],
                         p[root+"norm1.bias"], block.norm1.eps)
        q, k, v = (F.linear(n, p[root+"attention.qkv."+nme+"_weight"])
                   .reshape(b, t, h, dh).transpose(1, 2)
                   for nme in ("q", "k", "v"))
        # a reference independent of the hand-written softmax in CH08.
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=keep,
                                           dropout_p=0.0, is_causal=False)
        z = z.transpose(1, 2).reshape(b, t, d)
        x = mask(x + mask(F.linear(z, p[root+"attention.out_weight"])))
        n = F.layer_norm(x, (d,), p[root+"norm2.weight"],
                         p[root+"norm2.bias"], block.norm2.eps)
        u = F.linear(n, p[root+"ffn.up_weight"], p[root+"ffn.up_bias"])
        a = F.gelu(u, approximate="none")
        f = F.linear(a, p[root+"ffn.down_weight"], p[root+"ffn.down_bias"])
        x = mask(x + mask(f))
    x = F.layer_norm(x, (d,), p["final_norm.weight"],
                     p["final_norm.bias"], model.final_norm.eps)
    return mask(F.linear(mask(x), p["lm_head_weight"]))


def tiny_reference(cfg: dict) -> dict:
    # left, inner and right padding, and a fully empty row.
    tiny = ClassicalConfig(vocab_size=13, max_context=8, embedding_dim=8,
                           num_heads=2, hidden_dim=12, num_layers=2, pad_id=12)
    ids = torch.tensor([[12, 1, 12, 2, 3], [4, 5, 6, 12, 12],
                        [12, 12, 12, 12, 12]])
    valid = ids.ne(tiny.pad_id)
    model = ClassicalDecoderLM(tiny, seed=cfg["seed"], dtype=torch.float64)
    # non-zero biases in an isolated test model, so the padding test does not pass trivially.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".bias"):
                parameter.copy_(torch.linspace(-0.1, 0.15, parameter.numel(),
                                               dtype=parameter.dtype))
    params = dict(model.named_parameters())
    ref = {name: p.detach().clone().requires_grad_() for name, p in params.items()}
    y = model(ids, valid_mask=valid)
    yr = reference_forward(model, ids, ref)
    tol = cfg["fp64_tolerances"]
    output = compare(y, yr, **tol)
    rng = torch.Generator().manual_seed(cfg["seed"] + 91)
    dy = torch.randn(y.shape, dtype=y.dtype, generator=rng)
    ag = torch.autograd.grad(y, tuple(params.values()), grad_outputs=dy)
    rg = torch.autograd.grad(yr, tuple(ref.values()), grad_outputs=dy)
    gradient = {k: compare(a, r, **tol) for k, a, r in zip(params, ag, rg)}
    require(count_nonzero(y[~valid]) == 0, "nonzero padded tiny logits")
    require(count_nonzero(yr[~valid]) == 0, "nonzero padded reference logits")
    require(count_nonzero(ag[list(params).index("token_embedding.weight")][tiny.pad_id]) == 0,
            "nonzero tiny PAD embedding gradient")
    # an identity path test: setting the two output projections to zero (an isolated test).
    block = model.blocks[0]
    with torch.no_grad():
        x = torch.randn(3, 5, tiny.embedding_dim, dtype=torch.float64, generator=rng)
        block.attention.out_weight.zero_()
        block.ffn.down_weight.zero_()
        block.ffn.down_bias.zero_()
        actual = block(x, valid_mask=valid)
        expected = x.masked_fill(~valid[..., None], 0)
        identity = compare(actual, expected, atol=0, rtol=0)
    max_grad_error = max(v["max_abs_error"] for v in gradient.values())
    print(f"PASS FP64 independent full-model functional parity: logits error={output['max_abs_error']:.9g}, "
          f"all parameter gradient max error={max_grad_error:.9g}")
    print("PASS residual identity with zeroed branches and nonzero normalization biases")
    return {"ids": ids.tolist(), "output": output, "all_parameter_gradients": gradient,
            "gradient_tensor_count": len(gradient), "max_gradient_abs_error": max_grad_error,
            "padded_logits_nonzero_count": count_nonzero(y[~valid]),
            "residual_identity_zeroed_branches": identity,
            "note": "Isolated synthetic model with nonzero test biases; not the actual frozen-data probe model."}


def payload(x: torch.Tensor) -> dict:
    return {"shape": list(x.shape), "elements": x.numel(),
            "bytes": x.numel()*x.element_size()}


def train_probe(cfg: dict) -> tuple[dict, dict]:
    data = load_frozen_data(ROOT)
    if (CONTRACT_SHA256 != cfg["data_contract_sha256"] or
        data.hashes["artifacts/tokenizer_ch02.json"] != cfg["tokenizer_sha256"] or
        data.hashes["data/ch02/prepared/train.jsonl"] != cfg["train_split_sha256"] or
        data.tokenizer.vocab_size != cfg["model"]["vocab_size"] or
        data.tokenizer.PAD_ID != cfg["model"]["pad_id"]):
        raise RuntimeError("unexpected frozen data provenance")
    mc = ClassicalConfig(**cfg["model"])
    batch = next(iter_document_batches(data.tokenizer, data.splits["train"],
                                       batch_size=cfg["batch_size"], max_context=mc.max_context))
    validate_batch(batch, max_context=mc.max_context)
    ids, valid = batch.input_ids, batch.valid_mask
    b, t = ids.shape
    d, v = mc.embedding_dim, mc.vocab_size
    require((b, t) == (4, 108), "unexpected frozen input shape")
    require((int(valid.sum()), int((~valid).sum())) == (403, 29), "unexpected frozen mask")
    rng_before = torch.random.get_rng_state().clone()
    model = ClassicalDecoderLM(mc, seed=cfg["seed"], dtype=torch.float32)
    require(torch.equal(rng_before, torch.random.get_rng_state()),
            "model initialization changed global RNG")
    params = dict(model.named_parameters())
    snapshot = {name: p.detach().clone() for name, p in params.items()}
    count = sum(p.numel() for p in params.values())
    require(count == mc.expected_parameter_count == 206080, "unexpected parameter count")
    require(all(p.requires_grad for p in params.values()), "unexpected frozen parameters")
    require(model.lm_head_weight.data_ptr() != model.token_embedding.weight.data_ptr(), "unexpected weight tying")

    # hooks for monitoring only; they do not change the inputs or the outputs.
    traces = {}
    modules = {"token_embedding": model.token_embedding,
               **{f"block_{i}": block for i, block in enumerate(model.blocks)},
               "final_norm": model.final_norm}
    handles = []
    for name, module in modules.items():
        def capture(_module, _args, output, key=name):
            traces[key] = output
        handles.append(module.register_forward_hook(capture))
    try:
        y = model(ids, valid_mask=valid)
    finally:
        for handle in handles:
            handle.remove()
    require(y.shape == (b, t, v), "unexpected output shape")
    require(bool(torch.isfinite(y).all()), "nonfinite logits")
    require(count_nonzero(y[~valid]) == 0, "nonzero PAD logits")
    for name, z in traces.items():
        require(z.shape == (b, t, d), f"unexpected trace shape for {name}")
        if name != "final_norm":
            require(count_nonzero(z[~valid]) == 0, f"PAD leakage in {name}")

    tol = cfg["fp32_tolerances"]
    with torch.no_grad():
        yr = reference_forward(model, ids, snapshot)
        real_reference = compare(y, yr, **tol)
        future = cfg["future_index"]
        require(bool(valid[0, :future+1].all()), "prefix mutation requires valid tokens")
        changed = ids.clone()
        old = int(changed[0, future])
        changed[0, future] = 0 if old != 0 else 1
        yc = model(changed)
        earlier = max_change(yc[0, :future], y[0, :future])
        other = max_change(yc[1:], y[1:])
        changed_now = max_change(yc[0, future], y[0, future])
        require(earlier == 0 and other == 0 and changed_now > tol["atol"], "future/batch isolation failed")
        truncation = compare(model(ids[:, :future]), y[:, :future], **tol)
        # extra padding on the right of the sequence, with the real positions kept as they are.
        extra = min(mc.max_context - t, 5)
        padded = F.pad(ids, (0, extra), value=mc.pad_id)
        yp = model(padded)
        padding = compare(yp[:, :t], y, **tol)
        require(count_nonzero(yp[:, t:]) == 0, "nonzero newly padded logits")
        explicit_implicit = compare(model(ids), y, atol=0, rtol=0)
        batch_independent = compare(model(ids[:1]), y[:1], **tol)

    # check the direction of causality in the derivative, not the output alone.
    probe = y[0, future-1, 0]
    emb_grad, pos_grad = torch.autograd.grad(
        probe, (traces["token_embedding"], model.position_weight), retain_graph=True)
    leak = {"future_embedding_nonzero_count": count_nonzero(emb_grad[0, future:]),
            "other_examples_embedding_nonzero_count": count_nonzero(emb_grad[1:]),
            "future_position_nonzero_count": count_nonzero(pos_grad[future:])}
    require(not any(leak.values()), "causal or batch gradient leakage")
    require(count_nonzero(emb_grad[0, :future]) > 0, "vacuous causal gradient probe")
    require(count_nonzero(pos_grad[:future]) > 0, "vacuous position gradient probe")

    # an initial loss only to check that the targets are shifted right; there is no optimization step.
    nll = F.cross_entropy(y.reshape(-1, v), batch.labels.flatten(),
                          ignore_index=IGNORE_INDEX)
    selected = y[valid]
    targets = batch.labels[valid]
    manual = (selected.logsumexp(dim=-1) -
              selected.gather(-1, targets[:, None]).squeeze(-1)).mean()
    loss_check = compare(nll.reshape(1), manual.reshape(1), **tol)
    leaves = tuple(traces.values()) + tuple(params.values())
    grads = torch.autograd.grad(nll, leaves)
    summaries = {}
    for (name, p), g in zip((*traces.items(), *params.items()), grads):
        require(g.shape == p.shape and bool(torch.isfinite(g).all()), f"invalid gradient: {name}")
        require(count_nonzero(g) > 0, f"all-zero tensor gradient: {name}")
        summaries[name] = {"shape": list(g.shape), "all_finite": True,
                           "nonzero_count": count_nonzero(g), "max_abs": g.abs().max().item()}
    by_name = dict(zip((*traces, *params), grads))
    padding_grad = {f"{name}_gradient_nonzero_count": count_nonzero(by_name[name][~valid])
                    for name in traces}
    padding_grad["pad_embedding_row_nonzero_count"] = count_nonzero(
        by_name["token_embedding.weight"][mc.pad_id])
    padding_grad["unused_position_rows_nonzero_count"] = count_nonzero(
        by_name["position_weight"][t:])
    require(not any(padding_grad.values()), "padding or unused position gradient leakage")
    state_change = max(max_change(p, snapshot[name]) for name, p in params.items())
    require(state_change == 0, "model parameters modified by verification")
    param_groups = {
        "token_embedding": model.token_embedding.weight.numel(),
        "position_embedding": model.position_weight.numel(),
        "blocks": [sum(p.numel() for p in block.parameters()) for block in model.blocks],
        "final_norm": sum(p.numel() for p in model.final_norm.parameters()),
        "lm_head": model.lm_head_weight.numel(),
        "total": count,
    }
    report = {
        "shapes": {"input_ids": list(ids.shape), "labels": list(batch.labels.shape),
                   "valid_mask": list(valid.shape), **{k: list(z.shape) for k, z in traces.items()},
                   "logits": list(y.shape)},
        "lengths": batch.lengths.tolist(), "valid_rows": int(valid.sum()), "padded_rows": int((~valid).sum()),
        "parameters": {"groups": param_groups, "shapes": {name: list(p.shape) for name,p in params.items()},
                       "expected_count": mc.expected_parameter_count, "actual_count": count,
                       "parameter_tensors": len(params), "all_trainable": True,
                       "embedding_and_head_tied": False, "max_change_after_gradient_probe": state_change},
        "logits": {"all_finite": True, "padded_nonzero_count": count_nonzero(y[~valid]),
                   "max_abs": y.detach().abs().max().item(), "functional_reference": real_reference},
        "causal": {"example": 0, "changed_index": future, "old_id": old, "new_id": int(changed[0,future]),
                   "earlier_logits_max_abs_change": earlier, "other_examples_max_abs_change": other,
                   "changed_position_logits_max_abs_change": changed_now, "prefix_truncation": truncation,
                   "prefix_logit_gradient": {**leak,
                       "valid_prefix_embedding_max_abs": emb_grad[0,:future].abs().max().item(),
                       "valid_prefix_position_max_abs": pos_grad[:future].abs().max().item()}},
        "padding": {"additional_right_pad_count": extra, "extension_comparison": padding,
                    "new_padded_logits_nonzero_count": count_nonzero(yp[:,t:]),
                    "explicit_vs_inferred_mask": explicit_implicit, "single_example_vs_batch": batch_independent,
                    "gradient_nonzero_counts": padding_grad},
        "initial_nll": {"nats_per_valid_token": nll.item(), "uniform_reference": math.log(v),
                        "supervised_positions": int(valid.sum()), "ignore_index": IGNORE_INDEX,
                        "manual_logsumexp_comparison": loss_check,
                        "note": "Untrained initialization sanity check on first train batch; not performance."},
        "gradients_no_optimizer": summaries,
        "raw_memory": {"parameters_bytes": sum(p.numel()*p.element_size() for p in params.values()),
                       "logits": payload(y), "one_hidden_state": payload(traces["token_embedding"]),
                       "note": "Raw FP32 tensor payloads, not peak memory or total training memory."},
    }
    provenance = {"artifact_sha256": dict(data.hashes), "data_contract_sha256": CONTRACT_SHA256,
                  "split_used_for_probe": "train", "optimizer": None, "optimizer_steps": 0,
                  "checkpoint": None, "generation": None,
                  "validation_and_test_policy": "Structural verification only; not encoded or evaluated in CH10."}
    print(f"PASS frozen batch: {list(ids.shape)} -> {list(y.shape)}; {int(valid.sum())} valid + {int((~valid).sum())} PAD")
    print(f"PASS trainable parameter count: {count}; state unchanged after gradient probe")
    print(f"PASS causal prefix error={earlier:.9g}; future change={changed_now:.9g}; cross-example error={other:.9g}")
    print(f"PASS initial NLL={nll.item():.9g}; uniform reference={math.log(v):.9g}; no optimizer")
    print(f"PASS FP32 independent functional parity logits max error={real_reference['max_abs_error']:.9g}")
    return report, provenance


def run(output_dir: Path) -> dict:
    raw = CONFIG.read_bytes()
    require(sha256(raw).hexdigest() == CONFIG_SHA256, "CH10 fixed configuration SHA-256 mismatch")
    cfg = json.loads(raw)
    torch.set_num_threads(cfg["torch_threads"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    synthetic = tiny_reference(cfg)
    train, data = train_probe(cfg)
    report = {"format": "arabic_llm.ch10_report", "version": 1, "chapter": "CH10", "status": "PASS",
              "environment": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                              "device": "cpu", "torch_threads": torch.get_num_threads(),
                              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
              "config_sha256": CONFIG_SHA256, "config": cfg,
              "tiny_fp64_reference": synthetic, "frozen_train_probe": train, "data_contract": data,
              "limitations": [
                  "Complete classical decoder at random initialization, not a trained model.",
                  "CPU FP32/FP64 numerical probes only; no CUDA performance claims.",
                  "Exact fixed-shape causal/batch checks cover the tested mutation only; truncation uses tolerances.",
                  "Raw memory payloads are not peak memory or training memory.",
                  "No fitting, optimizer step, checkpoint, generation, or validation/test quality evaluation."
              ]}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ch10_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                          sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    print("PASS CH10 classical decoder experiment; report written")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    run(parser.parse_args().output_dir)
