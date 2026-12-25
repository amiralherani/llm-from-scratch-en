"""A cumulative sanity check: real data, the CH03 embedding, and the CH04 design budgets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch import nn

from arabic_llm.data_contract import load_frozen_data, split_stats, iter_document_batches
from arabic_llm.embedding import TokenEmbedding
from arabic_llm.model_config import load_model_config
from arabic_llm.model_budget import (
    parameter_counts, fp32_static_bytes, tensor_memory_budget,
    forward_matmul_flops, token_budget_heuristic,
)
from arabic_llm.tensor_batch import validate_batch


def inventory_count(cfg) -> int:
    """An independent shape inventory using meta parameters; it is not a Transformer and not a forward."""
    d, v, f, k = cfg.d_model, cfg.vocab_size, cfg.ffn_hidden_dim, cfg.n_kv_heads * cfg.head_dim
    params = nn.ParameterList([nn.Parameter(torch.empty((v, d), device="meta"))])
    if not cfg.tie_embeddings:
        params.append(nn.Parameter(torch.empty((v, d), device="meta")))
    for _ in range(cfg.n_layers):
        # the Q,K,V,O weights, then gate,up,down and the two normalization parameters.
        for shape in [(d, d), (k, d), (k, d), (d, d),
                      (f, d), (f, d), (d, f), (d,), (d,)]:
            params.append(nn.Parameter(torch.empty(shape, device="meta")))
    params.append(nn.Parameter(torch.empty((d,), device="meta")))
    return sum(p.numel() for p in params.parameters())


def run(output_dir: Path) -> dict:
    data = load_frozen_data(ROOT)
    tokenizer_path = ROOT / "artifacts/tokenizer_ch02.json"
    profiles = {}
    for name in ("tiny_frozen", "reference_frozen", "reference_planned"):
        cfg_path = ROOT / "configs/model" / f"{name}.json"
        cfg = load_model_config(cfg_path, tokenizer_path=None if name == "reference_planned" else tokenizer_path)
        p = parameter_counts(cfg)
        counted = inventory_count(cfg)
        if p["total"] != counted:
            raise RuntimeError("analytic versus PyTorch shape inventory mismatch")
        opts = dict(batch_size=1, sequence_length=cfg.context_length)
        profiles[name] = {
            "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
            "config": cfg.to_dict(),
            "parameters": p,
            "meta_inventory_numel": counted,
            "fp32_static_bytes": fp32_static_bytes(cfg),
            "tensor_memory": tensor_memory_budget(cfg, **opts),
            "dense_forward_matmul_flops": forward_matmul_flops(cfg, **opts),
            "ideal_triangular_forward_matmul_flops": forward_matmul_flops(cfg, attention_mode="triangular", **opts),
            "illustrative_tokens_at_20_per_parameter": token_budget_heuristic(cfg),
        }
    cfg = load_model_config(ROOT / "configs/model/tiny_frozen.json", tokenizer_path=tokenizer_path)
    stats = {}
    for name, docs in data.splits.items():
        s = split_stats(data.tokenizer, docs, context_length=cfg.context_length)
        count = padded = n_batches = 0
        for batch in iter_document_batches(data.tokenizer, docs, batch_size=4, max_context=cfg.context_length):
            validate_batch(batch, max_context=cfg.context_length)
            n_batches += 1
            count += int(batch.valid_mask.sum().item())
            padded += batch.valid_mask.numel() - int(batch.valid_mask.sum().item())
        if s["over_context_ids"] or count != s["target_tokens"]:
            raise RuntimeError("data contract mismatch")
        stats[name] = {**s, "batches": n_batches, "validated_targets": count, "padded_slots": padded}
    batch = next(iter_document_batches(data.tokenizer, data.splits["train"], batch_size=4, max_context=cfg.context_length))
    embedding = TokenEmbedding(cfg.vocab_size, cfg.d_model, pad_id=data.tokenizer.PAD_ID)
    out = embedding(batch.input_ids)
    expected = (*batch.input_ids.shape, cfg.d_model)
    if out.shape != expected or not torch.isfinite(out).all().item():
        raise RuntimeError("embedding shape/finite mismatch")
    if embedding.weight.numel() != profiles["tiny_frozen"]["parameters"]["embedding"]:
        raise RuntimeError("embedding parameter count mismatch")
    report = {
        "format": "arabic_llm.ch04_report",
        "version": 1,
        "status": "PASS",
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "device": "cpu"},
        "artifact_sha256": dict(data.hashes),
        "profiles": profiles,
        "data_split_stats": stats,
        "batch_size": 4,
        "actual_train_embedding": {
            "input_shape": list(batch.input_ids.shape),
            "output_shape": list(out.shape),
            "weight_shape": list(embedding.weight.shape),
            "trainable_parameters": embedding.weight.numel(),
            "all_finite": True,
        },
        "limitations": [
            "No Transformer, language modelling training, GPU benchmark or weight checkpoint.",
            "Parameter counts describe planned architecture; meta inventory validates shapes, not execution.",
            "Static byte counts are not peak RAM/VRAM; FLOPs count matmuls only and are not timings.",
            "Reference planned vocabulary 8192 is not trained; actual frozen vocabulary is 768.",
            "Test access checks data integrity and lengths only, not quality or hyperparameter selection.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ch04_report.json").write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("PASS: frozen data, profiles, analytical budgets, meta shape inventory, real CH03 embedding")
    for name, info in profiles.items():
        print(f"{name}: {info['parameters']['total']:,} parameters (design)")
    for name, s in stats.items():
        print(f"{name}: {s['documents']} docs, {s['target_tokens']} targets, {s['batches']} batches")
    print(f"actual embedding shape: {list(out.shape)}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    run(parser.parse_args().output_dir)
