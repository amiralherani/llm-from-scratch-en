"""Fixed CH05 Bigram experiment: train and validation only; no test metrics."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from arabic_llm.bigram import BigramLM, generate_ids
from arabic_llm.bigram_checkpoint import save_bigram_checkpoint, load_bigram_checkpoint
from arabic_llm.bigram_training import (
    evaluate_bigram, train_bigram_epoch, unigram_log_probs, evaluate_unigram,
)
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from arabic_llm.tensor_batch import collate_content_ids

CONFIG = ROOT / "configs/training/ch05_bigram.json"
CONFIG_SHA256 = "29488c9b6b1a7bef72e4752cfe26298a17fe9301a8c6bc99c3c29e8ef4d5c1db"


def make_batches(encoded: list[list[int]], *, vocab_size: int, batch_size: int,
                 max_context: int, seed: int | None = None):
    """Ordered or shuffled without replacement; never bridge documents."""
    order = list(range(len(encoded)))
    if seed is not None:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        yield collate_content_ids(
            [encoded[i] for i in order[start:start + batch_size]],
            vocab_size=vocab_size, max_context=max_context, device="cpu",
        )


def run(output_dir: Path) -> dict:
    cfg_raw = CONFIG.read_bytes()
    if sha256(cfg_raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("experiment configuration changed; declare a new experiment")
    cfg = json.loads(cfg_raw)
    if cfg["data_contract_sha256"] != CONTRACT_SHA256:
        raise ValueError("frozen data contract mismatch")
    # CPU only; explicit thread count and deterministic operations for reproduction.
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)
    data = load_frozen_data(ROOT)
    tok = data.tokenizer
    v = cfg["vocab_size"]
    if tok.vocab_size != v or data.hashes["artifacts/tokenizer_ch02.json"] != cfg["tokenizer_sha256"]:
        raise ValueError("experiment tokenizer mismatch")

    # The CH04 loader verifies integrity across all splits. Only train and val
    # are encoded here. The test split is not used for loss, fit or selection.
    train = [tok.encode(doc.text) for doc in data.splits["train"]]
    val = [tok.encode(doc.text) for doc in data.splits["val"]]
    if sum(map(lambda x: len(x)+1, train)) != 11522 or sum(map(lambda x: len(x)+1, val)) != 1452:
        raise ValueError("unexpected CH04 target counts")
    opts = dict(vocab_size=v, batch_size=cfg["batch_size"], max_context=cfg["max_context"])

    def batches(split: str, seed: int | None = None):
        if split not in ("train", "val"):
            raise ValueError("CH05 permits train and validation only")
        if split == "val" and seed is not None:
            raise ValueError("validation order is fixed")
        return make_batches(train if split == "train" else val, seed=seed, **opts)

    model = BigramLM(v)
    count_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count_params != v * v:
        raise RuntimeError("Bigram parameter count mismatch")

    # Laplace-smoothed target counts from TRAIN only, not learned transitions.
    unigram = unigram_log_probs(batches("train"), v, alpha=cfg["unigram_alpha"])
    baselines = {
        "uniform_train": evaluate_bigram(model, batches("train")),
        "uniform_val": evaluate_bigram(model, batches("val")),
        "unigram_train": evaluate_unigram(unigram, batches("train")),
        "unigram_val": evaluate_unigram(unigram, batches("val")),
    }
    for split in ("train", "val"):
        if abs(baselines["uniform_" + split]["mean_nll"] - math.log(v)) > 1e-5:
            raise RuntimeError("uniform baseline differs from ln(V)")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]),
        eps=cfg["eps"], weight_decay=cfg["weight_decay"], foreach=False, fused=False,
    )
    history = [{
        "epoch": 0, "train_eval": baselines["uniform_train"],
        "val_eval": baselines["uniform_val"],
    }]
    online = []
    for epoch in range(1, cfg["epochs"] + 1):
        stats = train_bigram_epoch(
            model, batches("train", cfg["seed"] + epoch), optimizer,
            gradient_clip=cfg["gradient_clip"],
        )
        if stats["target_tokens"] != 11522 or stats["optimizer_steps"] != 15:
            raise RuntimeError("train epoch coverage or optimizer step mismatch")
        online.append({"epoch": epoch, **stats})
        if epoch in cfg["eval_epochs"]:
            record = {
                "epoch": epoch,
                "train_eval": evaluate_bigram(model, batches("train")),
                "val_eval": evaluate_bigram(model, batches("val")),
            }
            history.append(record)
            print(f"epoch={epoch:02d} train_nll={record['train_eval']['mean_nll']:.6f} "
                  f"val_nll={record['val_eval']['mean_nll']:.6f}", flush=True)

    # No best-checkpoint selection: fixed last epoch was declared before training.
    final = history[-1]
    if final["epoch"] != cfg["epochs"]:
        raise RuntimeError("missing final evaluation")
    if not final["train_eval"]["mean_nll"] < baselines["uniform_train"]["mean_nll"]:
        raise RuntimeError("training loss failed to improve from uniform")
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "tokenizer_sha256": cfg["tokenizer_sha256"],
        "experiment_sha256": CONFIG_SHA256,
    }
    checkpoint = save_bigram_checkpoint(model, output_dir, **provenance)
    restored = load_bigram_checkpoint(output_dir, expected_vocab_size=v,
        expected_tokenizer_sha256=provenance["tokenizer_sha256"],
        expected_experiment_sha256=provenance["experiment_sha256"])
    probe = next(batches("val"))
    with torch.no_grad():
        if not torch.equal(model.weight, restored.weight) or not torch.equal(
                model(probe.input_ids), restored(probe.input_ids)):
            raise RuntimeError("checkpoint reload is not bit-exact")
    restored_val = evaluate_bigram(restored, batches("val"))
    if restored_val != final["val_eval"]:
        raise RuntimeError("checkpoint evaluation mismatch")

    # Fixed prompts and boundary policy. The same full V was used in language NLL.
    samples = []
    g = cfg["generation"]
    for i, text in enumerate(g["prompts"]):
        prompt = [tok.BOS_ID, *tok.encode(text)]
        args = dict(max_new_tokens=g["max_new_tokens"], temperature=g["temperature"],
                    seed=g["seed"] + i, forbidden_ids=(tok.PAD_ID, tok.BOS_ID),
                    eos_id=tok.EOS_ID)
        ids = generate_ids(restored, prompt, **args)
        before = generate_ids(model, prompt, **args)
        if before != ids:
            raise RuntimeError("checkpoint generation differs")
        generated = ids[len(prompt):]
        try:
            decoded = tok.decode(ids, errors="strict")
            strict_ok = True
        except UnicodeDecodeError:
            decoded = tok.decode(ids, errors="replace")
            strict_ok = False
        samples.append({
            "prompt": text, "prompt_ids": prompt, "generated_ids": generated,
            "full_ids": ids, "generation_seed": args["seed"],
            "eos_reached": bool(generated and generated[-1] == tok.EOS_ID),
            "strict_utf8_decode_success": strict_ok,
            "display_text": decoded,
        })

    report = {
        "format": "arabic_llm.ch05_report", "version": 1, "status": "PASS",
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "device": "cpu", "torch_threads": cfg["torch_threads"],
                        "deterministic_algorithms": True},
        "config_sha256": CONFIG_SHA256, "config": cfg,
        "artifact_sha256": dict(data.hashes),
        "parameters": count_params, "actual_weight_shape": list(model.weight.shape),
        "weight_bytes": count_params*4, "train_documents": len(train), "val_documents": len(val),
        "train_target_tokens_per_epoch": 11522, "val_target_tokens": 1452,
        "train_target_exposures": sum(e["target_tokens"] for e in online),
        "optimizer_steps": sum(e["optimizer_steps"] for e in online),
        "baselines": baselines, "epoch_online_training": online, "evaluations": history,
        "checkpoint": checkpoint, "checkpoint_weight_and_logits_bit_exact": True,
        "checkpoint_val_metrics_equal": True, "generation_samples": samples,
        "test_policy": "integrity and structural verification by CH04 loader only; no test encoding, metrics, optimization or selection in CH05",
        "limitations": [
            "Educational corpus, small and authored; not a general-purpose language model.",
            "Bigram conditions on current token only, not attention or long context.",
            "Fixed epochs, no hyperparameter search or best checkpoint selection.",
            "Generation filters PAD and BOS; evaluation uses full V denominator.",
            "Checkpoint contains weights, not optimizer state; not exact resume of training.",
            "CPU FP32 only; no GPU benchmark or model serving claims.",
        ],
    }
    (output_dir / "ch05_report.json").write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("PASS: final checkpoint exact reload, reproducible sampling (same environment), train-only updates")
    print("weights SHA-256:", checkpoint["weights_sha256"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/ch05")
    run(parser.parse_args().output_dir)
