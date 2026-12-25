"""The frozen CH11 Transformer experiment: training on Train, evaluating Val, and saving the weights."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch

from arabic_llm.bigram_training import unigram_log_probs, evaluate_unigram
from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM
from arabic_llm.classical_training import evaluate_classical, train_classical_epoch
from arabic_llm.classical_checkpoint import save_classical_checkpoint, load_classical_checkpoint
from arabic_llm.classical_generation import generate_ids
from arabic_llm.data_contract import CONTRACT_SHA256, load_frozen_data
from arabic_llm.tensor_batch import collate_content_ids

CONFIG = ROOT / "configs/training/ch11_classical.json"
CONFIG_SHA256 = "341152a8746330e7e0925f43c66d091b7764b5e640a6f991b2f827c147a3c0b2"


def make_batches(encoded, *, vocab_size, batch_size, max_context, seed=None):
    """Each document appears once per epoch; no joining of documents and no dropping of the last batch."""
    order = list(range(len(encoded)))
    if seed is not None:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        yield collate_content_ids(
            [encoded[i] for i in order[start:start + batch_size]],
            vocab_size=vocab_size, max_context=max_context, device="cpu",
        )


def uniform_metrics(batches, v):
    count = correct = 0
    for b in batches:
        target = b.labels[b.valid_mask]
        count += target.numel()
        correct += int((target == 0).sum().item())  # argmax picks ID 0 on a tie.
    if count <= 0:
        raise ValueError("uniform baseline requires targets")
    return {"mean_nll": math.log(v), "nll_sum": count*math.log(v),
            "perplexity": float(v), "target_tokens": count,
            "top1_accuracy": correct/count}


def run(output_dir: Path):
    raw = CONFIG.read_bytes()
    if sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("experiment configuration changed; declare a new experiment")
    cfg = json.loads(raw)
    if cfg["data_contract_sha256"] != CONTRACT_SHA256:
        raise ValueError("frozen data contract mismatch")
    ch10_raw = (ROOT / "configs/model/ch10_classical.json").read_bytes()
    if sha256(ch10_raw).hexdigest() != cfg["ch10_model_config_sha256"]:
        raise ValueError("frozen CH10 model configuration mismatch")
    torch.set_num_threads(cfg["torch_threads"])
    torch.use_deterministic_algorithms(True)
    data = load_frozen_data(ROOT)
    tok = data.tokenizer
    config = ClassicalConfig(**cfg["model"])
    v = config.vocab_size
    if tok.vocab_size != v or data.hashes["artifacts/tokenizer_ch02.json"] != cfg["tokenizer_sha256"]:
        raise ValueError("experiment tokenizer mismatch")

    # the Loader checks that all the splits are sound; we do not tokenize or measure Test.
    train = [tok.encode(doc.text) for doc in data.splits["train"]]
    val = [tok.encode(doc.text) for doc in data.splits["val"]]
    train_targets = sum(len(x)+1 for x in train)
    val_targets = sum(len(x)+1 for x in val)
    if (len(train), len(val), train_targets, val_targets) != (
        cfg["train_documents"], cfg["val_documents"], cfg["train_targets_per_epoch"], cfg["val_targets"]
    ):
        raise ValueError("unexpected CH04 document or target counts")
    opts = dict(vocab_size=v, batch_size=cfg["batch_size"], max_context=config.max_context)

    def batches(split, seed=None):
        if split not in ("train", "val") or (split == "val" and seed is not None):
            raise ValueError("CH11 only permits train and ordered validation")
        return make_batches(train if split == "train" else val, seed=seed, **opts)

    model = ClassicalDecoderLM(config, seed=cfg["seed"], device="cpu", dtype=torch.float32)
    count_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count_params != config.expected_parameter_count or count_params != 206080:
        raise RuntimeError("classical decoder parameter budget mismatch")
    initial_weights = {name: p.detach().clone() for name,p in model.named_parameters()}
    unigram = unigram_log_probs(batches("train"), v, alpha=1.0)
    baselines = {}
    for split in ("train", "val"):
        baselines["uniform_" + split] = uniform_metrics(batches(split), v)
        baselines["unigram_" + split] = evaluate_unigram(unigram, batches(split))
    old = json.loads((ROOT / "artifacts/ch05/ch05_report.json").read_text(encoding="utf-8"))
    if (old["config"]["tokenizer_sha256"] != cfg["tokenizer_sha256"]
            or old["config"]["data_contract_sha256"] != cfg["data_contract_sha256"]
            or old["train_target_tokens_per_epoch"] != train_targets
            or old["val_target_tokens"] != val_targets):
        raise ValueError("historical baseline data mismatch")
    bigram = {"chapter": "CH05", "parameters": old["parameters"],
              "config_sha256": old["config_sha256"],
              "optimizer_steps": old["optimizer_steps"],
              "train_target_exposures": old["train_target_exposures"],
              "final_evaluation": old["evaluations"][-1],
              "caveat": "Historical baseline with a different architecture, parameter count, learning rate, and number of training steps/exposures; not a controlled comparison."}

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]),
        eps=cfg["eps"], weight_decay=cfg["weight_decay"], foreach=False, fused=False,
    )
    history = [{"epoch": 0, "train_eval": evaluate_classical(model,batches("train")),
                "val_eval": evaluate_classical(model,batches("val"))}]
    print(f"epoch=00 train_nll={history[0]['train_eval']['mean_nll']:.6f} "
          f"val_nll={history[0]['val_eval']['mean_nll']:.6f}", flush=True)
    online = []
    steps_per_epoch = math.ceil(len(train)/cfg["batch_size"])
    for epoch in range(1, cfg["epochs"] + 1):
        stats = train_classical_epoch(
            model, batches("train", cfg["seed"] + epoch), optimizer,
            gradient_clip=cfg["gradient_clip"],
        )
        if stats["target_tokens"] != train_targets or stats["optimizer_steps"] != steps_per_epoch:
            raise RuntimeError("train epoch coverage or optimizer step mismatch")
        online.append({"epoch": epoch, **stats})
        if epoch in cfg["eval_epochs"]:
            item = {"epoch": epoch, "train_eval": evaluate_classical(model,batches("train")),
                    "val_eval": evaluate_classical(model,batches("val"))}
            history.append(item)
            print(f"epoch={epoch:02d} train_nll={item['train_eval']['mean_nll']:.6f} "
                  f"val_nll={item['val_eval']['mean_nll']:.6f} clip_steps={stats['clipped_steps']}", flush=True)

    final = history[-1]
    if final["epoch"] != cfg["epochs"] or [e["epoch"] for e in history] != cfg["eval_epochs"]:
        raise RuntimeError("missing fixed evaluation epoch")
    if not final["train_eval"]["mean_nll"] < history[0]["train_eval"]["mean_nll"]:
        raise RuntimeError("training loss did not decrease from initialization")
    steps = sum(item["optimizer_steps"] for item in online)
    exposures = sum(item["target_tokens"] for item in online)
    if (steps, exposures) != (steps_per_epoch*cfg["epochs"], train_targets*cfg["epochs"]):
        raise RuntimeError("experiment coverage differs")

    # check that the update really happened, and detail the parameter change.
    changes = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            delta = p.detach().double() - initial_weights[name].double()
            if not torch.isfinite(p).all().item():
                raise RuntimeError("nonfinite final parameter")
            changes[name] = {"changed_elements": int(torch.count_nonzero(delta).item()),
                             "elements": p.numel(), "max_abs_change": float(delta.abs().max().item())}
    changed_elements = sum(c["changed_elements"] for c in changes.values())
    if changed_elements == 0:
        raise RuntimeError("no model parameter was updated")

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = save_classical_checkpoint(model,output_dir,tokenizer_sha256=cfg["tokenizer_sha256"],
        training_config_sha256=CONFIG_SHA256, epoch=cfg["epochs"], optimizer_steps=steps)
    restored, metadata = load_classical_checkpoint(output_dir,
        expected_tokenizer_sha256=cfg["tokenizer_sha256"], expected_training_config_sha256=CONFIG_SHA256)
    if metadata != checkpoint or restored.config != config:
        raise RuntimeError("checkpoint metadata differs")
    with torch.no_grad():
        original = model.state_dict()
        reloaded = restored.state_dict()
        if original.keys() != reloaded.keys() or not all(torch.equal(original[k], reloaded[k]) for k in original):
            raise RuntimeError("checkpoint reload of parameters differs")
        probe = next(batches("val"))
        lhs = model(probe.input_ids, valid_mask=probe.valid_mask)
        rhs = restored(probe.input_ids, valid_mask=probe.valid_mask)
        if not torch.equal(lhs, rhs):
            raise RuntimeError("checkpoint reload logits differ")
    if evaluate_classical(restored, batches("val")) != final["val_eval"]:
        raise RuntimeError("checkpoint evaluation differs")

    # a generation test with fixed inputs; it does not count as an independent language evaluation.
    samples = []
    gen = cfg["generation"]
    for i, text in enumerate(gen["prompts"]):
        prompt = [tok.BOS_ID, *tok.encode(text)]
        for mode in gen["modes"]:
            args = dict(max_new_tokens=gen["max_new_tokens"], temperature=gen["temperature"],
                        top_k=gen["top_k"], seed=gen["seed"]+i, greedy=(mode=="greedy"),
                        bos_id=tok.BOS_ID, eos_id=tok.EOS_ID)
            ids = generate_ids(restored, prompt, **args)
            if ids != generate_ids(model, prompt, **args):
                raise RuntimeError("checkpoint generation differs")
            generated = ids[len(prompt):]
            try:
                decoded = tok.decode(ids, errors="strict")
                strict_ok = True
            except UnicodeDecodeError:
                decoded = tok.decode(ids, errors="replace")
                strict_ok = False
            samples.append({"prompt": text,"mode": mode,"prompt_ids": prompt,
                            "generated_ids": generated,"full_ids": ids,"generation_seed": args["seed"],
                            "strict_utf8_decode_success": strict_ok,"display_text": decoded,
                            "eos_reached": bool(generated and generated[-1] == tok.EOS_ID),
                            "context_limit_reached": len(ids)==config.max_context})

    # the CSV log: the Train and Val evaluation, independent of the mean batch loss before the update.
    fields = ["epoch","train_nll","val_nll","train_perplexity","val_perplexity",
              "train_accuracy","val_accuracy","online_train_nll","optimizer_steps",
              "target_exposures","gradient_norm_mean","gradient_norm_max","clipped_steps"]
    with (output_dir/"history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        for h in history:
            ep = h["epoch"]
            tr,va = h["train_eval"],h["val_eval"]
            item = {"epoch":ep,"train_nll":tr["mean_nll"],"val_nll":va["mean_nll"],
                    "train_perplexity":tr["perplexity"],"val_perplexity":va["perplexity"],
                    "train_accuracy":tr["top1_accuracy"],"val_accuracy":va["top1_accuracy"]}
            if ep:
                st = online[ep-1]
                item.update(online_train_nll=st["mean_nll"], optimizer_steps=st["optimizer_steps"],
                    target_exposures=st["target_tokens"],gradient_norm_mean=st["gradient_norm_mean"],
                    gradient_norm_max=st["gradient_norm_max"],clipped_steps=st["clipped_steps"])
            writer.writerow(item)

    report = {
        "format": "arabic_llm.ch11_report", "version": 1, "status": "PASS",
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "device": "cpu",
            "dtype": "float32", "torch_threads": cfg["torch_threads"], "deterministic_algorithms": True},
        "config_sha256": CONFIG_SHA256, "config": cfg, "artifact_sha256": dict(data.hashes),
        "parameters": count_params,"weight_bytes": count_params*4,
        "train_documents": len(train), "val_documents": len(val),
        "train_target_tokens_per_epoch": train_targets, "val_target_tokens": val_targets,
        "train_target_exposures": exposures, "optimizer_steps": steps,
        "baselines": baselines, "historical_bigram": bigram,
        "epoch_online_training": online,"evaluations": history,
        "parameter_changes": {"changed_elements": changed_elements,
            "all_parameters_finite": True, "by_parameter": changes},
        "checkpoint": checkpoint, "checkpoint_weight_and_logits_bit_exact": True,
        "checkpoint_val_metrics_equal": True, "checkpoint_generation_equal": True,
        "generation_samples": samples,
        "test_policy": cfg["test_policy"],
        "limitations": [
            "Educational corpus, small and authored; no claims of general intelligence or broad language competence.",
            "Train and validation inspected at fixed epochs; test not encoded or scored.",
            "Fixed final epoch selected in advance; no hyperparameter search or best checkpoint selection.",
            "Historical CH05 Bigram comparison is descriptive, not exposure-/parameter-matched.",
            "Generation forbids PAD and BOS; full vocabulary denominator used in evaluation.",
            "Checkpoint contains inference weights and metadata only, not AdamW or RNG state; exact training resume not supported.",
            "FP32 CPU only; no GPU/AMP benchmark or deployment-quality claims.",
        ],
    }
    (output_dir/"ch11_report.json").write_text(
        json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS: exact weights/logits/validation/generation reload; train-only updates",flush=True)
    print("weights SHA-256:",checkpoint["weights_sha256"],flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"artifacts/ch11")
    run(parser.parse_args().output_dir)
