"""The CH03 experiment: a real batch from the train data, a learnable embedding, and a gradient proof."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.nn import functional as F

from arabic_llm.corpus import read_corpus
from arabic_llm.tensor_batch import (CH02_TOKENIZER_SHA256, CH02_VOCAB_SIZE,
                                    load_frozen_tokenizer, make_next_token_batch, validate_batch)
from arabic_llm.embedding import TokenEmbedding

CONFIG = ROOT / "configs/tensor/ch03.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    # a fixed little-endian FP32 sequence; we do not use pickle or call it a checkpoint.
    values = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous().flatten().tolist()
    return hashlib.sha256(struct.pack("<" + "f" * len(values), *values)).hexdigest()


def run(output_dir: Path) -> dict:
    p = json.loads(CONFIG.read_text(encoding="utf-8"))
    if (p["tokenizer_sha256"] != CH02_TOKENIZER_SHA256 or
            p["actual_vocab_size"] != CH02_VOCAB_SIZE):
        raise ValueError("CH03 requires the frozen CH02 tokenizer identity")
    tok_path = ROOT / p["tokenizer_file"]
    tok = load_frozen_tokenizer(tok_path, expected_sha256=p["tokenizer_sha256"],
                                expected_vocab_size=p["actual_vocab_size"])
    V = tok.vocab_size
    d = p["embedding_dim"]
    # we do not read val or test; the neural example is just a mechanical test on training inputs.
    train_path = ROOT / "data/ch02/prepared/train.jsonl"
    manifest = json.loads((ROOT / "data/ch02/prepared/manifest.json").read_text(encoding="utf-8"))
    if (sha256_file(train_path) != p["train_split_sha256"] or
            manifest["splits"]["train"]["sha256"] != p["train_split_sha256"]):
        raise ValueError("frozen CH02 train data hash mismatch")
    records = read_corpus(train_path)
    selected_docs = [min((x for x in records if x.language == lang), key=lambda x: x.id)
                     for lang in ("ar", "en")]
    batch = make_next_token_batch(tok, [x.text for x in selected_docs],
                                  max_context=p["max_context"], device="cpu")
    validate_batch(batch, max_context=p["max_context"])
    B, T = batch.input_ids.shape
    assert batch.labels.shape == (B, T)
    assert batch.valid_mask.shape == (B, T)
    valid_count = int(batch.valid_mask.sum().item())
    padded_count = B*T - valid_count

    embed = TokenEmbedding(V, d, pad_id=tok.PAD_ID, seed=p["seed"], init_std=p["init_std"],
                           dtype=torch.float32, device="cpu")
    E = embed.weight
    initial_sha = tensor_sha256(E)
    output = embed(batch.input_ids)
    assert output.shape == (B, T, d) and torch.isfinite(output).all()
    assert torch.count_nonzero(output[~batch.valid_mask]).item() == 0
    with torch.no_grad():
        # a small test only; we do not build a one-hot for every batch in the model.
        small = batch.input_ids[:, :4]
        one_hot = F.one_hot(small, num_classes=V).to(E.dtype)
        reference = one_hot @ E
        err_onehot = float((embed(small) - reference).abs().max().item())
        assert err_onehot == 0.0

    # the gradient check: two occurrences of the first ID, one of the second, and PAD gets no gradient.
    # we pick two different IDs from the text's content, not numbers made outside the vocabulary.
    content = [token for token in tok.encode(selected_docs[0].text) if token not in tok.SPECIAL_IDS]
    id_a = content[0]
    id_b = next(i for i in content[1:] if i != id_a)
    repeated = torch.tensor([[id_a, id_a, tok.PAD_ID, id_b]], dtype=torch.long)
    embed.zero_grad(set_to_none=True)
    embed(repeated).sum().backward()
    grad = embed.weight.grad
    assert grad is not None
    expected = torch.zeros_like(grad)
    expected[id_a] = 2.0
    expected[id_b] = 1.0
    assert torch.equal(grad, expected)
    grad_pad = float(grad[tok.PAD_ID].abs().max().item())
    embed.zero_grad(set_to_none=True)

    # a teaching experiment in learning that is not about language: a synthetic mathematical target for each row that appeared in the train inputs.
    active_ids = torch.unique(batch.input_ids[batch.valid_mask], sorted=True)
    assert active_ids.ndim == 1
    columns = torch.arange(d, dtype=torch.long)
    target = ((active_ids[:, None] + 3 * columns[None, :]) % 23).to(torch.float32) / 11.0 - 1.0

    def objective() -> torch.Tensor:
        difference = embed(active_ids) - target
        return 0.5 * difference.square().sum(dim=-1).mean()

    initial_loss = float(objective().item())
    optimizer = torch.optim.SGD(embed.parameters(), lr=p["probe"]["learning_rate"])
    loss_history = [{"step": 0, "loss": initial_loss}]
    for k in range(1, p["probe"]["steps"] + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        assert torch.isfinite(loss)
        loss.backward()
        assert embed.weight.grad is not None and torch.isfinite(embed.weight.grad).all()
        optimizer.step()
        embed.zero_pad_row_()
        after = float(objective().item())
        assert after <= loss_history[-1]["loss"] + 1e-6
        loss_history.append({"step": k, "loss": after})
    final_loss = loss_history[-1]["loss"]
    assert final_loss < initial_loss
    assert torch.count_nonzero(embed.weight[tok.PAD_ID]).item() == 0
    final_sha = tensor_sha256(embed.weight)
    assert final_sha != initial_sha

    # we compute the memory from the sizes; it is not a measurement of peak RSS/VRAM.
    parameter_count = sum(x.numel() for x in embed.parameters())
    assert parameter_count == V*d
    report = {
        "schema_version": 1, "chapter": "CH03",
        "backend": {"torch_version": str(torch.__version__), "python": sys.version.split()[0],
                    "device_used": "cpu", "cuda_available": torch.cuda.is_available()},
        "tokenizer": {"vocab_size": V, "sha256": sha256_file(tok_path),
                      "pad_id": tok.PAD_ID, "bos_id": tok.BOS_ID, "eos_id": tok.EOS_ID},
        "config_sha256": sha256_file(CONFIG),
        "data": {"source_split": "train", "source_sha256": sha256_file(train_path),
                 "documents": [{"id": x.id, "language": x.language, "content_tokens": len(tok.encode(x.text))}
                               for x in selected_docs]},
        "batch": {"input_shape": list(batch.input_ids.shape), "labels_shape": list(batch.labels.shape),
                  "mask_shape": list(batch.valid_mask.shape), "lengths": batch.lengths.tolist(),
                  "id_dtype": str(batch.input_ids.dtype), "label_dtype": str(batch.labels.dtype),
                  "mask_dtype": str(batch.valid_mask.dtype), "valid_positions": valid_count,
                  "pad_positions": padded_count, "ignore_index": -100,
                  "embedding_shape": list(output.shape), "embedding_dtype": str(output.dtype)},
        "embedding": {"shape": list(E.shape), "parameters": parameter_count,
                      "weight_bytes": E.numel()*E.element_size(),
                      "grad_bytes_if_materialized": E.numel()*E.element_size(),
                      "batch_output_bytes": output.numel()*output.element_size(),
                      "one_hot_lookup_max_abs_error": err_onehot,
                      "gradient_check": {"id_a": id_a, "id_b": id_b,
                                         "expected_per_dimension_a": 2.0, "expected_per_dimension_b": 1.0,
                                         "pad_abs_max": grad_pad, "exact": True}},
        "synthetic_embedding_probe": {"objective": p["probe"]["training_objective"], "active_unique_input_ids": active_ids.numel(),
                    "optimizer": "SGD", "learning_rate": p["probe"]["learning_rate"], "steps": p["probe"]["steps"],
                    "initial_loss": initial_loss, "final_loss": final_loss,
                    "weight_sha256_initial_fp32_le": initial_sha, "weight_sha256_final_fp32_le": final_sha,
                    "loss_history": loss_history,
                    "scope": "synthetic regression only; not LM training, no next-token loss, no semantic embedding or quality claim"},
        "implementation_sha256": {name: sha256_file(ROOT / relative) for name, relative in {
            "tensor_batch.py": "src/arabic_llm/tensor_batch.py", "embedding.py": "src/arabic_llm/embedding.py",
            "run_ch03.py": "scripts/run_ch03.py"}.items()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / "ch03_report.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    # a fixed number of threads for the test; run it in a separate CLI process.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = run(args.output_dir)
    b, e, p = report["batch"], report["embedding"], report["synthetic_embedding_probe"]
    print(f"PyTorch {report['backend']['torch_version']}; CPU (CUDA available={report['backend']['cuda_available']})")
    print(f"V={report['tokenizer']['vocab_size']} d={e['shape'][1]} E={e['shape']} params={e['parameters']}")
    print(f"input={b['input_shape']}; labels={b['labels_shape']}; mask={b['mask_shape']}; embedding={b['embedding_shape']}")
    print(f"lengths={b['lengths']}; valid={b['valid_positions']}; pad={b['pad_positions']}")
    print(f"one_hot_max_abs_error={e['one_hot_lookup_max_abs_error']}; repeated_id_gradient=PASS; pad_gradient={e['gradient_check']['pad_abs_max']}")
    print(f"Synthetic probe unique IDs={p['active_unique_input_ids']}; loss {p['initial_loss']:.8f} -> {p['final_loss']:.8f} after {p['steps']} SGD steps")
    print("PASS — shape, exact lookup, gradient accumulation, padding and synthetic learning (not LM training)")


if __name__ == "__main__":
    main()
