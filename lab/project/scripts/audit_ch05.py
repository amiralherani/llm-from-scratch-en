"""Independent validation calculation on raw CH05 weights; no Bigram model/training calls."""
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from arabic_llm.corpus import read_corpus
from arabic_llm.tokenizer import ByteBPETokenizer


def main():
    torch.set_num_threads(1)
    base = ROOT / "artifacts/ch05"
    report = json.loads((base / "ch05_report.json").read_bytes())
    checkpoint = json.loads((base / "bigram_checkpoint.json").read_bytes())
    raw = (base / "bigram_weights.f32").read_bytes()
    v = 768
    assert len(raw) == 4*v*v
    assert sha256(raw).hexdigest() == checkpoint["weights_sha256"]
    tokenizer_path = ROOT / "artifacts/tokenizer_ch02.json"
    assert sha256(tokenizer_path.read_bytes()).hexdigest() == report["config"]["tokenizer_sha256"]
    tok = ByteBPETokenizer.load(tokenizer_path)
    assert tok.vocab_size == v
    # Explicit independent decoding; float64 logsumexp (not F.cross_entropy).
    W = torch.tensor(struct.unpack("<" + str(v*v) + "f", raw), dtype=torch.float64).view(v,v)
    assert torch.isfinite(W).all()
    logp = W - torch.logsumexp(W, dim=1, keepdim=True)
    argmax = W.argmax(dim=1)
    splits = {}
    for name in ("train","val"):
        path = ROOT / "data/ch02/prepared" / (name + ".jsonl")
        assert sha256(path.read_bytes()).hexdigest() == report["artifact_sha256"][f"data/ch02/prepared/{name}.jsonl"]
        docs = read_corpus(path)
        xs, ys = [], []
        for doc in docs:
            u = tok.encode(doc.text)
            xs.extend([tok.BOS_ID, *u])
            ys.extend([*u, tok.EOS_ID])
        splits[name] = (torch.tensor(xs), torch.tensor(ys))
    x_train,y_train = splits["train"]
    counts = torch.bincount(y_train, minlength=v).double() + 1.0
    unigram_logp = (counts / counts.sum()).log()
    expected_counts = {"train":11522, "val":1452}
    for name,(x,y) in splits.items():
        nll = float(-logp[x,y].mean().item())
        accuracy = float((argmax[x]==y).double().mean().item())
        unigram = float(-unigram_logp[y].mean().item())
        expected = report["evaluations"][-1][name+"_eval"]
        assert len(y) == expected_counts[name] == expected["target_tokens"]
        assert abs(nll-expected["mean_nll"]) < 1e-6
        assert abs(accuracy-expected["top1_accuracy"]) < 1e-12
        assert abs(unigram-report["baselines"]["unigram_"+name]["mean_nll"]) < 1e-10
        assert abs(math.log(v)-report["baselines"]["uniform_"+name]["mean_nll"]) < 1e-5
        print(f"PASS {name}: {len(y)} targets, NLL={nll:.12f}, PPL={math.exp(nll):.9f}, accuracy={accuracy:.10%}, unigram NLL={unigram:.12f}")
    for sample in report["generation_samples"]:
        seq = list(sample["prompt_ids"])
        rng = torch.Generator(device="cpu").manual_seed(sample["generation_seed"])
        for _ in range(report["config"]["generation"]["max_new_tokens"]):
            # Match the declared FP64 sampling semantics; independent implementation.
            logits = W[seq[-1]].clone()
            logits[tok.PAD_ID] = logits[tok.BOS_ID] = -torch.inf
            prob = torch.softmax((logits-logits.max()) / report["config"]["generation"]["temperature"], dim=-1)
            token = int(torch.multinomial(prob, 1, generator=rng).item())
            seq.append(token)
            if token == tok.EOS_ID:
                break
        assert seq == sample["full_ids"]
        try:
            decoded = tok.decode(seq, errors="strict")
            ok = True
        except UnicodeDecodeError:
            decoded = tok.decode(seq, errors="replace")
            ok = False
        assert decoded == sample["display_text"] and ok == sample["strict_utf8_decode_success"]
    print("PASS: all generation IDs reproduced; no test split opened by independent audit")


if __name__ == "__main__":
    main()
