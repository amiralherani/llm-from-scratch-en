"""The first language model, from Chapter 5, as written in the text.

    python bigram.py          # from the lab/chapters/ch05 folder: trains and prints the results
"""
import math
import random
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

LAB = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(LAB / f"chapters/ch0{i}") for i in (1, 2, 3)]
from mini_bpe import BOS, EOS, PAD, build_table, encode  # noqa: E402
from mini_batch import MERGES, make_batch  # noqa: E402
from mini_data import read_jsonl, remove_exact_duplicates, split_by_group  # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

V = 768
TABLE = build_table(MERGES)


class Bigram(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(V, V))

    def forward(self, x):
        return self.weight[x]          # [B, T] -> [B, T, V]


def nll(logits, y):
    """The sum of the loss over the real targets, and the number of these targets."""
    V = logits.shape[-1]
    total = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1),
                            ignore_index=-100, reduction="sum")
    return total, int((y != -100).sum())


def load_data():
    docs = read_jsonl(LAB / "project/data/ch02/corpus.jsonl")
    splits = split_by_group(remove_exact_duplicates(docs))
    return {name: [encode(d["text"], MERGES) for d in part]
            for name, part in splits.items()}


def batches(seqs, size=8, seed=None):
    order = list(range(len(seqs)))
    if seed is not None:
        random.Random(seed).shuffle(order)
    for i in range(0, len(order), size):
        yield make_batch([seqs[j] for j in order[i:i + size]])


@torch.no_grad()
def evaluate(model, seqs):
    total, count = 0.0, 0
    for x, y, _ in batches(seqs):
        s, n = nll(model(x), y)
        total, count = total + s.item(), count + n
    return total / count


def train(data, epochs=25, lr=0.06):
    """The Section 5.7 experiment. Returns the model and a record of (epoch, training loss, validation loss)."""
    torch.set_num_threads(1)
    model = Bigram(V)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    history = [(0, evaluate(model, data["train"]), evaluate(model, data["val"]))]
    for epoch in range(1, epochs + 1):
        for x, y, _ in batches(data["train"], seed=2026 + epoch):
            s, n = nll(model(x), y)
            opt.zero_grad()
            (s / n).backward()
            opt.step()
        history.append((epoch, evaluate(model, data["train"]),
                        evaluate(model, data["val"])))
    return model, history


def pairs_of(seqs):
    for s in seqs:
        full = [BOS] + s + [EOS]
        yield from zip(full[:-1], full[1:])


def count_table(seqs):
    C = torch.zeros(V, V)
    for a, b in pairs_of(seqs):
        C[a, b] += 1
    return C


def count_nll(C, seqs, alpha):
    P = (C + alpha) / (C + alpha).sum(dim=1, keepdim=True)
    ps = [P[a, b].item() for a, b in pairs_of(seqs)]
    return -sum(math.log(p) for p in ps) / len(ps)


def unigram_nll(train_seqs, seqs, alpha=1.0):
    uni = Counter(b for _, b in pairs_of(train_seqs))
    N = sum(uni.values())
    ps = [(uni[b] + alpha) / (N + alpha * V) for _, b in pairs_of(seqs)]
    return -sum(math.log(p) for p in ps) / len(ps)


def show(ids):
    data = b"".join(TABLE[i] for i in ids if i not in (PAD, BOS, EOS))
    return data.decode("utf-8", errors="replace")


@torch.no_grad()
def generate(model, ids, n_new, temperature=1.0, seed=2026):
    g = torch.Generator().manual_seed(seed)
    ids = list(ids)
    for _ in range(n_new):
        scores = model.weight[ids[-1]].double()
        scores[[PAD, BOS]] = -math.inf
        p = torch.softmax(scores / temperature, dim=0)
        nxt = torch.multinomial(p, 1, generator=g).item()
        ids.append(nxt)
        if nxt == EOS:
            break
    return ids


if __name__ == "__main__":
    data = load_data()
    model, history = train(data)
    for epoch, tr, va in history[::5]:
        print(f"{epoch:2d}  {tr:.3f}  {va:.3f}")
    prompt = [BOS] + encode(ar("al-dhaka' al-istina'i"), MERGES)
    print(show(generate(model, prompt, 24, temperature=0.8, seed=2027)))
