"""Attention from Chapter 7, as written in the text, with the "bag" experiment.

    python attention.py       # from the lab/chapters/ch07 folder
"""
import itertools
import math

import torch
import torch.nn.functional as F
from torch import nn
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json


def attention(q, k, v, key_mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if key_mask is not None:
        scores = scores.masked_fill(~key_mask[:, None, :], -math.inf)
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights


class SelfAttention(nn.Module):
    def __init__(self, d, d_k):
        super().__init__()
        self.W_q = nn.Linear(d, d_k, bias=False)
        self.W_k = nn.Linear(d, d_k, bias=False)
        self.W_v = nn.Linear(d, d_k, bias=False)

    def forward(self, x, key_mask=None):
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        return attention(q, k, v, key_mask)


# the Section 7.6 experiment: each example has three words of three kinds, and a question about one kind
CATS = {ar("lawn?"): [ar("ahmar"), ar("azraq"), "red", "blue"],
        ar("hayawan?"): [ar("qitt"), ar("hisan"), "cat", "horse"],
        ar("fakiha?"): [ar("tuffah"), ar("mawz"), "apple", "banana"]}
EN = {ar("lawn?"): "color?", ar("hayawan?"): "animal?", ar("fakiha?"): "fruit?"}
WORDS = [w for ws in CATS.values() for w in ws] + list(CATS) + list(EN.values())
ID = {w: i for i, w in enumerate(WORDS)}
ASK = {q: q for q in CATS} | {e: q for q, e in EN.items()}


def examples():
    """All possible examples: 64 word sets x 6 orders x 6 questions."""
    out = []
    for items in itertools.product(*CATS.values()):
        for order in itertools.permutations(items):
            for ask, cat in ASK.items():
                answer = next(w for w in order if w in CATS[cat])
                out.append(([ID[w] for w in order] + [ID[ask]], ID[answer]))
    return out


def split(data):
    """We hold out every example with both "azraq" and "horse": a combination training has not seen."""
    held = {ID[ar("azraq")], ID["horse"]}
    train = [(x, y) for x, y in data if not held <= set(x)]
    test = [(x, y) for x, y in data if held <= set(x)]
    return train, test


class BagModel(nn.Module):
    def __init__(self, V, d=16):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.attn = SelfAttention(d, d)
        self.out = nn.Linear(d, V, bias=False)

    def forward(self, x):
        mixed, weights = self.attn(self.emb(x))
        return self.out(mixed[:, -1]), weights[:, -1]


def tensors(pairs):
    return torch.tensor([x for x, _ in pairs]), torch.tensor([y for _, y in pairs])


def train_bag(steps=300, seed=2026):
    torch.manual_seed(seed)
    train, test = split(examples())
    X, Y = tensors(train)
    model = BagModel(len(WORDS))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(len(X), (64,), generator=g)
        logits, _ = model(X[i])
        loss = F.cross_entropy(logits, Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, train, test


@torch.no_grad()
def accuracy(model, pairs):
    X, Y = tensors(pairs)
    logits, _ = model(X)
    return (logits.argmax(dim=-1) == Y).float().mean().item()


if __name__ == "__main__":
    model, train, test = train_bag()
    print(len(train), len(test), accuracy(model, train), accuracy(model, test))
