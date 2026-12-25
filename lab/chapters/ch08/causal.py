"""Causal multi-head attention from Chapter 8, as written in the text, with its two experiments.

    python causal.py          # from the lab/chapters/ch08 folder
"""
import itertools
import math
import random

import torch
import torch.nn.functional as F
from torch import nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch07"))
from attention import SelfAttention  # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json


def causal_attention(q, k, v, key_mask=None):
    """q, k, v: [..., T, d_k]. key_mask: [B, T] or None."""
    T = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    allowed = torch.tril(torch.ones(T, T, dtype=torch.bool))
    if key_mask is not None:
        allowed = allowed & key_mask[:, None, :]
    scores = scores.masked_fill(~allowed, -math.inf)
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights


class CausalSelfAttention(SelfAttention):
    def forward(self, x, key_mask=None):
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        return causal_attention(q, k, v, key_mask)


class MultiHeadAttention(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)

    def split(self, z):
        B, T, d = z.shape
        z = z.view(B, T, self.n_heads, d // self.n_heads)
        return z.transpose(1, 2)               # [B, H, T, d_h]

    def forward(self, x, key_mask=None):
        B, T, d = x.shape
        q = self.split(self.W_q(x))
        k = self.split(self.W_k(x))
        v = self.split(self.W_v(x))
        if key_mask is not None:
            key_mask = key_mask[:, None, :]    # [B, 1, T]: every head
        out, weights = causal_attention(q, k, v, key_mask)
        out = out.transpose(1, 2).reshape(B, T, d)
        return self.W_o(out), weights


# the Section 8.1 experiment: a model that predicts the next token in random sequences
V, T, D = 16, 12, 32


class TinyLM(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Embedding(T, D)
        self.attn = attn
        self.out = nn.Linear(D, V, bias=False)

    def forward(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.shape[1]))
        a, _ = self.attn(h)
        return self.out(h + a)


def train_random(attn_class, steps=300, seed=2026):
    torch.manual_seed(seed)
    model = TinyLM(attn_class(D, D))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        seq = torch.randint(V, (64, T + 1), generator=g)
        x, y = seq[:, :-1], seq[:, 1:]
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, loss.item()


@torch.no_grad()
def two_accuracies(model, n=256, seed=1):
    """The accuracy when the model sees the whole text, and when it sees only what comes before the position."""
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(V, (n, T + 1), generator=g)
    x, y = seq[:, :-1], seq[:, 1:]
    whole = (model(x).argmax(dim=-1) == y).float().mean().item()
    hits = 0
    for t in range(T):
        guess = model(x[:, :t + 1])[:, -1].argmax(dim=-1)
        hits += (guess == y[:, t]).sum().item()
    return whole, hits / (n * T)


# the Section 8.7 experiment: a question about two kinds of the bag's words
CATS = {ar("lawn"): [ar("ahmar"), ar("azraq"), "red", "blue"],
        ar("hayawan"): [ar("qitt"), ar("hisan"), "cat", "horse"],
        ar("fakiha"): [ar("tuffah"), ar("mawz"), "apple", "banana"]}
PAIRS = [(ar("lawn"), ar("hayawan")), (ar("lawn"), ar("fakiha")), (ar("hayawan"), ar("fakiha"))]
WORDS = [w for ws in CATS.values() for w in ws] + [f"{a}+{b}\u061f" for a, b in PAIRS]
ID = {w: i for i, w in enumerate(WORDS)}
ANSWERS = [(p, i, j) for p in range(3) for i in range(4) for j in range(4)]


def pair_examples():
    out = []
    for items in itertools.product(*CATS.values()):
        for order in itertools.permutations(items):
            for p, (c1, c2) in enumerate(PAIRS):
                a = next(w for w in order if w in CATS[c1])
                b = next(w for w in order if w in CATS[c2])
                answer = ANSWERS.index((p, CATS[c1].index(a), CATS[c2].index(b)))
                out.append(([ID[w] for w in order] + [ID[f"{c1}+{c2}\u061f"]], answer))
    random.Random(0).shuffle(out)
    return out[:920], out[920:]


class PairModel(nn.Module):
    def __init__(self, n_heads, d=8):
        super().__init__()
        self.emb = nn.Embedding(len(WORDS), d)
        self.attn = MultiHeadAttention(d, n_heads)
        self.out = nn.Linear(d, len(ANSWERS), bias=False)

    def forward(self, x):
        a, w = self.attn(self.emb(x))
        return self.out(a[:, -1]), w[:, :, -1]


def train_pair(n_heads, steps=1000, seed=2026):
    train, test = pair_examples()
    X, Y = torch.tensor([x for x, _ in train]), torch.tensor([y for _, y in train])
    torch.manual_seed(seed)
    model = PairModel(n_heads)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(len(X), (64,), generator=g)
        loss = F.cross_entropy(model(X[i])[0], Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, train, test


@torch.no_grad()
def pair_accuracy(model, pairs):
    X, Y = torch.tensor([x for x, _ in pairs]), torch.tensor([y for _, y in pairs])
    return (model(X)[0].argmax(dim=-1) == Y).float().mean().item()


if __name__ == "__main__":
    for cls in (SelfAttention, CausalSelfAttention):
        model, loss = train_random(cls)
        print(cls.__name__, round(loss, 2), [round(a, 3) for a in two_accuracies(model)])
    for h in (1, 2):
        model, train, test = train_pair(h)
        print(h, pair_accuracy(model, train), pair_accuracy(model, test))
