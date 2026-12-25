"""Solutions to Chapter 7's exercises that need code: 3, 5, 6 and 8.

    python solutions.py        # from the lab/chapters/ch07 folder
"""
import math
from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn

from attention import (CATS, ID, WORDS, BagModel, accuracy, attention, examples,
                       split, tensors, train_bag)


def exercise_3():
    q = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    k = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0]])
    v = torch.tensor([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
    out, w = attention(q[None], k[None], v[None], torch.tensor([[True, True, False]]))
    return [round(t, 4) for t in w[0, 0].tolist()], [round(t, 4) for t in out[0, 0].tolist()]


def exercise_5(d=256, seed=2026):
    """The largest weight in each row, at the first step, with and without dividing by sqrt(d_k)."""
    torch.manual_seed(seed)
    model = BagModel(len(WORDS), d)
    X, _ = tensors(examples())
    with torch.no_grad():
        h = model.emb(X)
        q, k = model.attn.W_q(h), model.attn.W_k(h)
        raw = q @ k.transpose(-2, -1)
        scaled = torch.softmax(raw / math.sqrt(d), dim=-1).amax(dim=-1).mean().item()
        unscaled = torch.softmax(raw, dim=-1).amax(dim=-1).mean().item()
    return round(scaled, 2), round(unscaled, 2)


def exercise_6():
    train, test = split(examples())
    counts = Counter((x[-1], y) for x, y in train)
    best = {}                                    # question -> the answer it was given most often
    for q in {x[-1] for x, _ in train}:
        best[q] = max((n, y) for (qq, y), n in counts.items() if qq == q)[1]
    hit = lambda pairs: sum(best[x[-1]] == y for x, y in pairs) / len(pairs)
    return round(hit(train), 3), round(hit(test), 3)


class PositionBag(BagModel):
    def __init__(self, V, d=16, positions=True):
        super().__init__(V, d)
        self.pos = nn.Embedding(4, d) if positions else None

    def forward(self, x):
        h = self.emb(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(x.shape[1]))
        mixed, weights = self.attn(h)
        return self.out(mixed[:, -1]), weights[:, -1]


def exercise_8(steps=600, seed=2026):
    """The new task: the answer is always the first word."""
    data = [(x, x[0]) for x, _ in examples()]
    train, test = split(data)
    X, Y = tensors(train)
    result = {}
    for positions in (False, True):
        torch.manual_seed(seed)
        model = PositionBag(len(WORDS), positions=positions)
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            i = torch.randint(len(X), (64,), generator=g)
            loss = F.cross_entropy(model(X[i])[0], Y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        result[positions] = round(accuracy(model, test), 3)
    return result


if __name__ == "__main__":
    print("3:", exercise_3())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("8:", exercise_8())
