"""The feed-forward network from Chapter 9, as written in the text, with the "same language?" experiment.

    python ffn.py             # from the lab/chapters/ch09 folder
"""
import itertools
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch07"))
from attention import SelfAttention  # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json


def gelu(x):
    return x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))


class FeedForward(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.up = nn.Linear(d, f)
        self.down = nn.Linear(f, d)

    def forward(self, x):
        return self.down(gelu(self.up(x)))


# the Section 9.1 experiment: two words, and a question: are they from one language?
AR = [ar("ahmar"), ar("azraq"), ar("qitt"), ar("hisan"), ar("tuffah"), ar("mawz")]
EN = ["red", "blue", "cat", "horse", "apple", "banana"]
QUESTIONS = [ar("nafs al-lugha?"), "same language?"]
WORDS = AR + EN + QUESTIONS
ID = {w: i for i, w in enumerate(WORDS)}


def examples():
    out = []
    for a, b in itertools.permutations(AR + EN, 2):
        for q in QUESTIONS:
            out.append(([ID[a], ID[b], ID[q]], int((a in AR) == (b in AR))))
    random.Random(0).shuffle(out)
    return out[:200], out[200:]


class SameLanguage(nn.Module):
    def __init__(self, use_ffn, d=16):
        super().__init__()
        self.emb = nn.Embedding(len(WORDS), d)
        self.attn = SelfAttention(d, d)
        self.out = nn.Linear(d, 2)
        self.ffn = FeedForward(d, 4 * d) if use_ffn else None   # after out, as in the text

    def forward(self, x):
        h, _ = self.attn(self.emb(x))
        h = h[:, -1]                      # the question's position
        if self.ffn is not None:
            h = self.ffn(h)
        return self.out(h)


def tensors(pairs):
    return torch.tensor([x for x, _ in pairs]), torch.tensor([y for _, y in pairs])


def train_same(use_ffn, steps=2000, seed=2026):
    train, test = examples()
    X, Y = tensors(train)
    torch.manual_seed(seed)
    model = SameLanguage(use_ffn)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(len(X), (64,), generator=g)
        loss = F.cross_entropy(model(X[i]), Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, train, test


@torch.no_grad()
def accuracy(model, pairs):
    X, Y = tensors(pairs)
    return (model(X).argmax(dim=-1) == Y).float().mean().item()


if __name__ == "__main__":
    for use_ffn in (False, True):
        model, train, test = train_same(use_ffn)
        print(use_ffn, round(accuracy(model, train), 2), round(accuracy(model, test), 2))
