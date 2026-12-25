"""Solutions to Chapter 19's practice and challenge exercises.

    python solutions.py       # from the lab/chapters/ch19 folder, about seven minutes
"""
import copy
import math

import torch

from learning import (MODERN, SGD, AdamW, bigram, build, chunk_batches,
                      data_and_tokens, fit_opt, lr_at, use_doc)

SEEDS = (2026, 2027, 2028)
torch.set_num_threads(1)
DATA, TOKENS = data_and_tokens()
BATCHES = lambda s: chunk_batches(TOKENS, seed=s, shift=True)


def run(make, seed=2026, **kw):
    model = use_doc(build(MODERN, seed))
    best, loss, _ = fit_opt(model, make(model.parameters()), BATCHES,
                            DATA["val"], **kw)
    return best, round(loss, 3)


def exercise_4():
    return {lr: run(lambda p: AdamW(p, lr=lr)) for lr in (1e-3, 3e-3, 1e-2)}


def exercise_5():
    out = {("sgd", lr): run(lambda p: SGD(p, lr)) for lr in (0.1, 0.3, 1.0, 3.0)}
    out.update({("momentum", lr): run(lambda p: SGD(p, lr, 0.9))
                for lr in (0.01, 0.03, 0.1, 0.3)})
    return out


def no_clip(model, opt, epochs=8, schedule=None):
    """Eight epochs without gradient clipping. Returns the best validation loss."""
    best, step = math.inf, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in BATCHES(2026 + epoch):
            step += 1
            if schedule is not None:
                opt.lr = schedule(step)
            s, n = bigram.nll(model(x), y)
            opt.zero_grad()
            (s / n).backward()
            opt.step()
        model.eval()
        best = min(best, bigram.evaluate(model, DATA["val"]))
    return round(best, 3)


def exercise_6():
    out = {}
    for lr in (1e-2, 3e-2):
        for warm in (False, True):
            model = use_doc(build(MODERN, 2026))
            schedule = (lambda k: lr_at(k, 120, 15, lr, lr)) if warm else None
            out[lr, warm] = no_clip(model, AdamW(model.parameters(), lr=lr),
                                    schedule=schedule)
    return out


class ExactAdamW(AdamW):
    """The same step, in PyTorch's exact order."""

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            p.mul_(1 - self.lr * self.wd)
            m.lerp_(g, 1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            denom = (v.sqrt() / math.sqrt(1 - self.b2 ** self.t)).add_(self.eps)
            p.addcdiv_(m, denom, value=-self.lr / (1 - self.b1 ** self.t))


def exercise_7():
    ours, theirs = use_doc(build(MODERN)), use_doc(build(MODERN))
    opts = [ExactAdamW(ours.parameters(), lr=3e-3),
            torch.optim.AdamW(theirs.parameters(), lr=3e-3, weight_decay=0.01,
                              foreach=False)]
    gaps = []
    for epoch in (1, 2, 3):
        for x, y in BATCHES(2026 + epoch):
            for model, opt in zip((ours, theirs), opts):
                s, n = bigram.nll(model(x), y)
                opt.zero_grad()
                (s / n).backward()
                opt.step()
            gaps.append(max((a - b).abs().max().item()
                            for a, b in zip(ours.parameters(), theirs.parameters())))
    return len(gaps), max(gaps)


class MatrixDecay(AdamW):
    """No weight decay for one-dimensional parameters: the normalization scales."""

    @torch.no_grad()
    def step(self):
        wd = self.wd
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            m.mul_(self.b1).add_((1 - self.b1) * g)
            v.mul_(self.b2).add_((1 - self.b2) * g * g)
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            if p.dim() == 2:
                p.mul_(1 - self.lr * wd)
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))


def exercise_8():
    return {"b2=0.95": {s: run(lambda p: AdamW(p, lr=3e-3, betas=(0.9, 0.95)), s)
                        for s in SEEDS},
            "matrix_decay": {s: run(lambda p: MatrixDecay(p, lr=3e-3), s)
                             for s in SEEDS}}


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
