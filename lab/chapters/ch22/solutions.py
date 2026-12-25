"""Solutions to Chapter 22's practice and challenge exercises.

    python solutions.py       # from the lab/chapters/ch22 folder, about four minutes
"""
import copy
import math
import statistics
import sys
import tempfile
from pathlib import Path

import torch

from monitor import (CH, LOGS, MODERN, AdamW, bigram, build, chunk_batches,
                     data_and_tokens, grad_norm, lr_at, read_log, train_logged,
                     use_doc, warnings, weight_norm)

sys.path[:0] = [str(CH / "ch19")]
from learning import SGD  # noqa: E402

torch.set_num_threads(1)
DATA, TOKENS = data_and_tokens()
LOGS.mkdir(parents=True, exist_ok=True)


def logged(make, epochs=15, clip=None, seed=2026, name="tmp"):
    model = use_doc(build(MODERN, seed))
    log = LOGS / f"{name}.csv"
    train_logged(model, make(model.parameters()), TOKENS, DATA, epochs, log, clip=clip)
    return read_log(log)


def exercise_4():
    steps, epochs = logged(lambda p: AdamW(p, lr=3e-2))
    return (len(steps), round(steps[0]["update"], 2), round(epochs[-1]["val"], 2),
            [round(e["val"], 2) for e in epochs[:5]])


def exercise_5():
    steps, epochs = logged(lambda p: SGD(p, lr=2.0))
    big, spike = warnings(steps)
    top = max(steps, key=lambda s: s["grad_norm"])
    return (len(steps), round(epochs[-1]["val"], 2), big[:5], spike,
            (int(top["step"]), round(top["grad_norm"], 1)))


def exercise_6():
    """The gradient length of each block, averaged over the first and the last epoch, in the healthy run."""
    model = use_doc(build(MODERN))
    opt = AdamW(model.parameters(), lr=3e-3)
    total = 15 * 15
    step, per_block = 0, {}
    for epoch in range(1, 16):
        model.train()
        for x, y in chunk_batches(TOKENS, seed=2026 + epoch, shift=True):
            step += 1
            opt.lr = lr_at(step, total, 15, 3e-3, 3e-4)
            s, n = bigram.nll(model(x), y)
            opt.zero_grad()
            (s / n).backward()
            for k, block in enumerate(model.blocks):
                g = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in block.parameters()))
                per_block.setdefault((k, epoch), []).append(g)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return {f"block{k}": (round(statistics.mean(per_block[k, 1]), 2),
                          round(statistics.mean(per_block[k, 15]), 2))
            for k in range(len(model.blocks))}


def train_guarded(model, lr, epochs=15):
    """The simple step without clipping. At a jump in the gradient length: we go back to the last healthy epoch,
    halve the rate, and skip the batch where it jumped, as the PaLM team did."""
    opt = SGD(model.parameters(), lr=lr)
    history, skip, rollbacks = [], set(), []
    saved = (copy.deepcopy(model.state_dict()), [m.clone() for m in opt.m], 1, [])
    epoch = 1
    while epoch <= epochs:
        model.train()
        bad = None
        for i, (x, y) in enumerate(chunk_batches(TOKENS, seed=2026 + epoch, shift=True)):
            if (epoch, i) in skip:
                continue
            s, n = bigram.nll(model(x), y)
            opt.zero_grad()
            (s / n).backward()
            norm = grad_norm(model)
            recent = history[-20:]
            if not math.isfinite(norm) or (recent and norm > 5 * statistics.median(recent)):
                bad = (epoch, i)
                break
            history.append(norm)
            opt.step()
        if bad is not None:
            state, moments, epoch, old_history = saved
            model.load_state_dict(state)
            for m, old in zip(opt.m, moments):
                m.copy_(old)
            history = list(old_history)
            skip.add(bad)
            opt.lr /= 2
            rollbacks.append((bad, opt.lr))
            continue
        saved = (copy.deepcopy(model.state_dict()), [m.clone() for m in opt.m],
                 epoch + 1, list(history))
        epoch += 1
    model.eval()
    return rollbacks, round(bigram.evaluate(model, DATA["val"]), 2)


def exercise_7():
    return train_guarded(use_doc(build(MODERN)), lr=3.0)


def explodes(lr, seed, epochs=4):
    steps, _ = logged(lambda p: SGD(p, lr=lr), epochs=epochs, seed=seed)
    return not all(math.isfinite(s["loss"]) and s["loss"] < 50 for s in steps)


def exercise_8():
    out = {}
    for seed in (2026, 2027):
        out[seed] = [lr for lr in (2.0, 2.25, 2.5, 2.75, 3.0) if explodes(lr, seed)]
    return out


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
