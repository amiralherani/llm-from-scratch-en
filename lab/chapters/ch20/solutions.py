"""Solutions to Chapter 20's practice and challenge exercises.

    python solutions.py       # from the lab/chapters/ch20 folder, about four minutes
"""
import copy
import itertools

import torch

from mixed import (IGNORE, MODERN, AdamW, bigram, build, chunk_batches,
                   data_and_tokens, fit_mixed, run, use_doc)

SEEDS = (2026, 2027, 2028)
torch.set_num_threads(1)
DATA, TOKENS = data_and_tokens()


def exercise_4():
    out = {}
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        total, step = torch.tensor(0.0, dtype=dtype), torch.tensor(0.001, dtype=dtype)
        for _ in range(1000):
            total = total + step
        out[str(dtype)[6:]] = round(total.item(), 5)
    return out


def exercise_5():
    return {s: round(run(TOKENS, DATA["val"], s, accum=2, epochs=30)[1], 3) for s in SEEDS}


def exercise_6():
    return {s: round(run(TOKENS, DATA["val"], s, accum=2, lr=6e-3)[1], 3) for s in SEEDS}


def exercise_7(seed=2026, epochs=15):
    """float16 without scaling and with GradScaler: the loss, the steps with a non-finite gradient, and the scaler's values."""
    out = {}
    for scaled in (False, True):
        model = use_doc(build(MODERN, seed))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01, foreach=False)
        scaler = torch.amp.GradScaler("cpu", enabled=scaled)
        bad, scales, best = 0, [], 99.0
        for epoch in range(1, epochs + 1):
            model.train()
            for x, y in chunk_batches(TOKENS, seed=2026 + epoch, shift=True):
                with torch.autocast("cpu", dtype=torch.float16):
                    logits = model(x)
                s, n = bigram.nll(logits.float(), y)
                opt.zero_grad()
                scaler.scale(s / n).backward()
                scaler.unscale_(opt)
                bad += int(not all(torch.isfinite(p.grad).all() for p in model.parameters()))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                scales.append(scaler.get_scale() if scaled else 1.0)
            model.eval()
            best = min(best, bigram.evaluate(model, DATA["val"]))
        changes = sum(a != b for a, b in zip(scales, scales[1:]))
        out["scaled" if scaled else "plain"] = (round(best, 3), bad, changes, scales[-1])
    return out


def exercise_8():
    """The first step: two small batches of three against one batch of six."""
    def first_gradient(size, accum):
        model = use_doc(build(MODERN))
        batches = chunk_batches(TOKENS, size=size, seed=2027, shift=True)
        group = next(itertools.batched(batches, accum))
        N = sum(int((y != IGNORE).sum()) for _, y in group)
        for x, y in group:
            s, n = bigram.nll(model(x), y)
            (s / N).backward()
        return [p.grad for p in model.parameters()]
    a, b = first_gradient(6, 1), first_gradient(3, 2)
    return max((u - v).abs().max().item() for u, v in zip(a, b))


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
