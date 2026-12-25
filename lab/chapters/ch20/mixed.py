"""Mixed precision and gradient accumulation from Chapter 20, as written in the text.

    python mixed.py           # from the lab/chapters/ch20 folder: compares 32 bits with bfloat16
"""
import copy
import itertools
import math
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch19"), str(CH / "ch17")]
from learning import (MODERN, AdamW, bigram, build, chunk_batches,  # noqa: E402
                      data_and_tokens, lr_at, use_doc)
from fast import saved_bytes  # noqa: E402

IGNORE = -100


def fit_mixed(model, opt, batches, val, epochs=15, schedule=None,
              accum=1, dtype=None):
    """fit_opt from Chapter 19, with the compute precision and the number of batches per step."""
    model.eval()
    best_val, best_epoch = bigram.evaluate(model, val), 0
    best_state = copy.deepcopy(model.state_dict())
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for group in itertools.batched(batches(2026 + epoch), accum):
            step += 1
            if schedule is not None:
                opt.lr = schedule(step)
            N = sum(int((y != IGNORE).sum()) for _, y in group)
            opt.zero_grad()
            for x, y in group:
                with torch.autocast("cpu", dtype=dtype,
                                    enabled=dtype is not None):
                    logits = model(x)
                s, n = bigram.nll(logits.float(), y)
                (s / N).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        val_loss = bigram.evaluate(model, val)
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_epoch, best_val


def run(tokens, val, seed, size=6, accum=1, dtype=None, epochs=15,
        lr=3e-3):
    """Training with Chapter 19's schedule: one epoch of warmup, then a cosine down to a tenth of the rate."""
    per_epoch = math.ceil((len(tokens) - 1) // 128 // size / accum)
    total = epochs * per_epoch
    schedule = lambda k: lr_at(k, total, per_epoch, lr, lr / 10)
    model = use_doc(build(MODERN, seed))
    batches = lambda s: chunk_batches(tokens, size=size, seed=s, shift=True)
    return fit_mixed(model, AdamW(model.parameters(), lr=lr), batches, val,
                     epochs=epochs, schedule=schedule, accum=accum,
                     dtype=dtype)


ARMS = {"fp32": dict(),
        "bf16": dict(dtype=torch.bfloat16),
        "accum2x3": dict(size=3, accum=2),
        "accum2x6": dict(size=6, accum=2)}


def compare(seeds=(2026, 2027, 2028)):
    torch.set_num_threads(1)
    data, tokens = data_and_tokens()
    return {(name, seed): run(tokens, data["val"], seed, **kw)
            for seed in seeds for name, kw in ARMS.items()}


if __name__ == "__main__":
    for key, (best, loss) in compare().items():
        print(*key, best, round(loss, 4))
