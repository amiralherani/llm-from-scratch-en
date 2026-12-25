"""Solutions to Chapter 21's practice and challenge exercises.

    python solutions.py       # from the lab/chapters/ch21 folder, about two minutes
"""
import tempfile
from pathlib import Path

import torch

import resume as R
from engine import BOS

torch.set_num_threads(1)
DATA, TOKENS = R.data_and_tokens()
VAL = DATA["val"]
WHOLE = R.train_from(R.fresh(), TOKENS, VAL)


def same_as_whole(state):
    return R.same_weights(WHOLE["model"], state["model"])


def exercise_4(folder):
    path = folder / "a.pt"
    R.save(R.train_from(R.fresh(), TOKENS, VAL, stop_at=100), path)
    good = path.read_bytes()
    broken = folder / "broken.pt"
    broken.write_bytes(good[: len(good) // 2])        # a write cut off over the file
    try:
        torch.load(broken, weights_only=True)
        plain = "loaded"
    except Exception as error:
        plain = type(error).__name__
    path.with_suffix(".tmp").write_bytes(good[: len(good) // 2])  # cut off before the replacement
    return plain, same_as_whole(R.train_from(R.load(path), TOKENS, VAL))


def exercise_5(folder):
    def make(seed=2026):
        state = R.fresh(seed)
        model = state["model"]
        model.emb = torch.nn.Sequential(model.emb, torch.nn.Dropout(0.1))
        state["opt"] = R.AdamW(model.parameters(), lr=R.LR)
        return state

    torch.manual_seed(7)
    whole = R.train_from(make(), TOKENS, VAL)
    torch.manual_seed(7)
    path = folder / "drop.pt"
    R.save(R.train_from(make(), TOKENS, VAL, stop_at=100), path)
    out = {}
    for restore in (True, False):
        blob = torch.load(path, weights_only=True)
        state = make()
        state["model"].load_state_dict(blob["model"])
        R.load_opt_state(state["opt"], blob["opt"])
        for key in ("epoch", "done", "step", "best_val", "best_epoch", "best_state"):
            state[key] = blob[key]
        torch.manual_seed(123)
        if restore:
            torch.set_rng_state(blob["rng"])
        state = R.train_from(state, TOKENS, VAL)
        out["with_rng" if restore else "without_rng"] = R.same_weights(whole["model"], state["model"])
    return out


def exercise_6(folder):
    path = folder / "b.pt"
    R.save(R.train_from(R.fresh(), TOKENS, VAL, stop_at=100), path)
    torch.set_num_threads(2)
    try:
        state = R.train_from(R.load(path), TOKENS, VAL)
    finally:
        torch.set_num_threads(1)
    gap = max((a - b).abs().max().item()
              for a, b in zip(WHOLE["model"].parameters(), state["model"].parameters()))
    return same_as_whole(state), gap


def train_from_skip(state, tokens, val, stop_at=None):
    """Like train_from, but the segments start from batch done without building the ones before it."""
    model, opt = state["model"], state["opt"]
    for epoch in range(state["epoch"], R.EPOCHS + 1):
        model.train()
        for i, (x, y) in enumerate(skip_batches(tokens, 2026 + epoch, state["done"]),
                                   start=state["done"]):
            state["step"] += 1
            opt.lr = R.schedule(state["step"])
            s, n = R.bigram.nll(model(x), y)
            opt.zero_grad()
            (s / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            state["done"] = i + 1
            if state["step"] == stop_at:
                return state
        model.eval()
        loss = R.bigram.evaluate(model, val)
        if loss < state["best_val"]:
            state["best_val"], state["best_epoch"] = loss, epoch
            state["best_state"] = {k: v.clone() for k, v in model.state_dict().items()}
        state["epoch"], state["done"] = epoch + 1, 0
    return state


def skip_batches(tokens, seed, first, T=128, size=6):
    import numpy as np
    g = torch.Generator().manual_seed(seed)
    start = int(torch.randint(T, (1,), generator=g))
    n = (len(tokens) - 1 - start) // T
    order = torch.randperm(n, generator=g)
    for i in range(first * size, n, size):
        rows = [tokens[start + j * T: start + j * T + T + 1] for j in order[i:i + size].tolist()]
        chunk = torch.from_numpy(np.stack(rows).astype(np.int64))
        x, y = chunk[:, :-1], chunk[:, 1:].clone()
        y[y == BOS] = -100
        yield x, y


def exercise_7(folder):
    path = folder / "c.pt"
    R.save(R.train_from(R.fresh(), TOKENS, VAL, stop_at=100), path)
    return same_as_whole(train_from_skip(R.load(path), TOKENS, VAL))


def exercise_8(folder, every=30, keep=3):
    state, kept = R.fresh(), []
    while state["step"] < 120:
        state = R.train_from(state, TOKENS, VAL, stop_at=state["step"] + every)
        path = folder / f"step{state['step']:04d}.pt"
        R.save(state, path)
        kept.append(path)
        if len(kept) > keep:
            kept.pop(0).unlink()
    kept[-1].write_bytes(kept[-1].read_bytes()[:1000])      # the last file is damaged
    for path in reversed(sorted(folder.glob("step*.pt"))):
        try:
            resumed = R.load(path)
        except Exception:
            continue
        return path.name, [p.name for p in kept], same_as_whole(R.train_from(resumed, TOKENS, VAL))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for k, fn in ((4, exercise_4), (5, exercise_5), (6, exercise_6), (7, exercise_7), (8, exercise_8)):
            folder = Path(tmp) / str(k)
            folder.mkdir()
            print(f"{k}:", fn(folder))
