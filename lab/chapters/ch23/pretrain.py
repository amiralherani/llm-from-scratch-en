"""The full pretraining from Chapter 23, as written in the text.

    python pretrain.py               # from the lab/chapters/ch23 folder: trains from scratch
    python pretrain.py --resume      # continues from the last checkpoint if it was cut off

corpus.py must have written the token files first.
"""
import csv
import math
import os
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch22"), str(CH / "ch23")]
from monitor import (MODERN, AdamW, bigram, build, chunk_batches,  # noqa: E402
                     grad_norm, lr_at, use_doc, weight_norm)
from corpus import BOS, EOS, LAB, Encoder, load_merges, read  # noqa: E402
from mini_bpe import PAD, build_table  # noqa: E402

CFG = dict(MODERN, V=2048)
T, BATCH, EPOCHS = 128, 16, 2
LR, WARMUP = 3e-3, 100
EVAL_EVERY = 200
RUNS = LAB / "data/pretrain"
LANGS = ("ar", "en")


def steps_per_epoch(tokens):
    return math.ceil((len(tokens) - 1 - T) // T / BATCH)


def evaluate(model, tokens, limit=None):
    """The mean loss over the stream's windows in order, weights fixed."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(chunk_batches(tokens, T, size=32)):
            if limit is not None and i == limit:
                break
            s, n = bigram.nll(model(x), y)
            total, count = total + s.item(), count + n
    model.train()
    return total / count


def val_losses(model, split="val"):
    return {lang: evaluate(model, read(f"{lang}_{split}")) for lang in LANGS}


def fresh(seed=2026, lr=LR):
    torch.manual_seed(seed)
    model = use_doc(build(CFG, seed))
    return {"model": model, "opt": AdamW(model.parameters(), lr=lr),
            "peak": lr, "seed": seed, "epoch": 1, "done": 0, "step": 0,
            "best": math.inf, "best_step": 0}


def save(state, path):
    """A full checkpoint, written to a temporary file that then replaces the old one in one step."""
    blob = {k: v for k, v in state.items() if k not in ("model", "opt")}
    opt = state["opt"]
    blob["model"] = state["model"].state_dict()
    blob["opt"] = {"t": opt.t, "lr": opt.lr, "m": opt.m, "v": opt.v}
    blob["rng"] = torch.get_rng_state()
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def load(path):
    blob = torch.load(path, weights_only=True)
    state = fresh(blob["seed"], blob["peak"])
    state["model"].load_state_dict(blob["model"])
    opt = state["opt"]
    opt.t, opt.lr = blob["opt"]["t"], blob["opt"]["lr"]
    for mine, theirs in zip(opt.m + opt.v, blob["opt"]["m"] + blob["opt"]["v"]):
        mine.copy_(theirs)
    torch.set_rng_state(blob["rng"])
    for key in ("epoch", "done", "step", "best", "best_step"):
        state[key] = blob[key]
    return state


def checkpoint(state, row, out):
    """Measures validation; saves best weights, last state."""
    row.update(val_losses(state["model"]))
    mean = (row["ar"] + row["en"]) / 2
    if mean < state["best"]:
        state["best"], state["best_step"] = mean, state["step"]
        torch.save(state["model"].state_dict(), out / "best.pt")
    save(state, out / "last.pt")


def pretrain(state, tokens, out, epochs=EPOCHS, stop_at=None):
    """Trains from where state says, measures validation and saves every EVAL_EVERY steps."""
    out.mkdir(parents=True, exist_ok=True)
    model, opt = state["model"], state["opt"]
    total = epochs * steps_per_epoch(tokens)
    fields = ["step", "lr", "loss", "grad_norm", "update", "ar", "en"]
    new = state["step"] == 0
    with open(out / "log.csv", "w" if new else "a", newline="") as f:
        writer = csv.DictWriter(f, fields)
        if new:
            writer.writeheader()
        for epoch in range(state["epoch"], epochs + 1):
            batches = chunk_batches(tokens, T, BATCH, seed=2026 + epoch,
                                    shift=True)
            for i, (x, y) in enumerate(batches):
                if i < state["done"]:
                    continue
                state["step"] += 1
                opt.lr = lr_at(min(state["step"], total), total, WARMUP,
                               state["peak"], state["peak"] / 10)
                s, n = bigram.nll(model(x), y)
                opt.zero_grad()
                (s / n).backward()
                norm = grad_norm(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                before = [p.detach().clone() for p in model.parameters()]
                opt.step()
                moved = math.sqrt(sum(float((p.detach() - b).pow(2).sum())
                                      for p, b in zip(model.parameters(),
                                                      before)))
                state["done"] = i + 1
                row = {"step": state["step"], "lr": opt.lr,
                       "loss": s.item() / n, "grad_norm": norm,
                       "update": moved / weight_norm(model)}
                if state["step"] % EVAL_EVERY == 0:
                    checkpoint(state, row, out)
                writer.writerow(row)
                if state["step"] == stop_at:
                    return state
            state["epoch"], state["done"] = epoch + 1, 0
            if state["step"] % EVAL_EVERY:
                row = {"step": state["step"]}
                checkpoint(state, row, out)
                writer.writerow(row)
            f.flush()
    return state


def read_log(path):
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in row.items() if v != ""}
                for row in csv.DictReader(f)]


def decode(ids, merges):
    table = build_table(merges)
    data = b"".join(table[i] for i in ids if i not in (PAD, BOS, EOS))
    return data.decode("utf-8", errors="replace")


def generate(model, merges, prompt, n_new=60, temperature=0.8, top_k=40,
             seed=2026):
    """Completes prompt token by token by sampling, and stops at EOS."""
    g = torch.Generator().manual_seed(seed)
    ids = [BOS] + Encoder(merges)(prompt)
    start = len(ids)
    model.eval()
    with torch.no_grad():
        for _ in range(n_new):
            scores = model(torch.tensor([ids[-T:]]))[0, -1].double()
            scores[[PAD, BOS]] = -math.inf
            kth = scores.topk(top_k).values[-1]
            scores[scores < kth] = -math.inf
            p = torch.softmax(scores / temperature, dim=0)
            nxt = torch.multinomial(p, 1, generator=g).item()
            ids.append(nxt)
            if nxt == EOS:
                break
    return prompt + decode(ids[start:], merges)


def load_model(path):
    model = use_doc(build(CFG, 2026))
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


if __name__ == "__main__":
    tokens = read("train")
    if "--resume" in sys.argv:
        state = load(RUNS / "last.pt")
    else:
        state = fresh()
    state = pretrain(state, tokens, RUNS)
    print("best", state["best_step"], round(state["best"], 2))
