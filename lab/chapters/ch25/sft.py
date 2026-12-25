"""Instruction fine-tuning from Chapter 25, as written in the text.

    python sft.py        # from the lab/chapters/ch25 folder: fine-tunes and saves to lab/data/sft

We start from the base model, extended with the role tokens, and fine-tune it on
Chapter 24's data.
"""
import collections
import math
import random
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch19"), str(CH / "ch24"), str(CH / "ch25")]
import chat as C  # noqa: E402
import instructions as I  # noqa: E402
from learning import AdamW, lr_at  # noqa: E402
from pretrain import LAB, RUNS, evaluate, load_model, read  # noqa: E402

OUT = LAB / "data/sft"
BATCH, EPOCHS, LR, WARMUP = 16, 20, 3e-4, 20
MERGES = C.load_merges()
ENC = C.Encoder(MERGES)


def base():
    """The base model of Chapter 23, with Chapter 24's role tokens."""
    return C.add_tokens(load_model(RUNS / "best.pt"), 3)


def encode_all(records, learn_all=False):
    """learn_all: learn every token after BOS, not the reply alone."""
    out = []
    for r in records:
        ids, learn = C.encode_chat(r["messages"], ENC)
        if learn_all:
            learn = [False] + [t not in C.ROLE_OF for t in ids[1:]]
        out.append((ids, learn))
    return out


def batches(encoded, size, seed):
    order = list(range(len(encoded)))
    random.Random(seed).shuffle(order)
    for i in range(0, len(order), size):
        yield C.collate([encoded[j] for j in order[i:i + size]])


def answer(model, messages, n_new=12):
    """A greedy reply: the text, and whether it stopped at EOS."""
    ids, _ = C.encode_chat(messages, ENC, complete=False)
    out = []
    model.eval()
    with torch.no_grad():
        for _ in range(n_new):
            scores = model(torch.tensor([ids + out]))[0, -1]
            scores[[C.PAD, C.BOS]] = -math.inf
            nxt = scores.argmax().item()
            if nxt == C.EOS:
                return C.decode_text(out, MERGES), True
            out.append(nxt)
    return C.decode_text(out, MERGES), False


def accuracy(model, records):
    """For each task: how many replies are right letter for letter, and how many ended with EOS."""
    right, stopped, total = (collections.Counter() for _ in range(3))
    for r in records:
        text, ended = answer(model, r["messages"][:-1])
        task = r["task"]
        total[task] += 1
        right[task] += text == r["messages"][-1]["content"]
        stopped[task] += ended
    return {t: (right[t], stopped[t], total[t]) for t in total}


def score(table):
    """The share right over all the tasks together."""
    return sum(r for r, _, _ in table.values()) / sum(
        n for _, _, n in table.values())


def val_loss(model, encoded):
    x, y = C.collate(encoded)
    return C.assistant_loss(model, x, y)


def web_loss(model):
    """Chapter 23's web text loss: did the model forget?"""
    return {lang: evaluate(model, read(f"{lang}_val"), limit=8)
            for lang in ("ar", "en")}


def finetune(model, train, val, epochs=EPOCHS, lr=LR, seed=2026,
             out=None, track_web=False):
    """Fine-tunes, measures validation after each epoch, and saves the best weights by validation loss."""
    torch.manual_seed(seed)
    opt = AdamW(model.parameters(), lr=lr)
    per_epoch = math.ceil(len(train) / BATCH)
    total, step = epochs * per_epoch, 0

    def measure(epoch):
        row = {"epoch": epoch, "val": val_loss(model, val)}
        if track_web:
            row.update(web_loss(model))
        return row

    history = [measure(0)]
    best = history[0]["val"]
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in batches(train, BATCH, seed + epoch):
            step += 1
            opt.lr = lr_at(step, total, WARMUP, lr, lr / 10)
            scores = model(x)
            loss = torch.nn.functional.cross_entropy(
                scores.reshape(-1, scores.shape[-1]), y.reshape(-1),
                ignore_index=C.IGNORE)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        history.append(measure(epoch))
        if out is not None and history[-1]["val"] < best:
            best = history[-1]["val"]
            out.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out / "best.pt")
    return history


def choose(results, margin=0.1):
    """Lowest val loss, unless another is close: then least forgetting."""
    low = min(r["val"] for r in results.values())
    near = [lr for lr, r in results.items() if r["val"] <= low + margin]
    return min(near, key=lambda lr: results[lr]["ar"] + results[lr]["en"])


def load_sft(path=OUT / "best.pt"):
    model = base()
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


if __name__ == "__main__":
    splits = I.build()
    train, val = encode_all(splits["train"]), encode_all(splits["val"])
    history = finetune(base(), train, val, out=OUT)
    best = min(history, key=lambda row: row["val"])
    print("best", best["epoch"], round(best["val"], 3))
