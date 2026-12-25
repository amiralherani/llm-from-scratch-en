"""Post-training evaluation from Chapter 29, as written in the text.

    python evaluate.py       # from the lab/chapters/ch29 folder

Measures all the models in one way on validation and test, and compares them in pairs.
"""
import hashlib
import math
import random
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch25"), str(CH / "ch26"), str(CH / "ch27"),
                str(CH / "ch28")]
import grpo as G  # noqa: E402

S, R, I, C = G.S, G.R, G.I, G.C
SEEDS = S.LAB / "data/sft_seeds"


def load_models():
    """Base, SFT, DPO with SFT, extra SFT, and GRPO."""
    models = {"base": S.base(), "sft": S.load_sft(),
              "dpo": S.load_sft(S.LAB / "data/dpo/dpo_sft/best.pt"),
              "more": S.load_sft(S.LAB / "data/dpo/sft/best.pt")}
    if not (G.OUT / "last.pt").exists():
        G.train_grpo(S.load_sft(), I.build()["train"], out=G.OUT)
    models["grpo"] = G.load_grpo()
    return {k: m.eval() for k, m in models.items()}


def key_of(record):
    """One name per question: the record's name and the question text."""
    return record["id"] + ":" + record["messages"][-2]["content"]


def seed_of(record):
    """A fixed seed per question, the same for every model."""
    h = hashlib.sha256(key_of(record).encode("utf-8")).hexdigest()
    return int(h, 16) % 2 ** 31


def measure(model, records, k=8):
    """Per question: top-token reward, and k sample rewards, same seed."""
    rows = {}
    for r in records:
        text, ended = S.answer(model, r["messages"][:-1])
        g = torch.Generator().manual_seed(seed_of(r))
        _, outs = G.rollout(model, r, g, k=k)
        rows[key_of(r)] = {"task": r["task"], "lang": r["lang"],
                           "group": r["group"],
                           "greedy": R.verify(r, text, ended)[0],
                           "samples": [G.score(r, o) for o in outs]}
    return rows


def total(rows, task=None):
    """Top-token correct count, for one task or for all."""
    return sum(x["greedy"] for x in rows.values()
               if task is None or x["task"] == task)


def train_seeds(seeds=(1, 2, 3, 4)):
    """Chapter 25's fine-tuning again, with other seeds only."""
    splits = I.build()
    train = S.encode_all(splits["train"])
    val = S.encode_all(splits["val"])
    out = {}
    for seed in seeds:
        path = SEEDS / f"seed{seed}"
        if not (path / "best.pt").exists():
            S.finetune(S.base(), train, val, seed=seed, out=path)
        out[f"sft{seed}"] = S.load_sft(path / "best.pt")
    return out


def paired(a, b):
    """How many questions b won over a, and how many it lost."""
    gain = sum(1 for i in a if b[i]["greedy"] > a[i]["greedy"])
    loss = sum(1 for i in a if b[i]["greedy"] < a[i]["greedy"])
    return gain, loss


def sign_p(gain, loss):
    """Chance of a gap this large or larger if the models were equal."""
    n = gain + loss
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gain, loss) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def boot_groups(a, b, reps=2000, seed=0):
    """A 95% interval for b minus a, drawing groups, not questions."""
    groups = {}
    for i, x in a.items():
        groups.setdefault(x["group"], []).append(i)
    groups = list(groups.values())
    rng = random.Random(seed)
    diffs = []
    for _ in range(reps):
        pick = [rng.choice(groups) for _ in groups]
        diffs.append(sum(b[i]["greedy"] - a[i]["greedy"]
                         for g in pick for i in g))
    diffs.sort()
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1]


def se(p, n):
    """Standard error of a share p over n independent questions."""
    return math.sqrt(p * (1 - p) / n)


if __name__ == "__main__":
    splits = I.build()
    models = {**load_models(), **train_seeds()}
    res = {k: measure(m.eval(), splits["val"])
           for k, m in models.items()}
    for name, rows in res.items():
        print(name, total(rows))
    for other in ("dpo", "more", "grpo", "sft1"):
        g, l = paired(res["sft"], res[other])
        print("sft →", other, g, l, round(sign_p(g, l), 3),
              boot_groups(res["sft"], res[other]))
