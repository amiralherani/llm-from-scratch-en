"""Solutions to Chapter 26's programming exercises. Try on your own before reading.

    python solutions.py       # from the lab/chapters/ch26 folder, after Chapter 25

It takes about ten minutes: most exercises train again.
"""
import collections
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dpo as D  # noqa: E402

S, C, I = D.S, D.C, D.I
SPLITS = I.build()
SFT = S.load_sft()
REF = D.frozen(SFT)
TRAIN = D.make_pairs(SFT, SPLITS["train"])
VAL = D.make_pairs(SFT, SPLITS["val"], seed=1)
ENC_TRAIN = [D.encode_pair(p) for p in TRAIN]
ENC_VAL = [D.encode_pair(p) for p in VAL]
EX = S.LAB / "data/dpo_ex"


def exercise_4():
    """For each task: pairs from the top token, and pairs by sampling."""
    count = collections.defaultdict(collections.Counter)
    for p in TRAIN:
        count[p["task"]][p["how"]] += 1
    return {t: (c["greedy"], c["sampled"]) for t, c in count.items()}


def run(**kw):
    out = EX / kw.pop("name")
    return D.train_dpo(S.load_sft(), REF, kw.pop("train", ENC_TRAIN),
                       ENC_VAL, SPLITS["val"], out=out, **kw)


def summary(history):
    last = history[-1]
    return (round(last["acc"], 2), round(last["chosen"], 2),
            round(last["rejected"], 2),
            round(max(r["match"] for r in history[1:]), 3),
            round(history[0]["match"], 3))


def exercise_5():
    """DPO alone with β equal to 0.5."""
    return summary(run(name="beta05", beta=0.5))


def exercise_6():
    """DPO with fine-tuning, with top-token pairs only."""
    greedy = [D.encode_pair(p) for p in TRAIN if p["how"] == "greedy"]
    h = run(name="greedy", train=greedy, alpha=1.0)
    best = max(h, key=lambda r: r["match"])
    return len(greedy), best["epoch"], round(best["match"], 3)


def exercise_7():
    """In DPO alone: the fall of the preferred answer when the two answers differ in one token or more."""
    policy = S.load_sft()
    D.train_dpo(policy, REF, ENC_TRAIN, ENC_VAL, SPLITS["val"],
                out=EX / "pure")
    groups = collections.defaultdict(list)
    for pair, enc in zip(VAL, ENC_VAL):
        a, b = S.ENC(pair["chosen"]), S.ENC(pair["rejected"])
        one = len(a) == len(b) == 1
        policy.eval()
        with torch.no_grad():
            _, stats = D.dpo_terms(policy, REF, [enc])
        n = len(a) + 1                      # the reply tokens with EOS
        groups["one" if one else "more"].append((stats["chosen"], n))
    return {k: (len(v), round(sum(c for c, _ in v) / len(v), 2),
                round(sum(c / n for c, n in v) / len(v), 2))
            for k, v in groups.items()}


def exercise_8():
    """Three seeds for each experiment: the highest match on validation."""
    out = {}
    for name, prefer in (("dpo_sft", True), ("sft", False)):
        out[name] = [round(max(r["match"] for r in run(
            name=f"{name}{seed}", alpha=1.0, prefer=prefer, seed=seed)), 3)
            for seed in (2026, 2027, 2028)]
    return out


if __name__ == "__main__":
    for i, f in [(4, exercise_4), (5, exercise_5), (6, exercise_6),
                 (7, exercise_7), (8, exercise_8)]:
        print(f"{i}:", f(), flush=True)
