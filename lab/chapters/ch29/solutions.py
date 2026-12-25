"""Solutions to Chapter 29's programming exercises. Try on your own before reading.

    python solutions.py       # from the lab/chapters/ch29 folder

It needs the weights of Chapters 25 and 26, and takes about ten minutes:
Exercise 7 trains GRPO with two seeds.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E  # noqa: E402

G, S, I = E.G, E.S, E.I
SPLITS = I.build()
MODELS = {**E.load_models(), **E.train_seeds()}
RES = {n: {s: E.measure(m.eval(), SPLITS[s]) for s in ("val", "test")}
       for n, m in MODELS.items()}
SEEDS = ["sft", "sft1", "sft2", "sft3", "sft4"]


def by_groups(rows):
    groups = {}
    for i, x in rows.items():
        groups.setdefault(x["group"], []).append(i)
    return list(groups.values())


def exercise_4():
    """The paired comparison by the number of right samples out of eight."""
    for b in ("more", "dpo", "grpo"):
        a_rows, b_rows = RES["sft"]["val"], RES[b]["val"]
        diff = {i: sum(b_rows[i]["samples"]) - sum(a_rows[i]["samples"])
                for i in a_rows}
        groups = by_groups(a_rows)
        rng = random.Random(0)
        boot = []
        for _ in range(2000):
            pick = [rng.choice(groups) for _ in groups]
            boot.append(sum(diff[i] for g in pick for i in g))
        boot.sort()
        print("Exercise 4:", b, sum(diff.values()), boot[50], boot[1949])


def exercise_5():
    """The gains and losses for each language."""
    for b in ("more", "dpo"):
        for lang in ("ar", "en"):
            a = {i: x for i, x in RES["sft"]["val"].items()
                 if x["lang"] == lang}
            print("Exercise 5:", b, lang, E.paired(a, RES[b]["val"]))


def exercise_6():
    """The range of the difference by resampling questions, and by resampling groups."""
    a, b = RES["sft"]["val"], RES["more"]["val"]
    ids = list(a)
    rng = random.Random(0)
    diffs = []
    for _ in range(2000):
        pick = [rng.choice(ids) for _ in ids]
        diffs.append(sum(b[i]["greedy"] - a[i]["greedy"] for i in pick))
    diffs.sort()
    print("Exercise 6:", (diffs[50], diffs[1949]), E.boot_groups(a, b))


def exercise_7():
    """GRPO with two more seeds, and its range compared with the range of the fine-tuning seeds."""
    totals = {2026: E.total(RES["grpo"]["val"])}
    for seed in (1, 2):
        model = S.load_sft()
        G.train_grpo(model, SPLITS["train"], seed=seed, every=300)
        totals[seed] = E.total(E.measure(model.eval(), SPLITS["val"]))
    sft = [E.total(RES[n]["val"]) for n in SEEDS]
    print("Exercise 7:", totals, min(sft), max(sft))


def exercise_8():
    """The winner's curse among the five fine-tuning seeds."""
    val = {n: E.total(RES[n]["val"]) for n in SEEDS}
    test = {n: E.total(RES[n]["test"]) for n in SEEDS}
    win = max(val, key=val.get)
    rank = sorted(test, key=test.get, reverse=True).index(win) + 1
    print("Exercise 8:", win, val[win], test[win], rank)
    gv, gt = by_groups(RES["sft"]["val"]), by_groups(RES["sft"]["test"])
    rng = random.Random(0)
    same = 0
    for _ in range(1000):
        pv = [i for g in [rng.choice(gv) for _ in gv] for i in g]
        pt = [i for g in [rng.choice(gt) for _ in gt] for i in g]
        sv = {n: sum(RES[n]["val"][i]["greedy"] for i in pv)
              for n in SEEDS}
        st = {n: sum(RES[n]["test"][i]["greedy"] for i in pt)
              for n in SEEDS}
        same += max(sv, key=sv.get) == max(st, key=st.get)
    print("  ", same / 1000)


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
