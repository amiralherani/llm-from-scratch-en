"""Solutions to Chapter 39's exercises.

    python solutions.py      # from the lab/chapters/ch39 folder

It reads align.py's results from data/pipeline/run, so run it first.
Exercise 8 fine-tunes the new model twice: about three minutes.
"""
import collections
import time

import torch

import align as A

PL, H, E, S, I, C = A.PL, A.H, A.E, A.S, A.I, A.C
ROOT = PL.ROOT / "run"


def exercise_4(res):
    a, b = res["small2026"]["old_test"], res["big2026"]["old_test"]
    gain, loss = E.paired(a, b)
    print("Exercise 4:", gain, loss, round(E.sign_p(gain, loss), 3))


def exercise_5(res):
    a, b = res["big2026"]["heldout"], res["big2028"]["heldout"]
    gain, loss = E.paired(a, b)
    print("Exercise 5:", gain, loss, round(E.sign_p(gain, loss), 3),
          E.boot_groups(a, b))


def exercise_6(res):
    for name in sorted(res):
        rows = res[name]["heldout"].values()
        states = collections.Counter(x["state"] for x in rows)
        print("Exercise 6:", name, states.get("invalid", 0))


def vote(texts):
    """The most common text among the three, or else the first."""
    top, n = collections.Counter(texts).most_common(1)[0]
    return top if n > 1 else texts[0]


def exercise_7(res):
    held = {E.key_of(r): r for r in H.load_heldout()}
    names = [f"big{n}" for n in A.SEEDS]
    right = 0
    for key, r in held.items():
        text = vote([res[n]["heldout"][key]["text"] for n in names])
        right += H.R.verify(r, text, True)[0]
    models = [A.load("big", n) for n in A.SEEDS]
    t0 = time.perf_counter()
    for m in models:
        H.cost(m, list(held.values()), reps=1)
    three = (time.perf_counter() - t0) / len(held) * 1000
    print("Exercise 7:", right, round(three, 1))


def exercise_8():
    data = {k: S.encode_all(I.read(k, ROOT / "instructions"))
            for k in ("train", "val")}
    found = {}
    for lr in (1e-4, 3e-4, 1e-3):
        out = PL.ROOT / "ex39" / f"lr{lr:g}"
        model = C.add_tokens(A.base_of("big", ROOT), 3)
        hist = S.finetune(model, data["train"], data["val"], lr=lr,
                          seed=2026, out=out)
        best = A.load("big", 2026)
        best.load_state_dict(torch.load(out / "best.pt",
                                          weights_only=True))
        rows = H.run(best.eval(), H.load_heldout())
        found[lr] = (min(h["val"] for h in hist),
                     sum(x["greedy"] for x in rows.values()))
        print("Exercise 8:", lr, round(found[lr][0], 4), found[lr][1])
    pick = min(found, key=lambda k: found[k][0])
    print("Exercise 8: the choice", pick)


if __name__ == "__main__":
    res = A.results()
    exercise_4(res)
    exercise_5(res)
    exercise_6(res)
    exercise_7(res)
    exercise_8()
