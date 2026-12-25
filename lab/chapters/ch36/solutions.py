"""Solutions to Chapter 36's exercises that need running.

    python solutions.py       # from the lab/chapters/ch36 folder

The times differ from one machine to another, and from one run to another.
"""
import sys

import torch

import serve as V

CH = V.CH
sys.path[:0] = [str(CH / "ch34")]
import harness as H  # noqa: E402

K, D, S, C = V.K, V.D, V.S, V.C
BASE = S.load_model(S.RUNS / "best.pt").eval()


def summary(res):
    rep = V.report(res, 8)
    return (round(rep["tok_s"]), round(rep["done_p50"], 2),
            round(rep["done_p95"], 2))


def exercise_4():
    fifo = V.serve(BASE, V.workload(), 8)
    short = sorted(V.workload(), key=lambda r: r["max_new"])
    sjf = V.serve(BASE, short, 8)
    longest = max(r["done"] for r in sjf["done"])
    print("Exercise 4:", summary(fifo), summary(sjf), round(longest, 2))


def exercise_5():
    sft = S.load_sft().eval()
    reqs = [V.request(i, D.ask(r), 64)
            for i, r in enumerate(H.load_heldout())]
    res = V.serve(sft, reqs, 8)
    reserved = sum(V.reserve(r, sft) for r in res["done"])
    per = V.reserve(V.request(0, [0], 0), sft)
    used = sum((len(r["ids"]) + len(r["out"]) - 1) * per
               for r in res["done"])
    eos = sum(r["why"] == "eos" for r in res["done"])
    print("Exercise 5:", len(reqs), eos, reserved, used,
          round(1 - used / reserved, 2))


def exercise_6():
    reqs = V.workload(16)
    for r in reqs:
        r["temperature"] = 1.0
        r["g"] = torch.Generator().manual_seed(1000 + r["id"])
    res = V.serve(BASE, reqs, 8)
    same = 0
    for r in res["done"]:
        g = torch.Generator().manual_seed(1000 + r["id"])
        ref, _ = K.generate_cached(BASE, r["ids"], r["max_new"], g,
                                   temperature=1.0)
        same += ref == r["out"]
    print("Exercise 6:", same, len(reqs))


def exercise_7(gap=0.02):
    arrive = {r["id"]: r["id"] * gap for r in V.workload()}
    for name, refill in (("static", False), ("continuous", True)):
        res = V.serve(BASE, V.workload(), 8, refill, arrive=arrive)
        wait = [r["first"] - arrive[r["id"]] for r in res["done"]]
        print("Exercise 7:", name, round(V.percentile(wait, 0.5), 3),
              round(V.percentile(wait, 0.95), 3))


def exercise_8(limit=20):
    res = V.serve(BASE, V.workload(), 8, deadline=limit)
    late = sum(r["why"] == "deadline" for r in res["done"])
    made = sum(len(r["out"]) for r in res["done"])
    print("Exercise 8:", late, made, res["steps"], summary(res))


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
