"""Independent exact rational enumeration of finite speculative sequences.

No torch or engine imports: verifies the mathematical transition law, not
floating-point implementation or an empirical distribution of LLM outputs.
"""
from __future__ import annotations
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as F
import argparse
import json
from pathlib import Path

EOS = 2
V = 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dist(weights):
    s = sum(weights)
    return tuple(F(w, s) for w in weights)


def fixture(case, history):
    # Histories affect both distributions; EOS always terminates externally.
    flip = (sum(history) + len(history)) % 2
    if case == "equal":
        p = dist((2, 4, 1) if flip else (4, 2, 1))
        return p, p
    if case == "overlap":
        return (dist((2, 1, 3) if flip else (3, 4, 1)),
                dist((5, 1, 2) if flip else (1, 5, 2)))
    if case == "disjoint":
        return (dist((1, 0, 1) if flip else (0, 1, 0)),
                dist((0, 1, 0) if flip else (1, 0, 1)))
    if case == "draft_eos_bias":
        return (dist((4, 1, 1) if flip else (1, 4, 1)),
                dist((1, 1, 8)))
    raise ValueError(case)


def terminal(history, limit):
    return len(history) == limit or bool(history and history[-1] == EOS)


def target(case, limit):
    @lru_cache(None)
    def advance(history):
        if terminal(history, limit):
            return {history: F(1)}
        out = defaultdict(F)
        p, _ = fixture(case, history)
        for token, mass in enumerate(p):
            if mass:
                for seq, tail in advance(history+(token,)).items():
                    out[seq] += mass*tail
        return dict(out)
    return advance(())


def speculative(case, limit, gamma):
    def proposals(history, remaining, prefix=(), mass=F(1)):
        if not remaining or (prefix and prefix[-1] == EOS):
            yield prefix, mass
            return
        _, q = fixture(case, history+prefix)
        for token, prob in enumerate(q):
            if prob:
                yield from proposals(history, remaining-1, prefix+(token,), mass*prob)

    @lru_cache(None)
    def advance(history):
        if terminal(history, limit):
            return {history: F(1)}
        out = defaultdict(F)

        def emit(new_history, mass):
            if mass:
                for seq, tail in advance(new_history).items():
                    out[seq] += mass*tail

        for cand, proposal_mass in proposals(history, min(gamma, limit-len(history))):
            surviving = proposal_mass
            for i, x in enumerate(cand):
                prefix = history+cand[:i]
                p, q = fixture(case, prefix)
                a = min(F(1), p[x]/q[x])
                rejected = surviving*(1-a)
                if rejected:
                    residual = tuple(max(pi-qi, F(0)) for pi, qi in zip(p,q))
                    z = sum(residual)
                    require(z > 0, "rejection requires positive correction mass")
                    for token, weight in enumerate(residual):
                        emit(prefix+(token,), rejected*weight/z)
                surviving *= a
                if not surviving:
                    break
            if surviving:
                new = history+cand
                if terminal(new, limit):
                    emit(new, surviving)
                else:
                    p, _ = fixture(case, new)
                    for token, prob in enumerate(p):
                        emit(new+(token,), surviving*prob)
        return dict(out)
    return advance(())


def verify():
    results = []
    for case in ("equal", "overlap", "disjoint", "draft_eos_bias"):
        for limit in (1,3,4):
            reference = target(case,limit)
            require(sum(reference.values()) == 1, "reference normalization")
            for gamma in (1,2,4):
                got = speculative(case,limit,gamma)
                require(sum(got.values()) == 1, "speculative normalization")
                keys = set(reference)|set(got)
                error = sum(abs(reference.get(k,F(0))-got.get(k,F(0))) for k in keys)/2
                require(error == 0 and got == reference, (case,limit,gamma,error))
                results.append({"fixture":case,"budget":limit,"gamma":gamma,
                                "terminal_sequences":len(keys),"total_variation":"0",
                                "target_mass":"1","speculative_mass":"1"})
    return {"chapter":33,"status":"PASS","method":"exact Fraction whole-sequence enumeration; history-dependent p/q, EOS, budget, rejection/bonus",
            "cases":len(results),"total_terminal_sequence_comparisons":sum(r["terminal_sequences"] for r in results),
            "max_total_variation":"0","results":results,
            "scope":"Mathematical rational fixtures, not empirical LLM sampling or FP32 numerical equality."}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report=verify()
    args.output.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("PASS", report["cases"], "exact distributions;", report["total_terminal_sequence_comparisons"], "terminal sequence comparisons")
