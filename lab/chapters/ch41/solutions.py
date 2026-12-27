"""Solutions to the exercises of Chapter 41.

    python solutions.py          # from lab/chapters/ch41
    python solutions.py 6 7      # chosen exercises

Reads the results of scaling.py from data/scaling, so run it first.
Exercise 6 trains five models: a few minutes. Exercise 7 trains four
with a larger budget: about forty minutes on an ordinary computer.
"""
import json
import math
import sys

import torch

import scaling as S

P = S.P
EXTRA = S.OUT.parent / "exercises.json"


def law4():
    return S.law(S.load(), {**S.GRID, **S.TEST})


def exercise_1():
    cfg = dict(P.CFG, d=256, n_heads=8, n_kv=2, f=688, L=6)
    N = S.per_token(cfg)
    D = 2 * P.steps_per_epoch(P.read("train")) * P.BATCH * P.T
    C = 6 * N * D
    A, k = law4()
    best = A * C ** k
    print("Exercise 1:", N, f"{C:.3g}", f"{best:,.0f}", f"{C / 6 / best:,.0f}")


def exercise_4():
    done = S.load()
    budgets = {**S.GRID, **S.TEST}
    best = {}
    for C, rows in S.by_budget(done, budgets).items():
        total = [dict(r, N=r["N"] + P.CFG["V"] * d)
                 for r, d in zip(rows, budgets[C])]
        best[C] = S.optimum(total)[0]
    A, k = S.power_law(list(best.items()))
    print("Exercise 4:", f"{k:.3f}",
          " ".join(f"{C:.0e}:{N:,.0f}" for C, N in best.items()))


def quadratic(points):
    """Least squares for a parabola through all the points: a, b and c."""
    rows = [[x * x, x, 1.0] for x, _ in points]
    X = torch.tensor(rows, dtype=torch.float64)
    y = torch.tensor([v for _, v in points], dtype=torch.float64)
    return torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze(1).tolist()


def exercise_5():
    done = S.load()
    out = []
    for C, rows in S.by_budget(done, {**S.GRID, **S.TEST}).items():
        a, b, _ = quadratic([(math.log(r["N"]), r["loss"]) for r in rows])
        three = S.optimum(rows)[0]
        out.append(f"{C:.0e}:{three:,.0f}/{math.exp(-b / (2 * a)):,.0f}")
    print("Exercise 5:", " ".join(out))


def run_extra(jobs, lr=P.LR):
    done = json.loads(EXTRA.read_text()) if EXTRA.exists() else {}
    tokens = P.read("train")
    for C, d in jobs:
        name = f"{C:.3g} {d} {lr}"
        if name not in done:
            done[name] = S.train_budget(S.shape(d), tokens, C, lr=lr)
            EXTRA.write_text(json.dumps(done, indent=1))
    return [done[f"{C:.3g} {d} {lr}"] for C, d in jobs]


def exercise_6():
    C = 3e12
    slow = run_extra([(C, d) for d in S.GRID[C]], lr=1e-3)
    fast = S.by_budget(S.load(), S.GRID)[C]
    for d, a, b in zip(S.GRID[C], fast, slow):
        print("Exercise 6:", d, f"{a['loss']:.3f}", f"{b['loss']:.3f}")


def exercise_7():
    A, k = law4()
    C = 3e13
    sizes = (64, 80, 96, 104, 128)
    rows = run_extra([(C, d) for d in sizes])
    for d, r in zip(sizes, rows):
        print("Exercise 7:", d, r["N"], r["epochs"], f"{r['loss']:.3f}")
    N, loss = S.optimum(rows)
    print("Exercise 7:", f"{A * C ** k:,.0f}", f"{N:,.0f}", f"{loss:.3f}")


def chinchilla_fit(rows):
    """L = E + A/N^α + B/D^β by L-BFGS on the log of the loss, with a Huber loss."""
    N = torch.tensor([r["N"] for r in rows], dtype=torch.float64)
    D = torch.tensor([r["D"] for r in rows], dtype=torch.float64)
    L = torch.tensor([r["loss"] for r in rows], dtype=torch.float64)

    def predict(p):
        e, a, b, alpha, beta = p
        return torch.logsumexp(torch.stack(
            [a - alpha * N.log(), b - beta * D.log(), e.expand_as(N)]), 0)

    def huber(p):
        z = predict(p) - L.log()
        return torch.nn.functional.huber_loss(z, torch.zeros_like(z),
                                              delta=1e-3, reduction="sum")

    best = None
    for start in [(e, a, b, al, be) for e in (0., 1.) for a in (2., 6., 10.)
                  for b in (2., 6., 10.) for al in (.3, .6) for be in (.3, .6)]:
        p = torch.tensor(start, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([p], max_iter=500,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = huber(p)
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            value = float(huber(p))
        if math.isfinite(value) and (best is None or value < best[0]):
            best = (value, p.detach())
    e, a, b, alpha, beta = best[1].tolist()
    E, A, B = math.exp(e), math.exp(a), math.exp(b)
    worst = max(abs(E + A / r["N"] ** alpha + B / r["D"] ** beta - r["loss"])
                for r in rows)
    return E, alpha, beta, worst


def exercise_8():
    done = S.load()
    grid = [r for rows in S.by_budget(done, S.GRID).values() for r in rows]
    for name, rows in (("all", grid),
                       ("steps>=400", [r for r in grid if r["steps"] >= 400])):
        E, alpha, beta, worst = chinchilla_fit(rows)
        print("Exercise 8:", name, len(rows), f"E={E:.2f}", f"α={alpha:.2f}",
              f"β={beta:.2f}", f"a={beta / (alpha + beta):.2f}",
              f"worst={worst:.3f}")


ALL = {1: exercise_1, 4: exercise_4, 5: exercise_5, 6: exercise_6,
       7: exercise_7, 8: exercise_8}

if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]] or ALL:
        ALL[n]()
