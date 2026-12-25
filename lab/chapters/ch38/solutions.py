"""Solutions to Chapter 38's exercises.

    python solutions.py      # from the lab/chapters/ch38 folder

It reads the pipeline's results from data/pipeline/run, so run final.py first.
Exercise 8 trains a third model: about ten minutes on an ordinary computer.
"""
import json
import math
import tempfile
from pathlib import Path

import torch

import final as F
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

PL, P, Cp, H = F.PL, F.P, F.Cp, F.H
ROOT = PL.ROOT / "run"
MID = dict(P.CFG, d=96, n_heads=4, n_kv=2, f=256, L=3)


def models():
    return {"base": P.load_model(PL.LAB / "data/pretrain/best.pt"),
            "big": F.load_big(ROOT)}


def exercise_1():
    cfg = dict(P.CFG, d=256, n_heads=8, n_kv=2, f=688, L=6)
    n = F.count(cfg)
    epochs = 20 * n / len(Cp.read("train"))
    print("Exercise 1:", n, round(epochs, 1))


def exercise_4():
    for name, path in (("base", PL.LAB / "data/pretrain/log.csv"),
                       ("big", ROOT / "big/log.csv")):
        rows = P.read_log(path)
        train = [r["loss"] for r in rows if "loss" in r][-200:]
        val = F.read_log(path)[-1]
        mean = sum(train) / len(train)
        print("Exercise 4:", name, round(mean, 3),
              round((val[1] + val[2]) / 2, 3))


def exercise_5():
    merges = P.load_merges()
    starts = [ar("kan ya ma kan"), ar("tu'add al-miyah"), "The history of",
              "Water is"]
    for name, m in models().items():
        for s in starts:
            print("Exercise 5:", name, P.generate(m, merges, s))


def doc_losses(model, tokens):
    """The mean loss for each document, in its order in the stream."""
    t = torch.as_tensor([int(x) for x in tokens], dtype=torch.long)
    doc = (t == P.BOS).cumsum(0)
    total = torch.zeros(int(doc.max()) + 1, dtype=torch.float64)
    count = torch.zeros_like(total)
    model.eval()
    with torch.no_grad():
        windows = P.chunk_batches(tokens, P.T, size=32)
        for j, (x, y) in enumerate(windows):
            logp = torch.log_softmax(model(x).double(), dim=-1)
            keep = y != H.IGNORE
            nll = -logp.gather(-1, y.clamp(min=0).unsqueeze(-1))[..., 0]
            rows = torch.arange(x.shape[0]) + j * 32
            pos = rows[:, None] * P.T + 1 + torch.arange(P.T)
            d = doc[pos][keep]
            total.index_add_(0, d, nll[keep])
            count.index_add_(0, d, torch.ones_like(nll[keep]))
    seen = count > 0
    return (total[seen] / count[seen]).tolist()


def exercise_6():
    ms = models()
    for lang in ("ar", "en"):
        toks = Cp.read(f"{lang}_val")
        a, b = (doc_losses(ms[k], toks) for k in ("base", "big"))
        wins = sum(y < x for x, y in zip(a, b))
        print("Exercise 6:", lang, wins, len(a))


def pilot(cfg, seed, out):
    found = {}
    tokens = Cp.read("train")
    for lr in F.PILOT_LRS:
        state = F.fresh(cfg, seed, lr)
        with tempfile.TemporaryDirectory() as tmp:
            P.pretrain(state, tokens, Path(tmp), stop_at=F.PILOT_STEPS)
        val = P.val_losses(state["model"])
        found[lr] = (val["ar"] + val["en"]) / 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({str(k): v for k, v in found.items()}))
    return min(found, key=found.get), found


def exercise_7():
    lr, found = pilot(F.BIG, 2027, PL.ROOT / "ex38/pilot2027.json")
    gap = abs(found[1e-3] - found[3e-3])
    print("Exercise 7:", lr, round(gap, 3))


def exercise_8():
    out = PL.ROOT / "ex38/mid"
    lr, _ = pilot(MID, 2026, PL.ROOT / "ex38/pilot_mid.json")
    if not (out / "best.pt").exists():
        state = F.fresh(MID, 2026, lr)
        P.pretrain(state, Cp.read("train"), out, epochs=2)
    best = min(F.read_log(out / "log.csv"), key=lambda r: r[1] + r[2])
    print("Exercise 8:", F.count(MID), lr, best[0],
          round(best[1], 3), round(best[2], 3))


if __name__ == "__main__":
    exercise_1()
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
