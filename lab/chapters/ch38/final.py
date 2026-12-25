"""The final pretraining from Chapter 38, as written in the text.

    python final.py       # from the lab/chapters/ch38 folder

A model three and a half times larger, on the same data, with a plan that we write and freeze
before we start, and two new stages in Chapter 37's pipeline.
"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch37")]
import pipeline as PL  # noqa: E402

P, Cp, H = PL.P, PL.Cp, PL.H
BIG = dict(P.CFG, d=128, n_heads=4, n_kv=2, f=344, L=4)
PILOT_STEPS, PILOT_LRS = 300, (1e-3, 3e-3)


def fresh(cfg, seed=2026, lr=P.LR):
    """Like fresh from Chapter 23, but at the size we choose."""
    torch.manual_seed(seed)
    model = P.use_doc(P.build(cfg, seed))
    return {"model": model, "opt": P.AdamW(model.parameters(), lr=lr),
            "peak": lr, "seed": seed, "epoch": 1, "done": 0, "step": 0,
            "best": math.inf, "best_step": 0}


def count(cfg):
    return sum(p.numel() for p in P.build(cfg).parameters())


def per_step(cfg, tokens, steps=20):
    """Milliseconds per training step, after a first step that we do not count."""
    state = fresh(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        P.pretrain(state, tokens, Path(tmp), stop_at=1)
        t0 = time.perf_counter()
        P.pretrain(state, tokens, Path(tmp), stop_at=1 + steps)
    return (time.perf_counter() - t0) / steps * 1000


def run_pilot(root, params):
    """A few steps at each learning rate, and we choose the lowest validation loss at their end."""
    tokens = Cp.read("train", out=root / "tokens")
    found = {}
    for lr in params["lrs"]:
        state = fresh(params["cfg"], params["seed"], lr)
        with tempfile.TemporaryDirectory() as tmp:
            P.pretrain(state, tokens, Path(tmp), stop_at=params["steps"])
        val = P.val_losses(state["model"])
        found[str(lr)] = (val["ar"] + val["en"]) / 2
    best = min(found, key=found.get)
    out = {"val": found, "lr": float(best)}
    (root / "pilot.json").write_text(json.dumps(out, indent=1,
                                                sort_keys=True))


def run_big(root, params):
    """The full training with the plan, and the learning rate that the survey chose."""
    lr = json.loads((root / "pilot.json").read_text())["lr"]
    tokens = Cp.read("train", out=root / "tokens")
    state = fresh(params["cfg"], params["seed"], lr)
    P.pretrain(state, tokens, root / "big", epochs=params["epochs"])


STAGES = [
    {"name": "pilot", "entry": "ch38/final.py", "run": run_pilot,
     "params": {"cfg": BIG, "seed": 2026, "steps": PILOT_STEPS,
                "lrs": list(PILOT_LRS)},
     "inputs": ["tokens/train.bin", "data/web_tokens/ar_val.bin",
                "data/web_tokens/en_val.bin"],
     "outputs": ["pilot.json"]},
    {"name": "big", "entry": "ch38/final.py", "run": run_big,
     "params": {"cfg": BIG, "seed": 2026, "epochs": 2},
     "inputs": ["tokens/train.bin", "pilot.json",
                "data/web_tokens/ar_val.bin",
                "data/web_tokens/en_val.bin"],
     "outputs": ["big/best.pt", "big/log.csv"]},
]


def load_big(root, cfg=BIG):
    model = P.use_doc(P.build(cfg))
    model.load_state_dict(torch.load(root / "big/best.pt",
                                     weights_only=True))
    return model.eval()


def read_log(path):
    """The validation rows from the training log: the step, Arabic and English."""
    rows = []
    for row in P.read_log(path):
        if row.get("ar") not in (None, ""):
            rows.append((int(row["step"]), float(row["ar"]),
                         float(row["en"])))
    return rows


if __name__ == "__main__":
    root = PL.ROOT / "run"
    PL.run(root, PL.STAGES + STAGES)
    print(read_log(root / "big/log.csv")[-1])
