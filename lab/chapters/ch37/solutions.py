"""Solutions to Chapter 37's exercises that need running.

    python solutions.py       # from the lab/chapters/ch37 folder

If the run folder does not exist, it runs the whole pipeline first (about ten minutes).
"""
import shutil
import tempfile
from pathlib import Path

import torch

import pipeline as PL

P, Cp = PL.P, PL.Cp
RUN = PL.ROOT / "run"
STEPS = PL.ROOT / "steps"


def exercise_4():
    for s in PL.STAGES:
        code = PL.code_of(s["entry"])
        print("Exercise 4:", s["name"], len(code), "ch16/modern.py" in code)


def exercise_5():
    PL.run(RUN, log=lambda *a: None)
    (RUN / "evaluate.json").unlink()
    ran = []
    PL.run(RUN, log=lambda name, what, *rest: ran.append((name, what)))
    print("Exercise 5:", [n for n, w in ran if w == "ran"])


def hidden(stages=PL.STAGES):
    """Stages that import the tokenizer but do not list its file among their inputs."""
    out = []
    for s in stages:
        uses = "ch24/chat.py" in PL.code_of(s["entry"])
        says = any(n.endswith("merges.json") for n in s["inputs"])
        if uses and not says:
            out.append(s["name"])
    return out


def exercise_6():
    print("Exercise 6:", hidden())


def weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def exercise_7(marks=(0, 1, 10, 100, 1000)):
    """We save the weights after a number of steps, to compare them with another machine."""
    STEPS.mkdir(parents=True, exist_ok=True)
    tokens = Cp.read("train")
    for n in marks:
        state = P.fresh(2026)
        if n:
            with tempfile.TemporaryDirectory() as tmp:
                P.pretrain(state, tokens, Path(tmp), stop_at=n)
        path = STEPS / f"step{n}.pt"
        torch.save(weights(state["model"]), path)
        print("Exercise 7:", n, PL.sha(path)[:16])


def compare(mine, theirs):
    """The largest absolute difference between two matching weights in two files."""
    a = torch.load(mine, weights_only=True)
    b = torch.load(theirs, weights_only=True)
    return max((a[k] - b[k]).abs().max().item() for k in a)


def exercise_8(n=50):
    tokens = Cp.read("train")
    keep = torch.get_num_threads()
    found = {}
    try:
        for threads in (keep, 1):
            torch.set_num_threads(threads)
            state = P.fresh(2026)
            with tempfile.TemporaryDirectory() as tmp:
                P.pretrain(state, tokens, Path(tmp), stop_at=n)
            found[threads] = weights(state["model"])
    finally:
        torch.set_num_threads(keep)
    a, b = found[keep], found[1]
    diff = max((a[k] - b[k]).abs().max().item() for k in a)
    print("Exercise 8:", keep, diff == 0.0, diff)


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
