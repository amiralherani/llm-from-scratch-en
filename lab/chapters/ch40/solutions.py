"""Solutions to Chapter 40's exercises.

    python solutions.py      # from the lab/chapters/ch40 folder

It reads the release from data/pipeline/run/release, so run release.py first.
"""
import json
import shutil
import tempfile
from pathlib import Path

import torch

import release as RL
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

PL, A, H, E, P = RL.PL, RL.A, RL.H, RL.E, RL.P
R = H.R
ROOT = PL.ROOT / "run"
WORDS = (ar("majmu'"), "sum", "+", "plus")


def flipped(folder, name="model.pt"):
    """A copy of the release with one bit flipped in the middle of a file."""
    copy = Path(folder) / "release"
    shutil.copytree(RL.RELEASE, copy)
    data = bytearray((copy / name).read_bytes())
    data[len(data) // 2] ^= 1
    (copy / name).write_bytes(bytes(data))
    return copy


def exercise_4():
    held = H.load_heldout()
    before = H.run(RL.load_release(), held)
    with tempfile.TemporaryDirectory() as tmp:
        copy = flipped(tmp)
        cfg = json.loads((copy / "config.json").read_text("utf-8"))
        model = P.use_doc(P.build(cfg))
        state = torch.load(copy / "model.pt", weights_only=True)
        model.load_state_dict(state)
        good = torch.load(RL.RELEASE / "model.pt", weights_only=True)
        diff = [k for k in good if not torch.equal(good[k], state[k])]
        after = H.run(model.eval(), held)
    changed = sum(before[k]["text"] != after[k]["text"] for k in before)
    print("Exercise 4:", diff, changed)


def exercise_5():
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "release"
        shutil.copytree(RL.RELEASE, copy)
        card = json.loads((copy / "card.json").read_text("utf-8"))
        card["heldout"]["correct"] = 60
        (copy / "card.json").write_text(json.dumps(card),
                                        encoding="utf-8")
        print("Exercise 5:", RL.verify(copy))


def exercise_6():
    small = [dict(s, params={"size": "small", "seed": 2026})
             if s["name"] == "release" else s for s in RL.ALL]
    seen = []
    PL.run(ROOT, small, log=lambda *a: seen.append(a))
    card = json.loads((RL.RELEASE / "card.json").read_text("utf-8"))
    ran = [a[0] for a in seen if "skipped" not in a]
    print("Exercise 6:", ran, card["params"], card["heldout"]["correct"])
    PL.run(ROOT, RL.ALL, log=lambda *a: None)


def ask_with_tool(model, question):
    """If the question is an addition of two numbers, the program computes it; otherwise the model does."""
    nums = R.numbers_in(question)
    if len(nums) == 2 and any(w in question for w in WORDS):
        return str(nums[0] + nums[1])
    return RL.ask(model, question)


def exercise_7():
    model = RL.load_release()
    adds = [r for r in H.load_heldout() if r["task"] == "add"]
    plain = with_tool = 0
    for r in adds:
        q = r["messages"][-2]["content"]
        plain += R.verify(r, RL.ask(model, q), True)[0]
        with_tool += R.verify(r, ask_with_tool(model, q), True)[0]
    print("Exercise 7:", len(adds), plain, with_tool)


def lineage_ok(folder=RL.RELEASE, root=ROOT):
    card = json.loads((folder / "card.json").read_text("utf-8"))
    return [n for n, h in card["lineage"].items()
            if PL.sha(root / n) != h]


def exercise_8():
    print("Exercise 8:", lineage_ok())
    path = ROOT / "instructions/train.jsonl"
    keep = path.read_bytes()
    try:
        path.write_bytes(keep + b"\n")
        print("Exercise 8:", lineage_ok())
    finally:
        path.write_bytes(keep)
    print("Exercise 8:", lineage_ok())


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
