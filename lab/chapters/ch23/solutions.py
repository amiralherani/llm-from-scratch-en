"""Solutions to Chapter 23's programming exercises. Try on your own before reading.

    python solutions.py       # from the lab/chapters/ch23 folder, after corpus.py and pretrain.py

It takes about three times as long as pretrain.py: Exercises 7 and 8 train again.
"""
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch03"))
import corpus as C  # noqa: E402
import pretrain as P  # noqa: E402
from mini_batch import MERGES as OLD  # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

OUT = C.LAB / "data/pretrain_ex"


def exercise_4():
    """How many Arabic documents each threshold removes, and how many of those between 0.7 and 0.9 are from Wikipedia."""
    docs = C.load("ar")
    ratios = [C.script_ratio(d["text"], "ar") for d in docs]
    counts = {t: sum(r < t for r in ratios) for t in (0.5, 0.7, 0.9)}
    between = [d for d, r in zip(docs, ratios) if 0.7 <= r < 0.9]
    wiki = sum("wikipedia.org" in d["url"] for d in between)
    return counts, len(between), wiki, between[0]["text"].splitlines()[0]


def val_texts(lang, n=10):
    kept, _ = C.clean(C.load(lang), lang)
    return [d["text"] for d in kept if C.split_of(d["id"]) == "val"][:n]


def exercise_5():
    """A new tokenizer of 768 on the same corpus, against the old one and the new one of 2048."""
    kept = {lang: C.clean(C.load(lang), lang)[0] for lang in C.SOURCES}
    train = [t for lang in C.SOURCES for t in C.sample(
        [d for d in kept[lang] if C.split_of(d["id"]) == "train"],
        1_000_000)]
    small = C.Encoder(C.train_tokenizer(train, 768))
    big = C.Encoder(C.load_merges())
    out = {}
    for lang in C.SOURCES:
        val = val_texts(lang)
        out[lang] = tuple(round(C.chars_per_token(val, f), 2) for f in (
            lambda t: C.encode(t, OLD), small, big))
    return out


def exercise_6(prompt=ar("tu'add al-miyah")):
    model = P.load_model(P.RUNS / "best.pt")
    merges = C.load_merges()
    return {t: P.generate(model, merges, prompt, temperature=t)
            for t in (0.3, 0.8, 1.5)}


def language_switches(seeds=(1, 2)):
    """How many samples switch to the other language, from the first three words of twenty validation documents."""
    model = P.load_model(P.RUNS / "best.pt")
    merges = C.load_merges()
    other = {"ar": r"[A-Za-z]{3,}", "en": r"[\u0621-\u064A]{2,}"}
    out = {}
    for lang in C.SOURCES:
        prompts = [" ".join(t.split()[:3]) for t in val_texts(lang, 20)]
        hits = sum(bool(re.search(other[lang], P.generate(
            model, merges, p, seed=s)[len(p):]))
            for p in prompts for s in seeds)
        out[lang] = (hits, len(prompts) * len(seeds))
    return out


def exercise_7():
    """We stop at 1000, read last.pt, continue, and compare with the run in one go."""
    tokens = C.read("train")
    out = OUT / "resume"
    P.pretrain(P.fresh(), tokens, out, stop_at=1000)
    state = P.pretrain(P.load(out / "last.pt"), tokens, out)
    whole = torch.load(P.RUNS / "last.pt", weights_only=True)["model"]
    mine = state["model"].state_dict()
    return state["step"], all(torch.equal(w, mine[k])
                              for k, w in whole.items())


def exercise_8():
    """One epoch, with the schedule ending at its end."""
    state = P.pretrain(P.fresh(), C.read("train"), OUT / "one", epochs=1)
    v = P.val_losses(state["model"])
    return state["step"], {k: round(x, 3) for k, x in v.items()}


if __name__ == "__main__":
    print("6b:", language_switches(), flush=True)
    for i, f in [(4, exercise_4), (5, exercise_5), (6, exercise_6),
                 (7, exercise_7), (8, exercise_8)]:
        print(f"{i}:", f(), flush=True)
