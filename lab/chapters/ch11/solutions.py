"""Solutions to Chapter 11's exercises that need code: 4 to 8.

    python solutions.py        # from the lab/chapters/ch11 folder
"""
import math

import torch

from training import (BOS, EOS, MERGES, ClassicalLM, bigram, encode, fit,
                      init_small)
from mini_data import read_jsonl, remove_exact_duplicates, split_by_group
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json


def best_of(lr=3e-3, clip=1.0, wd_init=None):
    data = bigram.load_data()
    torch.manual_seed(2026)
    model = init_small(ClassicalLM())
    history, best, _ = fit(model, data, epochs=40, lr=lr, patience=3, clip=clip)
    return best, round(history[best][2], 2)


def exercise_4():
    """Learning rate: the best epoch and the best validation loss."""
    return {lr: best_of(lr=lr) for lr in (1e-3, 3e-3, 1e-2)}


def exercise_5():
    """No clipping: a limit so large that the gradient never reaches it."""
    return best_of(clip=1e9)


def exercise_6():
    """Shrinking one of the two embedding tables."""
    data = bigram.load_data()
    out = {}
    for which in ("pos", "emb"):
        torch.manual_seed(2026)
        model = ClassicalLM()
        torch.nn.init.normal_(getattr(model, which).weight, std=0.02)
        history, best, _ = fit(model, data, epochs=40, patience=3)
        out[which] = (best, round(history[best][2], 2))
    return out


def val_by_language(model):
    docs = read_jsonl(bigram.LAB / "project/data/ch02/corpus.jsonl")
    val = split_by_group(remove_exact_duplicates(docs))["val"]
    out = {}
    for lang in ("ar", "en"):
        seqs = [encode(d["text"], MERGES) for d in val if d["language"] == lang]
        out[lang] = round(bigram.evaluate(model, seqs), 2)
    return out


def exercise_7():
    """The validation loss for each language, for the transformer and for the bigram model."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    torch.manual_seed(2026)
    model = init_small(ClassicalLM())
    fit(model, data, patience=3)
    pair, _ = bigram.train(data, epochs=6)
    return {"transformer": val_by_language(model), "bigram": val_by_language(pair)}, model


@torch.no_grad()
def sentence_nll(model, text):
    ids = [BOS] + encode(text, MERGES) + [EOS]
    x, y = torch.tensor([ids[:-1]]), torch.tensor([ids[1:]])
    s, n = bigram.nll(model(x), y)
    return s.item() / n


def exercise_8(model):
    pairs = [(ar("yata'allam al-namudhaj min al-bayanat."), ar("al-bayanat. min al-namudhaj yata'allam")),
             ("The model learns from data.", "data. from learns model The")]
    return [(round(sentence_nll(model, a), 2), round(sentence_nll(model, b), 2)) for a, b in pairs]


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    langs, model = exercise_7()
    print("7:", langs)
    print("8:", exercise_8(model))
