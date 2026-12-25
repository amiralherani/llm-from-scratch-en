"""Solutions to Chapter 24's programming exercises. Try on your own before reading.

    python solutions.py       # from the lab/chapters/ch24 folder, after Chapter 23
"""
import collections
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat as C  # noqa: E402
import instructions as I  # noqa: E402
from pretrain import RUNS, load_model  # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

MERGES = C.load_merges()
ENC = C.Encoder(MERGES)
SPLITS = I.build()


def exercise_4():
    """No group in two splits, every group in both languages, and the share of replies for each task."""
    groups = {name: {r["group"] for r in rs} for name, rs in SPLITS.items()}
    shared = (groups["train"] & groups["val"]) | (groups["train"]
                                                  & groups["test"]) | (
        groups["val"] & groups["test"])
    langs = collections.defaultdict(set)
    for rs in SPLITS.values():
        for r in rs:
            langs[r["group"]].add(r["lang"])
    both = all(v == {"ar", "en"} for v in langs.values())
    share = collections.defaultdict(lambda: [0, 0])
    for r in SPLITS["train"]:
        ids, learn = C.encode_chat(r["messages"], ENC)
        share[r["task"]][0] += sum(learn)
        share[r["task"]][1] += len(ids)
    return len(shared), both, {t: round(a / b, 3)
                               for t, (a, b) in share.items()}


HEADERS = {r: ENC(f"[{r}]\n") for r in C.ROLE_ID}


def encode_text_headers(messages):
    ids = [C.BOS]
    for m in messages:
        ids += HEADERS[m["role"]] + ENC(m["content"]) + [C.EOS]
    return ids


def exercise_5():
    """How many tokens the text headers add in the training split."""
    special = sum(len(C.encode_chat(r["messages"], ENC)[0])
                  for r in SPLITS["train"])
    text = sum(len(encode_text_headers(r["messages"]))
               for r in SPLITS["train"])
    return special, text, round(text / special, 2)


def base_model():
    return C.add_tokens(load_model(RUNS / "best.pt"), 3)


def exercise_6():
    """The outputs for the short conversation alone, and with it in a batch: the largest difference."""
    model = base_model().eval()
    short = C.encode_chat(SPLITS["val"][0]["messages"], ENC)
    long = max((C.encode_chat(r["messages"], ENC) for r in SPLITS["train"]),
               key=lambda e: len(e[0]))
    x, _ = C.collate([short, long])
    n = len(short[0]) - 1
    with torch.no_grad():
        batch = model(x)[0, :n]
        alone = model(torch.tensor([short[0][:-1]]))[0]
    return n, x.shape[1], (batch - alone).abs().max().item()


def random_tokens(model, n, std=0.02, seed=2026):
    """add_tokens with random initialization instead of the mean."""
    C.add_tokens(model, n)
    g = torch.Generator().manual_seed(seed)
    V = model.emb.weight.shape[0] - n
    with torch.no_grad():
        for w in (model.emb.weight, model.head.weight):
            w[V:] = torch.randn(n, w.shape[1], generator=g) * std
    return model


def exercise_7():
    """The mean against random: the probability of the new tokens and the reply loss."""
    text = torch.tensor([[C.BOS] + ENC(ar("tu'add al-miyah min ahamm"))])
    x, y = C.collate([C.encode_chat(r["messages"], ENC)
                      for r in SPLITS["val"]])
    out = {}
    for name, make in (("mean", base_model),
                       ("random", lambda: random_tokens(
                           load_model(RUNS / "best.pt"), 3))):
        model = make().eval()
        with torch.no_grad():
            p = torch.softmax(model(text)[0, -1], dim=0)[2048:]
        out[name] = (f"{p.max().item():.1e}",
                     round(C.assistant_loss(model, x, y), 3))
    return out


def count_words():
    """The sixth task: how many words are in the sentence? In both languages, in one group."""
    out = []
    words = I.WORDS
    for i in range(60):
        n = 2 + i % 4
        pick = [words[(i * 7 + k * 11) % len(words)] for k in range(n)]
        group = f"count-{i}"
        for k, lang in enumerate(("ar", "en")):
            sentence = " ".join(p[k] for p in pick)
            q = (ar("kam kalima fi hadhihi al-jumla: {s}?"),
                 "How many words are in this sentence: {s}?")[k]
            out.append(I.record("count", group, lang,
                                I.chat(q.format(s=sentence), str(n))))
    return out


def exercise_8():
    records = count_words()
    same = all(C.decode_chat(C.encode_chat(r["messages"], ENC)[0], MERGES)
               == r["messages"] for r in records)
    by = collections.defaultdict(set)
    for r in records:
        by[r["group"]].add(I.split_of(r["group"]))
    one_split = all(len(v) == 1 for v in by.values())
    counts = collections.Counter(I.split_of(r["group"]) for r in records)
    return len(records), same, one_split, dict(counts)


if __name__ == "__main__":
    for i, f in [(4, exercise_4), (5, exercise_5), (6, exercise_6),
                 (7, exercise_7), (8, exercise_8)]:
        print(f"{i}:", f(), flush=True)
