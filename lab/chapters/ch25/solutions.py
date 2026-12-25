"""Solutions to Chapter 25's programming exercises. Try on your own before reading.

    python solutions.py       # from the lab/chapters/ch25 folder, after sft.py or after the text

It takes a few minutes: Exercises 6, 7 and 8 fine-tune again.
"""
import collections
import math
import random
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft as S  # noqa: E402
import corpus  # noqa: E402
from monitor import chunk_batches  # noqa: E402

SPLITS = S.I.build()
VAL = S.encode_all(SPLITS["val"])
EX = S.LAB / "data/sft_ex"


def model():
    return S.load_sft(S.OUT / "best.pt")


def exercise_4():
    """The right answers on validation for each language."""
    m = model()
    right = collections.Counter()
    total = collections.Counter()
    for r in SPLITS["val"]:
        text, _ = S.answer(m, r["messages"][:-1])
        right[r["lang"]] += text == r["messages"][-1]["content"]
        total[r["lang"]] += 1
    return {k: (right[k], total[k]) for k in total}


def exercise_5(n=60, seed=1):
    """The larger of two numbers, with numbers from 20 to 99: right, or always the second?"""
    m = model()
    rng = random.Random(seed)
    right = second = 0
    for i in range(n):
        a, b = rng.sample(range(20, 100), 2)
        lang = ("ar", "en")[i % 2]
        q = S.I.PROMPTS["max"][i % 2].format(a=a, b=b)
        text, _ = S.answer(m, [{"role": "user", "content": q}])
        right += text == str(max(a, b))
        second += text == str(b)
    return right, second, n


def finetune_replay(model, train, val, lr=S.LR, epochs=S.EPOCHS,
                    seed=2026):
    """finetune, with a batch of web text at each step whose loss is added."""
    torch.manual_seed(seed)
    opt = S.AdamW(model.parameters(), lr=lr)
    total = epochs * math.ceil(len(train) / S.BATCH)
    web = chunk_batches(S.read("train"), 128, 4, seed=seed, shift=True)
    step, best = 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in S.batches(train, S.BATCH, seed + epoch):
            step += 1
            opt.lr = S.lr_at(step, total, S.WARMUP, lr, lr / 10)
            scores = model(x)
            loss = torch.nn.functional.cross_entropy(
                scores.reshape(-1, scores.shape[-1]), y.reshape(-1),
                ignore_index=S.C.IGNORE)
            try:
                wx, wy = next(web)
            except StopIteration:
                web = chunk_batches(S.read("train"), 128, 4,
                                    seed=seed + step, shift=True)
                wx, wy = next(web)
            ws = model(wx)
            loss = loss + torch.nn.functional.cross_entropy(
                ws.reshape(-1, ws.shape[-1]), wy.reshape(-1),
                ignore_index=S.C.IGNORE)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        row = {"epoch": epoch, "val": S.val_loss(model, val),
               **S.web_loss(model)}
        if best is None or row["val"] < best["val"]:
            best = row
    return best


def exercise_6():
    best = finetune_replay(S.base(), S.encode_all(SPLITS["train"]), VAL)
    return best["epoch"], round(best["val"], 3), round(
        (best["ar"] + best["en"]) / 2, 2)


def frequent_words(lang, n):
    """The most common words of the Chapter 23 training text, other than the list's words."""
    known = {w for pair in S.I.WORDS for w in pair}
    kept, _ = corpus.clean(corpus.load(lang), lang)
    pattern = r"[\u0621-\u064A]{3,8}" if lang == "ar" else r"\b[a-z]{3,8}\b"
    counts = collections.Counter(
        w for d in kept if corpus.split_of(d["id"]) == "train"
        for w in re.findall(pattern, d["text"]))
    return [w for w, _ in counts.most_common(n + 50) if w not in known][:n]


def exercise_7():
    """Copying alone, with a thousand extra words, for sixty epochs."""
    extra = []
    for k, lang in enumerate(("ar", "en")):
        for w in frequent_words(lang, 500):
            q = S.I.PROMPTS["copy"][k].format(w=w)
            extra.append(S.I.record("copy", f"wide-{lang}-{w}", lang,
                                    S.I.chat(q, w)))
    train = [r for r in SPLITS["train"] if r["task"] == "copy"] + extra
    val = [r for r in SPLITS["val"] if r["task"] == "copy"]
    out = EX / "copy"
    history = S.finetune(S.base(), S.encode_all(train), S.encode_all(val),
                         epochs=60, lr=1e-3, out=out)
    best = S.load_sft(out / "best.pt")
    seen = S.accuracy(best, train[:200])["copy"][0]
    new = S.accuracy(best, val)["copy"][0]
    epoch = min(history, key=lambda row: row["val"])["epoch"]
    return len(train), seen, new, epoch


def exercise_8():
    """Three seeds for each rate: the best reply loss."""
    out = {}
    for lr in (3e-4, 1e-3):
        out[lr] = [round(min(S.finetune(
            S.base(), S.encode_all(SPLITS["train"]), VAL, lr=lr,
            seed=seed), key=lambda r: r["val"])["val"], 3)
            for seed in (2026, 2027, 2028)]
    return out


if __name__ == "__main__":
    for i, f in [(4, exercise_4), (5, exercise_5), (6, exercise_6),
                 (7, exercise_7), (8, exercise_8)]:
        print(f"{i}:", f(), flush=True)
