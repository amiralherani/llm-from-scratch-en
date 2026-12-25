"""The evaluation harness from Chapter 34, as written in the text.

    python harness.py       # from the lab/chapters/ch34 folder

It builds a new set of questions and freezes it, then measures all the models in one way.
"""
import collections
import hashlib
import json
import math
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / c) for c in ("ch23", "ch29", "ch31", "ch32",
                                       "ch33")]
import evaluate as E  # noqa: E402
import pretrain as P  # noqa: E402
import quant as Q  # noqa: E402
import spec as SP  # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

S, R, I, C = E.S, E.R, E.I, E.C
K, D = SP.K, SP.D
OUT = S.LAB / "data/heldout34"
HASH = ("c30414519397ad9c76c4c3a2699f7919"
        "d7b1ea19a632ec31894d434520f66be1")
IGNORE = -100

NEW = {"add": (ar("ma majmu' {a} wa-{b}?"), "What is the sum of {a} and {b}?"),
       "next": (ar("ayy 'adad yali {a}?"), "Which number follows {a}?"),
       "max": (ar("ma al-akbar min al-'adadayn {a} wa-{b}?"),
               "Which number is bigger, {a} or {b}?"),
       "copy": (ar("a'id kitabat hadhihi al-kalima: {w}"),
                "Write this word again: {w}"),
       "translate": (ar("ma ma'na {w} bil-injliziya?"),
                     "What is {w} in Arabic?")}
STATE = {"right": "correct", "wrong": "incorrect", "format": "invalid",
         "did not stop": "incomplete"}


def item(task, group, lang, question, answer):
    return {"id": f"{group}-{lang}", "group": group, "task": task,
            "lang": lang, "source": "authored-ch34",
            "license": I.LICENSE,
            "messages": [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer}]}


def build_heldout(n=12, seed=34):
    """For each task, n groups with new wording, and for each group a question in each language."""
    rng, out = random.Random(seed), []
    adds = rng.sample([(a, b) for a in range(10) for b in range(10)], n)
    for a, b in adds:
        for k, lang in enumerate(("ar", "en")):
            q = NEW["add"][k].format(a=a, b=b)
            out.append(item("add", f"h34-add-{a}-{b}", lang, q,
                            str(a + b)))
    for a in rng.sample(range(99), n):
        for k, lang in enumerate(("ar", "en")):
            q = NEW["next"][k].format(a=a)
            out.append(item("next", f"h34-next-{a}", lang, q,
                            str(a + 1)))
    pairs = rng.sample([(a, b) for a in range(15) for b in range(15)
                        if a != b], n)
    for a, b in pairs:
        for k, lang in enumerate(("ar", "en")):
            q = NEW["max"][k].format(a=a, b=b)
            out.append(item("max", f"h34-max-{a}-{b}", lang, q,
                            str(max(a, b))))
    for task in ("copy", "translate"):
        for ar, en in rng.sample(I.WORDS, n):
            for k, (lang, w) in enumerate((("ar", ar), ("en", en))):
                q = NEW[task][k].format(w=w)
                other = en if lang == "ar" else ar
                a = w if task == "copy" else other
                out.append(item(task, f"h34-{task}-{en}", lang, q, a))
    return out


def freeze(records, out=OUT):
    """Write the set once, and return its hash."""
    out.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True)
                   + "\n" for r in records)
    path = out / "heldout.jsonl"
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_heldout(out=OUT):
    """Read the set, and reject it if a single byte changed."""
    data = (out / "heldout.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != HASH:
        raise ValueError("the test set changed after it was frozen")
    return [json.loads(line) for line in data.decode().splitlines()]


def norm(text):
    """One form for the text: NFKC, lowercase, single spaces."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def trigrams(text):
    t = norm(text)
    return {t[i:i + 3] for i in range(len(t) - 2)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def nearest(records, old):
    """Per new question: exact old match?, and closest similarity."""
    old_norm = {norm(q) for q in old}
    old_tri = [trigrams(q) for q in old]
    out = []
    for r in records:
        q = r["messages"][-2]["content"]
        t = trigrams(q)
        out.append((norm(q) in old_norm,
                    max(jaccard(t, o) for o in old_tri)))
    return out


def fact(r):
    """What is asked, minus phrasing: task, numbers or word, answer."""
    q, a = r["messages"][-2]["content"], r["messages"][-1]["content"]
    if r["task"] in ("add", "next", "max"):
        return r["task"], tuple(R.numbers_in(q)), a
    return r["task"], r["lang"], a


def run(model, records, n_new=12):
    """Per question: the state, the score, and the new tokens."""
    rows = {}
    for r in records:
        out, why = K.generate_cached(model, D.ask(r), n_new,
                                     temperature=0)
        text, ended = D.as_reply(out, why)
        score, reason = R.verify(r, text, ended)
        rows[E.key_of(r)] = {"task": r["task"], "lang": r["lang"],
                             "group": r["group"], "greedy": score,
                             "state": STATE[reason], "text": text,
                             "new": len(out)}
    return rows


def card(rows):
    """Count per state, accuracy over all, and correct per task."""
    states = collections.Counter(x["state"] for x in rows.values())
    tasks = collections.Counter()
    for x in rows.values():
        tasks[x["task"]] += x["greedy"]
    return states, sum(states.values()), dict(tasks)


def echo(record):
    """A baseline with no model: the first number, or the last word."""
    q = record["messages"][-2]["content"]
    nums = R.numbers_in(q)
    text = str(nums[0]) if nums else q.split()[-1].rstrip("\u061f?")
    return R.verify(record, text, True)[0]


def text_bits(model, tokens, table, limit=None):
    """Text loss in nats per token, and bits per byte, over windows."""
    model.eval()
    nats = count = size = 0
    with torch.no_grad():
        windows = P.chunk_batches(tokens, 128, size=32)
        for i, (x, y) in enumerate(windows):
            if limit is not None and i == limit:
                break
            logp = torch.log_softmax(model(x).double(), dim=-1)
            keep = y != IGNORE
            picked = logp.gather(-1, y.clamp(min=0).unsqueeze(-1))
            nats -= picked.squeeze(-1)[keep].sum().item()
            count += int(keep.sum())
            size += sum(len(table.get(t, b""))
                        for t in y[keep].tolist())
    return nats / count, nats / math.log(2) / size, count / size


def bigram_bits(counts, tokens, table, alpha=0.1):
    """The same for a bigram table, smoothed by alpha so that no probability is zero."""
    t = torch.as_tensor([int(x) for x in tokens], dtype=torch.long)
    prev, nxt = t[:-1], t[1:]
    keep = nxt != C.BOS
    prev, nxt = prev[keep], nxt[keep]
    V = counts.shape[1]
    row = counts[prev].double()
    p = (row.gather(1, nxt.unsqueeze(1)).squeeze(1) + alpha) / \
        (row.sum(1) + alpha * V)
    nats = -p.log().sum().item()
    size = sum(len(table.get(x, b"")) for x in nxt.tolist())
    return nats / len(nxt), nats / math.log(2) / size, len(nxt) / size


def cost(model, records, n_new=12, reps=2):
    """The time for each answer in milliseconds, and the size in bytes in float32."""
    t0 = time.perf_counter()
    for _ in range(reps):
        for r in records:
            K.generate_cached(model, D.ask(r), n_new, temperature=0)
    ms = (time.perf_counter() - t0) / reps / len(records) * 1000
    return ms


if __name__ == "__main__":
    records = build_heldout()
    print(len(records), freeze(records))
