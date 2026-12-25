"""Solutions to Chapter 34's exercises that need running.

    python solutions.py       # from the lab/chapters/ch34 folder

The numbers differ from one machine to another, because each machine trained its own models.
"""
import collections
import random
import statistics
import time

import torch

import harness as H
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

E, S, R, I, C, Q = H.E, H.S, H.R, H.I, H.C, H.Q
SP, K, D, P = H.SP, H.K, H.D, H.P
HELDOUT = H.load_heldout()
MODELS = E.load_models()
MODELS["grpo4"] = Q.quantized(MODELS["grpo"], 4, 32)
THIRD = {"add": (ar("ijma' {a} wa-{b}."), "Add {a} and {b}."),
         "next": (ar("ma alladhi ba'd {a}?"), "What comes right after {a}?"),
         "max": (ar("ikhtar al-akbar: {a}, {b}"), "Pick the larger: {a}, {b}"),
         "copy": (ar("insakh: {w}"), "Copy: {w}"),
         "translate": (ar("bil-injliziya, {w} hiya"), "In Arabic, {w} is")}


def both_languages(rows):
    """The number of groups in which the model got both questions right, in the two languages."""
    groups = collections.defaultdict(list)
    for x in rows.values():
        groups[x["group"]].append(x["greedy"])
    return sum(all(v) for v in groups.values())


def exercise_4():
    for name, m in MODELS.items():
        if name == "base":
            continue
        rows = H.run(m, HELDOUT)
        print("Exercise 4:", name, sum(x["greedy"] for x in rows.values()),
              both_languages(rows))


def doc_bits(model, tokens, table):
    """The bits per byte for each document on its own, with windows of 128 inside it."""
    t = [int(x) for x in tokens]
    starts = [i for i, x in enumerate(t) if x == C.BOS] + [len(t)]
    out = []
    with torch.no_grad():
        for a, b in zip(starts, starts[1:]):
            doc, nats, size = t[a:b], 0.0, 0
            for i in range(0, len(doc) - 1, 128):
                x = torch.tensor([doc[i:i + 128]])
                y = torch.tensor(doc[i + 1:i + 129])
                scores = model(x)[0, :len(y)].double()
                logp = torch.log_softmax(scores, -1)
                nats -= logp.gather(1, y.unsqueeze(1)).sum().item()
                size += sum(len(table.get(v, b"")) for v in y.tolist())
            if size >= 200:
                out.append(nats / 0.6931471805599453 / size)
    return out


def exercise_5():
    table = P.build_table(P.load_merges())
    for lang in ("ar", "en"):
        bits = doc_bits(MODELS["base"], S.read(f"{lang}_test"), table)
        print("Exercise 5:", lang, len(bits), round(min(bits), 2),
              round(statistics.median(bits), 2), round(max(bits), 2))


def exercise_6():
    chats = [C.encode_chat(r["messages"], S.ENC)[0]
             for r in I.build()["train"]]
    draft = SP.Bigram(SP.bigram_counts([t for c in chats for t in c],
                                       V=C.V_CHAT))
    grpo = MODELS["grpo"]
    same = 0
    for r in HELDOUT:
        ref, _ = K.generate_cached(grpo, D.ask(r), 12, temperature=0)
        same += SP.speculative(grpo, draft, D.ask(r), 12)[0] == ref
    t0 = time.perf_counter()
    for r in HELDOUT:
        SP.speculative(grpo, draft, D.ask(r), 12)
    ms = (time.perf_counter() - t0) / len(HELDOUT) * 1000
    alone = H.cost(grpo, HELDOUT)
    print("Exercise 6:", same, len(HELDOUT), round(alone, 2), round(ms, 2))


def reword(r, templates):
    """The same question with other wording: the numbers or the word itself."""
    q = r["messages"][-2]["content"]
    k = 0 if r["lang"] == "ar" else 1
    nums = R.numbers_in(q)
    if r["task"] in ("add", "max"):
        text = templates[r["task"]][k].format(a=nums[0], b=nums[1])
    elif r["task"] == "next":
        text = templates["next"][k].format(a=nums[0])
    else:
        text = templates[r["task"]][k].format(w=q.split(": ")[-1])
    out = dict(r, id=r["id"] + "-w", messages=[
        {"role": "user", "content": text}, r["messages"][-1]])
    return out


def exercise_7():
    third = [reword(r, THIRD) for r in HELDOUT]
    digest = H.freeze(third, H.OUT / "third")
    old = [r["messages"][-2]["content"]
           for part in I.build().values() for r in part]
    found = H.nearest(third, old)
    print("Exercise 7:", digest[:16], sum(s for s, _ in found),
          round(max(j for _, j in found), 2))
    for name in ("sft", "dpo", "more", "grpo"):
        rows = H.run(MODELS[name], third)
        print("Exercise 7:", name, sum(x["greedy"] for x in rows.values()),
              sum(H.echo(r) for r in third))


def exercise_8(seed=2026):
    splits = I.build()
    tasks = [r for r in splits["train"] if r["task"] in H.NEW]
    both = splits["train"] + [reword(r, H.NEW) for r in tasks]
    random.Random(seed).shuffle(both)
    model = S.load_sft()
    S.finetune(model, S.encode_all(both), S.encode_all(splits["val"]),
               epochs=1)
    model.eval()
    rows = H.run(model, HELDOUT)
    old = H.run(model, splits["test"])
    print("Exercise 8:", sum(x["greedy"] for x in rows.values()),
          sum(x["greedy"] for x in old.values()))


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
