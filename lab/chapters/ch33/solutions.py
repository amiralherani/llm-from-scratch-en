"""Solutions to Chapter 33's exercises that need running.

    python solutions.py       # from the lab/chapters/ch33 folder

The numbers differ slightly from one machine to another, and the times more so.
"""
import torch

import spec as P

K, D, S, C = P.K, P.D, P.S, P.C
BASE = S.load_model(S.RUNS / "best.pt").eval()
TRAIN = [int(x) for x in S.read("train")]
COUNTS = P.bigram_counts(TRAIN)
BIGRAM = P.Bigram(COUNTS)
DOCS = D.openings("ar")


class Trigram:
    """Guesses from the last two tokens, and falls back to the bigram when it has not seen the pair."""

    def __init__(self, tokens, fallback):
        seen = {}
        for a, b, c in zip(tokens, tokens[1:], tokens[2:]):
            row = seen.setdefault((a, b), {})
            row[c] = row.get(c, 0) + 1
        self.best = {k: max(v, key=v.get) for k, v in seen.items()}
        self.fallback = fallback.best

    def propose(self, ids, k):
        out = []
        for _ in range(k):
            a, b = (ids + out)[-2:]
            out.append(self.best.get((a, b), self.fallback[b]))
        return out


def exercise_4():
    tri = Trigram(TRAIN, BIGRAM)
    for name, draft in (("bigram", BIGRAM), ("trigram", tri)):
        same, per_call, speed = P.race(BASE, lambda: draft, DOCS, 4)
        print("Exercise 4:", name, same, round(per_call, 2), round(speed, 2))


class TopBigram(P.Bigram):
    """The bigram table, but q over the k tokens that came most often after the last one."""

    def __init__(self, counts, k=5):
        super().__init__(counts)
        self.k = k

    def q(self, prev):
        row = self.counts[prev].double()
        top = row.topk(self.k).indices
        out = torch.zeros_like(row)
        out[top] = row[top]
        return out / out.sum()


def per_call_sampled(draft, mode):
    made = calls = 0
    for i, (prompt, _) in enumerate(DOCS):
        g = torch.Generator().manual_seed(2026 + i)
        out, _, c = P.speculative_sample(BASE, draft, prompt, 64, g,
                                         **mode)
        made, calls = made + len(out), calls + c
    return made / calls


def exercise_5():
    mode = D.MODES["k5"]
    for name, draft in (("all", BIGRAM), ("top5", TopBigram(COUNTS))):
        print("Exercise 5:", name, round(per_call_sampled(draft, mode), 2))


def exercise_6():
    sft = S.load_sft().eval()
    chats = [C.encode_chat(r["messages"], S.ENC)[0]
             for r in S.I.build()["train"]]
    pairs = [t for ids in chats for t in ids]
    draft = P.Bigram(P.bigram_counts(pairs, V=C.V_CHAT))
    same = made = calls = 0
    val = S.I.build()["val"]
    for r in val:
        prompt = D.ask(r)
        ref, _ = K.generate_cached(sft, prompt, 12, temperature=0)
        out, _, c = P.speculative(sft, draft, prompt, 12)
        same, made, calls = same + (out == ref), made + len(out), \
            calls + c
    print("Exercise 6:", same, len(val), round(made / calls, 2),
          round(made / len(val), 1))


def exercise_7(n_docs=300):
    t = TRAIN
    starts = [i for i, x in enumerate(t) if x == C.BOS][:n_docs]
    made = []
    for i in starts:
        prompt = t[i:i + 24]
        out, _ = K.generate_cached(BASE, prompt, 64, temperature=0)
        made += prompt[-1:] + out
    own = P.Bigram(P.bigram_counts(made))
    for name, draft in (("human", BIGRAM), ("own", own)):
        same, per_call, speed = P.race(BASE, lambda: draft, DOCS, 4)
        print("Exercise 7:", name, same, round(per_call, 2), round(speed, 2))


def exercise_8():
    keep = P.truncate
    P.truncate = lambda cache, n: None
    same = broke = 0
    try:
        for prompt, _ in DOCS:
            ref, _ = K.generate_cached(BASE, prompt, 64, temperature=0)
            try:
                out, _, _ = P.speculative(BASE, BIGRAM, prompt, 64)
                same += out == ref
            except (RuntimeError, IndexError):
                broke += 1
    finally:
        P.truncate = keep
    print("Exercise 8:", same, broke, len(DOCS))


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
