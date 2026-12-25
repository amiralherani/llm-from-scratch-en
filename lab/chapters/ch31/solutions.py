"""Solutions to Chapter 31's programming exercises. Try on your own before reading.

    python solutions.py       # from the lab/chapters/ch31 folder

It needs the weights of Chapters 23 and 25, and takes less than a minute.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cache as K  # noqa: E402

D, S, C = K.D, K.S, K.C
BASE = S.load_model(S.RUNS / "best.pt").eval()
DOCS = D.openings("ar") + D.openings("en")
IDS = DOCS[0][0] + DOCS[0][1]


def by_steps(model, ids, start=24):
    cache = K.new_cache(model)
    x = torch.tensor([ids[:start]])
    first = K.forward_cached(model, x, cache)[0]
    rest = [K.forward_cached(model, torch.tensor([[t]]), cache)[0, -1]
            for t in ids[start:]]
    return torch.cat([first, torch.stack(rest)])


def exercise_4():
    """The library's attention function against attention written by hand."""
    torch.manual_seed(0)
    for dt in (torch.float32, torch.float64):
        row = []
        for T in (8, 24, 88):
            q, k, v = (torch.randn(1, 4, T, 16, dtype=dt)
                       for _ in range(3))
            mine = K.attend(q, k, v, 0)
            lib = F.scaled_dot_product_attention(q, k, v,
                                                 is_causal=True)
            row.append(f"{(mine - lib).abs().max().item():.1e}")
        print("Exercise 4:", str(dt).split(".")[-1], row)


def exercise_5():
    """A mask that allows everything: where does the error show?"""
    saved = K.attend

    def open_attend(q, k, v, start):
        s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        return torch.softmax(s, dim=-1) @ v

    with torch.no_grad():
        full = BASE(torch.tensor([IDS]))[0]
        K.attend = open_attend
        try:
            steps = by_steps(BASE, IDS)
        finally:
            K.attend = saved
    gap = (full - steps).abs().max(dim=-1).values
    print("Exercise 5:", round(gap[:24].max().item(), 3),
          round(gap[24:].max().item(), 3))


def exercise_6():
    """The keys after repeating: the same scores, and twice the memory."""
    def after_repeat(model, x, cache):
        logits = K.forward_cached(model, x, cache)
        for i in range(len(cache["k"])):
            g = model.blocks[i].attn.n_heads // cache["k"][i].shape[1]
            cache["k"][i] = cache["k"][i].repeat_interleave(g, 1)
            cache["v"][i] = cache["v"][i].repeat_interleave(g, 1)
        return logits

    cache = K.new_cache(BASE)
    with torch.no_grad():
        after_repeat(BASE, torch.tensor([IDS]), cache)
    print("Exercise 6:", K.cache_bytes(cache) // cache["length"])


def exercise_7():
    """Four questions of the same length, with one cache, with the top token."""
    sft = S.load_sft()
    val = S.I.build()["val"]
    by_len = {}
    for r in val:
        by_len.setdefault(len(D.ask(r)), []).append(r)
    group = next(g for g in by_len.values() if len(g) >= 4)[:4]
    x = torch.tensor([D.ask(r) for r in group])
    cache, outs = K.new_cache(sft), [[] for _ in group]
    done = [False] * len(group)
    with torch.no_grad():
        for _ in range(12):
            scores = K.forward_cached(sft, x, cache)[:, -1].double()
            scores[:, list(D.BANNED)] = -math.inf
            nxt = scores.argmax(-1)
            for i, t in enumerate(nxt.tolist()):
                if not done[i]:
                    outs[i].append(t)
                    done[i] = t == C.EOS
            if all(done):
                break
            x = nxt[:, None]
    alone = [D.generate(sft, D.ask(r), 12, temperature=0)[0]
             for r in group]
    print("Exercise 7:", len(group), x.shape[0], outs == alone)


def exercise_8():
    """A sliding window of 32 positions, against passing the last tokens alone."""
    W = 32
    cache = K.new_cache(BASE)
    with torch.no_grad():
        K.forward_cached(BASE, torch.tensor([IDS[:W]]), cache)
        for t in IDS[W:-1]:
            K.forward_cached(BASE, torch.tensor([[t]]), cache)
            cache["k"] = [k[:, :, -W:] for k in cache["k"]]
            cache["v"] = [v[:, :, -W:] for v in cache["v"]]
        cache["length"] = len(IDS) - 1
        slid = K.forward_cached(BASE, torch.tensor([[IDS[-1]]]), cache)
        fresh = BASE(torch.tensor([IDS[-W - 1:]]))
    gap = (slid[0, -1] - fresh[0, -1]).abs().max().item()
    print("Exercise 8:", round(gap, 3))


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
