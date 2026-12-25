"""The key-value cache from Chapter 31, as written in the text.

    python cache.py       # from the lab/chapters/ch31 folder

Compares generation with the cache and without it: is the result the same, and how much time did we save?
"""
import math
import sys
import time
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / c) for c in ("ch30", "ch16", "ch13", "ch08")]
import decode as D  # noqa: E402
import modern as M  # noqa: E402
from rope import rope_angles, rotate  # noqa: E402

S, C = D.S, D.C


def new_cache(model):
    """An empty cache: keys and values per layer, and the count kept."""
    n = len(model.blocks)
    return {"length": 0, "k": [None] * n, "v": [None] * n}


def attend(q, k, v, start):
    """Causal attention: query i sits at start + i, and sees before it."""
    Tq, Tk = q.shape[-2], k.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    pos = start + torch.arange(Tq)
    allowed = torch.arange(Tk)[None, :] <= pos[:, None]
    scores = scores.masked_fill(~allowed, -math.inf)
    return torch.softmax(scores, dim=-1) @ v


def forward_cached(model, x, cache, offset=True):
    """The forward pass for the new tokens alone, using what is kept."""
    start = cache["length"]
    B, T = x.shape
    h = model.emb(x)
    for i, block in enumerate(model.blocks):
        a = block.attn
        n = block.norm1(h)
        heads = lambda z: z.view(B, T, -1, a.d_h).transpose(1, 2)
        q, k, v = heads(a.W_q(n)), heads(a.W_k(n)), heads(a.W_v(n))
        cos, sin = rope_angles(T, a.d_h, start if offset else 0)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if cache["k"][i] is not None:
            k = torch.cat([cache["k"][i], k], dim=2)
            v = torch.cat([cache["v"][i], v], dim=2)
        cache["k"][i], cache["v"][i] = k, v
        g = a.n_heads // k.shape[1]
        out = attend(q, k.repeat_interleave(g, 1),
                     v.repeat_interleave(g, 1), start)
        h = h + a.W_o(out.transpose(1, 2).reshape(B, T, -1))
        h = h + block.ffn(block.norm2(h))
    cache["length"] = start + T
    return model.head(model.norm(h))


def generate_cached(model, ids, n_new, g=None, temperature=1.0,
                    top_k=None, top_p=1.0, stop=C.EOS,
                    context=D.CONTEXT):
    """Like Chapter 30's generate, but each step passes one token."""
    out, cache, step = [], new_cache(model), ids
    model.eval()
    with torch.no_grad():
        for _ in range(n_new):
            if len(ids) + len(out) >= context:
                return out, "context"
            scores = forward_cached(model, torch.tensor([step]), cache)
            p = D.distribution(scores[0, -1], temperature, top_k, top_p)
            if temperature == 0:
                nxt = p.argmax().item()
            else:
                nxt = torch.multinomial(p, 1, generator=g).item()
            out.append(nxt)
            step = [nxt]
            if nxt == stop:
                return out, "eos"
    return out, "max_new"


def cache_bytes(cache):
    """The size of what is in the cache, in bytes."""
    return sum(t.numel() * t.element_size()
               for t in cache["k"] + cache["v"] if t is not None)


def big_model():
    """A larger model with the same structure, with random weights: to measure time alone."""
    return M.build(M.MODERN, V=2048, d=256, n_heads=8, n_kv=2, f=688,
                   L=6).eval()


def timed(fn, *args, reps=3, **kw):
    """The mean time of a call, in milliseconds."""
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(*args, **kw)
    return (time.perf_counter() - t0) / reps * 1000


if __name__ == "__main__":
    base = S.load_model(S.RUNS / "best.pt").eval()
    prompt = D.openings("ar")[0][0]
    for name, m in (("small", base), ("big", big_model())):
        full = timed(D.generate, m, prompt, 104, temperature=0)
        fast = timed(generate_cached, m, prompt, 104, temperature=0)
        print(name, round(full), round(fast), round(full / fast, 1))
