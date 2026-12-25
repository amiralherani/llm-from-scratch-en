"""Speculative decoding from Chapter 33, as written in the text.

    python spec.py       # from the lab/chapters/ch33 folder

A cheap draft proposes tokens, and the model checks them all in one pass.
"""
import sys
import time
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch31"), str(CH / "ch32")]
import cache as K  # noqa: E402

D, S, C = K.D, K.S, K.C
GAMMA = 4


def truncate(cache, n):
    """Roll the cache back to its first n positions; forget the rest."""
    for i in range(len(cache["k"])):
        if cache["k"][i] is not None:
            cache["k"][i] = cache["k"][i][:, :, :n]
            cache["v"][i] = cache["v"][i][:, :, :n]
    cache["length"] = n


def bigram_counts(tokens, V=2048):
    """How often each token came after each token in the training text."""
    t = torch.as_tensor(tokens, dtype=torch.long)
    flat = torch.zeros(V * V, dtype=torch.long)
    flat.index_add_(0, t[:-1] * V + t[1:], torch.ones_like(t[1:]))
    return flat.view(V, V)


class Bigram:
    """A draft with no model: it looks at the last token alone."""

    def __init__(self, counts):
        self.counts = counts
        self.best = counts.argmax(1).tolist()

    def propose(self, ids, k):
        out = []
        for _ in range(k):
            out.append(self.best[(ids + out)[-1]])
        return out

    def q(self, prev):
        row = self.counts[prev].double()
        return row / row.sum()


class ModelDraft:
    """A draft from a model, with a KV cache of its own."""

    def __init__(self, model):
        self.model, self.cache = model.eval(), None

    def propose(self, ids, k):
        if self.cache is None:
            self.cache = K.new_cache(self.model)
        truncate(self.cache, min(self.cache["length"], len(ids) - 1))
        out, step = [], ids[self.cache["length"]:]
        for _ in range(k):
            scores = K.forward_cached(self.model, torch.tensor([step]),
                                      self.cache)
            out.append(scores[0, -1].argmax().item())
            step = out[-1:]
        return out


def room_for(gamma, ids, out, n_new, context):
    """How many tokens to propose: within n_new and the context."""
    return min(gamma, n_new - len(out) - 1,
               context - len(ids) - len(out) - 1)


def speculative(model, draft, ids, n_new, gamma=GAMMA, stop=C.EOS,
                context=D.CONTEXT):
    """Greedy: the draft proposes; the model accepts or fixes."""
    out, cache, calls = [], K.new_cache(model), 0
    with torch.no_grad():
        while len(out) < n_new:
            room = room_for(gamma, ids, out, n_new, context)
            if room < 0:
                return out, "context", calls
            seen = ids + out
            guess = draft.propose(seen, room) if room else []
            x = torch.tensor([seen[cache["length"]:] + guess])
            start = cache["length"]
            best = K.forward_cached(model, x, cache)[0].argmax(-1)
            best = best[-len(guess) - 1:].tolist()
            calls += 1
            n = 0
            while n < len(guess) and guess[n] == best[n]:
                n += 1
            truncate(cache, start + x.shape[1] - len(guess) + n)
            for t in guess[:n] + [best[n]]:
                out.append(t)
                if t == stop:
                    return out, "eos", calls
    return out, "max_new", calls


def accept_or_fix(p, q, x, g):
    """Accept x with probability min(1, p/q), else sample the residual."""
    u = torch.rand((), generator=g, dtype=torch.float64).item()
    if q[x] > 0 and u < min(1.0, (p[x] / q[x]).item()):
        return x, True
    rest = (p - q).clamp(min=0)
    fix = torch.multinomial(rest / rest.sum(), 1, generator=g)
    return fix.item(), False


def speculative_sample(model, draft, ids, n_new, g, gamma=GAMMA,
                       stop=C.EOS, context=D.CONTEXT, **mode):
    """Sampling: the draft samples q; the model accepts or fixes."""
    out, cache, calls = [], K.new_cache(model), 0
    with torch.no_grad():
        while len(out) < n_new:
            room = room_for(gamma, ids, out, n_new, context)
            if room < 0:
                return out, "context", calls
            seen, guess, qs = ids + out, [], []
            for _ in range(room):
                qs.append(draft.q((seen + guess)[-1]))
                guess.append(torch.multinomial(qs[-1], 1,
                                               generator=g).item())
            x = torch.tensor([seen[cache["length"]:] + guess])
            start = cache["length"]
            rows = K.forward_cached(model, x, cache)[0]
            rows = rows[-len(guess) - 1:]
            ps = [D.distribution(r, **mode).double() for r in rows]
            calls += 1
            new = []
            for p, q, t in zip(ps, qs, guess):
                t, ok = accept_or_fix(p, q, t, g)
                new.append(t)
                if not ok:
                    break
            else:
                new.append(torch.multinomial(ps[-1], 1,
                                             generator=g).item())
            kept = x.shape[1] - len(guess) + len(new) - 1
            truncate(cache, start + kept)
            for t in new:
                out.append(t)
                if t == stop:
                    return out, "eos", calls
    return out, "max_new", calls


def timed(fn, *args, reps=3):
    """The mean time of a call, in milliseconds."""
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(*args)
    return (time.perf_counter() - t0) / reps * 1000


def race(model, make_draft, docs, gamma, n_new=64):
    """Replies matching the model, tokens per pass, and the speed-up."""
    same = made = calls = 0
    for prompt, _ in docs:
        ref, _ = K.generate_cached(model, prompt, n_new, temperature=0)
        out, _, c = speculative(model, make_draft(), prompt, n_new,
                                gamma)
        same, made, calls = same + (out == ref), made + len(out), \
            calls + c

    def alone():
        for prompt, _ in docs:
            K.generate_cached(model, prompt, n_new, temperature=0)

    def guessed():
        for prompt, _ in docs:
            speculative(model, make_draft(), prompt, n_new, gamma)

    speed = timed(alone, reps=2) / timed(guessed, reps=2)
    return same, made / calls, speed


if __name__ == "__main__":
    base = S.load_model(S.RUNS / "best.pt").eval()
    bigram = Bigram(bigram_counts([int(x) for x in S.read("train")]))
    docs = D.openings("ar")
    same, per_call, speed = race(base, lambda: bigram, docs, GAMMA)
    print(same, len(docs), round(per_call, 2), round(speed, 2))
