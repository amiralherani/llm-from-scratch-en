"""The generation engine from Chapter 30, as written in the text.

    python decode.py       # from the lab/chapters/ch30 folder

Generates with the base model from the beginnings of web texts, in every way, and measures repetition.
"""
import math
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch25"), str(CH / "ch28"), str(CH / "ch29")]
import evaluate as E  # noqa: E402
import sft as S  # noqa: E402

C = S.C
BANNED = (C.PAD, C.BOS)
CONTEXT = 128


def distribution(scores, temperature=1.0, top_k=None, top_p=1.0):
    """Next-token scores to probabilities, in the stated order."""
    s = scores.double().clone()
    s[list(BANNED)] = -math.inf
    if temperature == 0:
        p = torch.zeros_like(s)
        p[s.argmax()] = 1.0
        return p
    if top_k is not None and top_k < len(s):
        order = torch.argsort(-s, stable=True)
        s[order[top_k:]] = -math.inf
    p = torch.softmax(s / temperature, dim=0)
    if top_p < 1.0:
        q, order = torch.sort(p, descending=True, stable=True)
        before = torch.cumsum(q, 0) - q
        drop = order[before >= top_p]
        p[drop] = 0.0
        p = p / p.sum()
    return p


def generate(model, ids, n_new, g=None, temperature=1.0, top_k=None,
             top_p=1.0, stop=C.EOS, context=CONTEXT):
    """Adds token after token; returns the new ones and why it stopped."""
    out = []
    model.eval()
    with torch.no_grad():
        for _ in range(n_new):
            if len(ids) + len(out) >= context:
                return out, "context"
            scores = model(torch.tensor([ids + out]))[0, -1]
            p = distribution(scores, temperature, top_k, top_p)
            if temperature == 0:
                nxt = p.argmax().item()
            else:
                nxt = torch.multinomial(p, 1, generator=g).item()
            out.append(nxt)
            if nxt == stop:
                return out, "eos"
    return out, "max_new"


def positions(prompt, new):
    """Positions computed when the whole context reruns each step."""
    return new * prompt + new * (new - 1) // 2


def repeated(ids, n=4):
    """Share of n-token groups that already appeared in the same text."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    if not grams:
        return 0.0
    return 1 - len(set(grams)) / len(grams)


def mean_logp(model, ids, start):
    """Mean log probability of the tokens from start to the end."""
    with torch.no_grad():
        scores = model(torch.tensor([ids[:-1]]))[0].double()
        logp = torch.log_softmax(scores, dim=-1)
        y = torch.tensor(ids[1:])
        picked = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    return picked[start - 1:].mean().item()


def openings(lang, n_prompt=24, n_rest=64):
    """From each document in the web validation: its beginning, and its human continuation."""
    t = [int(x) for x in S.read(f"{lang}_val")]
    starts = [i for i, x in enumerate(t) if x == C.BOS]
    out = []
    for i in starts:
        doc = t[i:i + n_prompt + n_rest]
        if len(doc) == n_prompt + n_rest and C.EOS not in doc:
            out.append((doc[:n_prompt], doc[n_prompt:]))
    return out


def ask(record):
    """The question's tokens, up to the head of the assistant reply."""
    ids, _ = C.encode_chat(record["messages"][:-1], S.ENC,
                           complete=False)
    return ids


def as_reply(out, why):
    """The text, and whether the reply ended with EOS."""
    ended = why == "eos"
    return C.decode_text(out[:-1] if ended else out, S.MERGES), ended


MODES = {"greedy": dict(temperature=0),
         "t0.7": dict(temperature=0.7),
         "t1.0": dict(temperature=1.0),
         "t1.5": dict(temperature=1.5),
         "k5": dict(temperature=1.0, top_k=5),
         "p0.9": dict(temperature=1.0, top_p=0.9),
         "p0.5": dict(temperature=1.0, top_p=0.5)}
TEXT_MODES = {k: MODES[k] for k in ("greedy", "t0.7", "t1.0", "p0.9")}
TEXT_MODES["k40"] = dict(temperature=1.0, top_k=40)


def compare(model, records, modes, k=8, n_new=12):
    """Per method: reward, pass@k, variety, and the stop rate."""
    table = {}
    for name, mode in modes.items():
        right = hit = distinct = ended = total = 0
        for r in records:
            g = torch.Generator().manual_seed(E.seed_of(r))
            tries = 1 if mode["temperature"] == 0 else k
            rs, texts = [], set()
            for _ in range(tries):
                text, done = as_reply(*generate(model, ask(r), n_new,
                                                g, **mode))
                rs.append(E.R.verify(r, text, done)[0])
                texts.add((text, done))
                ended += done
            right, total = right + sum(rs), total + tries
            hit, distinct = hit + any(rs), distinct + len(texts)
        n = len(records)
        table[name] = (right / total, hit / n, distinct / n,
                       ended / total)
    return table


def text_table(model, docs, modes):
    """For each method: the repetition and the mean log probability, and the same for the human text."""
    out = {}
    for name, mode in modes.items():
        rep = lp = 0.0
        for i, (prompt, rest) in enumerate(docs):
            g = torch.Generator().manual_seed(2026 + i)
            new, _ = generate(model, prompt, len(rest), g, **mode)
            rep += repeated(new)
            lp += mean_logp(model, prompt + new, len(prompt))
        out[name] = (rep / len(docs), lp / len(docs))
    out["human"] = (sum(repeated(r) for _, r in docs) / len(docs),
                    sum(mean_logp(model, p + r, len(p))
                        for p, r in docs) / len(docs))
    return out


if __name__ == "__main__":
    base = S.load_model(S.RUNS / "best.pt")
    docs = openings("ar") + openings("en")
    for name, (rep, lp) in text_table(base, docs, TEXT_MODES).items():
        print(name, round(rep, 3), round(lp, 3))
