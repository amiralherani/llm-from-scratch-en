"""Solutions to Chapter 30's programming exercises. Try on your own before reading.

    python solutions.py       # from the lab/chapters/ch30 folder

It needs the weights of Chapters 23 and 25, and takes a few minutes.
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode as D  # noqa: E402

S, C, E = D.S, D.C, D.E
SPLITS = S.I.build()
SFT = S.load_sft()
BASE = S.load_model(S.RUNS / "best.pt")
DOCS = D.openings("ar") + D.openings("en")


def toy():
    z = torch.full((C.V_CHAT,), -math.inf)
    z[[10, 11, 12]] = torch.tensor([2.0, 1.0, 0.0])
    return z


def exercise_4():
    """Top-p before the temperature, and after it."""
    z = toy()
    after = D.distribution(z, temperature=2.0, top_p=0.6)
    first = D.distribution(z, temperature=1.0, top_p=0.6)
    kept = z.clone()
    kept[first == 0] = -math.inf
    before = D.distribution(kept, temperature=2.0)
    pick = [10, 11, 12]
    print("Exercise 4:", [round(v, 3) for v in after[pick].tolist()],
          [round(v, 3) for v in before[pick].tolist()])


def greedy_penalty(model, ids, n_new, penalty=1.3):
    """The top token, after dividing the score of each token seen before by penalty."""
    out = []
    with torch.no_grad():
        for _ in range(n_new):
            s = model(torch.tensor([ids + out]))[0, -1].double()
            for t in set(out):
                s[t] = s[t] / penalty if s[t] > 0 else s[t] * penalty
            s[list(D.BANNED)] = -math.inf
            out.append(s.argmax().item())
    return out


def exercise_5():
    """The repetition penalty with the top token on the web beginnings."""
    rep = lp = 0.0
    for prompt, rest in DOCS:
        out = greedy_penalty(BASE, prompt, len(rest))
        rep += D.repeated(out)
        lp += D.mean_logp(BASE, prompt + out, len(prompt))
    n = len(DOCS)
    print("Exercise 5:", round(rep / n, 3), round(lp / n, 3))


def exercise_6():
    """Top-p with different values on the validation questions."""
    modes = {f"p{p}": dict(temperature=1.0, top_p=p)
             for p in (0.3, 0.5, 0.7, 0.9, 1.0)}
    for name, row in D.compare(SFT, SPLITS["val"], modes).items():
        print("Exercise 6:", name, round(row[0], 3), round(row[1], 3))


def beam(model, ids, n_new, width=4, stop=C.EOS):
    """Beam search by the sum of log probabilities, without length normalization."""
    beams, done = [([], 0.0)], []
    with torch.no_grad():
        for _ in range(n_new):
            grown = []
            for out, score in beams:
                s = model(torch.tensor([ids + out]))[0, -1].double()
                s[list(D.BANNED)] = -math.inf
                logp = torch.log_softmax(s, 0)
                top = torch.topk(logp, width)
                pairs = zip(top.values.tolist(), top.indices.tolist())
                for v, t in pairs:
                    grown.append((out + [t], score + v))
            grown.sort(key=lambda b: -b[1])
            beams = []
            for out, score in grown:
                if out[-1] == stop:
                    done.append((out, score))
                elif len(beams) < width:
                    beams.append((out, score))
            if not beams:
                break
    pool = done if done else beams
    return max(pool, key=lambda b: b[1])[0]


def exercise_7():
    """Beam search on the validation questions, and on free text."""
    right = 0
    for r in SPLITS["val"]:
        out = beam(SFT, D.ask(r), 12)
        why = "eos" if out and out[-1] == C.EOS else "max_new"
        text, ended = D.as_reply(out, why)
        right += E.R.verify(r, text, ended)[0]
    rep = 0.0
    for prompt, rest in DOCS:
        rep += D.repeated(beam(BASE, prompt, len(rest), stop=-1))
    print("Exercise 7:", right, len(SPLITS["val"]),
          round(rep / len(DOCS), 3))


def onset(ids, n=4):
    """The first position where a group of n tokens repeats, or None."""
    seen = set()
    for i in range(len(ids) - n + 1):
        g = tuple(ids[i:i + n])
        if g in seen:
            return i
        seen.add(g)
    return None


def exercise_8():
    """When repetition starts in the top-token continuations, for each language."""
    for lang in ("ar", "en"):
        starts, never = [], 0
        for prompt, rest in D.openings(lang):
            out, _ = D.generate(BASE, prompt, len(rest), temperature=0)
            i = onset(out)
            if i is None:
                never += 1
            else:
                starts.append(i)
        mid = sorted(starts)[len(starts) // 2] if starts else None
        print("Exercise 8:", lang, len(starts), never, mid)


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
