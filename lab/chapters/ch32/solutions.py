"""Solutions to Chapter 32's programming exercises. Try on your own before reading.

    python solutions.py       # from the lab/chapters/ch32 folder

It needs Chapter 25's weights, and takes about a minute.
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ch31"))
import quant as Q  # noqa: E402
import cache as K  # noqa: E402

S, C, D = Q.S, Q.C, Q.D
SFT = S.load_sft()
VAL = S.I.build()["val"]
REF = Q.answers(SFT, VAL)
ROLES = [C.SYSTEM, C.USER, C.ASSISTANT]


def exercise_4():
    """The role rows in float32, and the rest in four bits for the whole matrix."""
    m = Q.quantized(SFT, 4, "tensor")
    with torch.no_grad():
        m.emb.weight[ROLES] = SFT.emb.weight[ROLES]
    kept = len(ROLES) * SFT.emb.weight.shape[1] * 4
    print("Exercise 4:", sum(Q.answers(m, VAL).values()), kept)


def exercise_5():
    """Different group sizes in four bits."""
    for g in (8, 16, 32, 64):
        right = sum(Q.answers(Q.quantized(SFT, 4, g), VAL).values())
        print("Exercise 5:", g, right, Q.size_bytes(SFT, 4, g) // 1024)


def exercise_6():
    """The mean squared error for each matrix, and the effect of quantizing it alone."""
    rows = []
    for name, p in SFT.named_parameters():
        if p.dim() != 2:
            continue
        q, s = Q.quantize(p.detach(), 4, None)
        back = Q.dequantize(q, s, p.shape[1])
        err = (back - p.detach()).pow(2).mean()
        only = Q.quantized(SFT, 4, None, lambda n, name=name: n == name)
        right = sum(Q.answers(only, VAL).values())
        rows.append((name, err.item(), right))
    rows.sort(key=lambda r: -r[1])
    for name, err, right in rows[:4] + rows[-2:]:
        print("Exercise 6:", name, f"{err:.1e}", right)


def asymmetric(w, bits=4):
    """A scale and a zero point for each row, from the smallest weight to the largest."""
    lo, hi = w.amin(1, keepdim=True), w.amax(1, keepdim=True)
    top = 2 ** bits - 1
    scale = (hi - lo).clamp(min=1e-12) / top
    zero = torch.round(-lo / scale)
    q = torch.clamp(torch.round(w / scale) + zero, 0, top)
    return (q - zero) * scale


def exercise_7():
    """Asymmetric against symmetric, in four bits with a scale for each row."""
    m = Q.copy.deepcopy(SFT)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.copy_(asymmetric(p))
    sym = sum(Q.answers(Q.quantized(SFT, 4, None), VAL).values())
    print("Exercise 7:", sum(Q.answers(m.eval(), VAL).values()), sym)


def q8(x):
    """Eight bits, with a scale for each vector in the last dimension."""
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127
    return torch.round(x / s).clamp(-127, 127) * s


def generate_q8(model, ids, n_new):
    """The top token with the cache, and the cache quantized after each pass."""
    out, cache, step = [], K.new_cache(model), ids
    with torch.no_grad():
        for _ in range(n_new):
            x = torch.tensor([step])
            scores = K.forward_cached(model, x, cache)
            cache["k"] = [q8(k) for k in cache["k"]]
            cache["v"] = [q8(v) for v in cache["v"]]
            s = scores[0, -1].double()
            s[list(D.BANNED)] = -math.inf
            out.append(s.argmax().item())
            step = out[-1:]
            if out[-1] == C.EOS:
                return out, "eos"
    return out, "max_new"


def exercise_8():
    """The key-value cache in eight bits, with a scale for each position and head."""
    same = sum(generate_q8(SFT, D.ask(r), 12)
               == D.generate(SFT, D.ask(r), 12, temperature=0)
               for r in VAL)
    per_head = 16 * 1 + 4
    print("Exercise 8:", same, len(VAL), 2 * 2 * 2 * per_head)


if __name__ == "__main__":
    exercise_4()
    exercise_5()
    exercise_6()
    exercise_7()
    exercise_8()
