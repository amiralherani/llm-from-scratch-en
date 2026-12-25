"""Solutions to Chapter 6's exercises that need code: 5, 6, 7 and 8.

    python solutions.py        # from the lab/chapters/ch06 folder
"""
import torch

from norm import LayerNorm, rms_norm, stack


def exercise_5():
    v = torch.tensor([2.0, 4.0, 4.0, 6.0])
    return round(v.var().item(), 4), v.var(correction=0).item(), round(64 / 63 - 1, 3)


def exercise_6(seed=0):
    torch.manual_seed(seed)
    q, ln = torch.randn(64), LayerNorm(64)
    with torch.no_grad():
        big = (ln(q) - ln(1000 * q)).abs().max().item()
        small = (ln(0.001 * q) - ln(q)).abs().max().item()
    return big, small


def exercise_7():
    plain, _ = stack(32, normalize=False)
    normed, end = stack(32, normalize=True)
    return round(plain[-1], 1), round(plain[-1] / plain[0]), (round(min(normed), 2), round(max(normed), 2)), round(end, 1)


def exercise_8():
    u = torch.tensor([1.0, 2.0, 3.0, 4.0])
    ln = LayerNorm(4)
    with torch.no_grad():
        both = [round(t, 2) for t in rms_norm(u).tolist()], [round(t, 2) for t in ln(u).tolist()]
        centered = u - u.mean()
        gap = (rms_norm(centered) - ln(centered)).abs().max().item()
    return both, gap


if __name__ == "__main__":
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
