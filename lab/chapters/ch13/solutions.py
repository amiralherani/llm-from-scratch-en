"""Solutions to Chapter 13's exercises that need code: 4 to 8.

    python solutions.py        # from the lab/chapters/ch13 folder
"""
import torch

import rope as R
from rope import after_another, bigram, fit, make, shift_batch, shift_task


def exercise_4(seeds=(2026, 2027, 2028)):
    """A frequency base of 100, then 1,000,000, on the corpus."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    original = R.rope_angles
    out = {}
    try:
        for base in (100.0, 1e6):
            R.rope_angles = lambda T, d_h, offset=0, b=base: original(T, d_h, offset, b)
            for seed in seeds:
                model = make("rope", seed)
                history, best, _ = fit(model, data, epochs=40, patience=3)
                out[base, seed] = round(history[best][2], 2)
    finally:
        R.rope_angles = original
    return out


def exercise_5():
    """The same task with a distance of 10 instead of 3."""
    return {kind: tuple(round(a, 2) for a in shift_task(kind, K=10)) for kind in ("table", "none", "rope")}


def exercise_6():
    """RoPE trained on 32 positions, and measured on 256."""
    return tuple(round(a, 2) for a in shift_task("rope", test_T=256))


def exercise_7(steps=400, T=32, K=3):
    """The accuracy of the model without positions at each position on its own."""
    torch.set_num_threads(1)
    V = 16
    model = make("none", 2026, V=V, T_max=64)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    g = torch.Generator().manual_seed(2026)
    for _ in range(steps):
        x, y = shift_batch(32, T, g, V, K)
        loss = torch.nn.functional.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    x, y = shift_batch(512, T, torch.Generator().manual_seed(1), V, K)
    with torch.no_grad():
        right = (model(x).argmax(-1) == y).float().mean(0)
    return [round(v, 2) for v in right[K:].tolist()]


def exercise_8():
    """Does the difference in Section 13.7 come from the distance of the positions or from the other text? We shorten the first text."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    model = make("rope", 2026)
    fit(model, data, epochs=40, patience=3)
    full = after_another(model, data["val"])
    short = after_another(model, data["val"], prefix=10)
    return [round(v, 2) for v in full[:2]] + [full[2]], [round(v, 2) for v in short[:2]] + [short[2]]


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
