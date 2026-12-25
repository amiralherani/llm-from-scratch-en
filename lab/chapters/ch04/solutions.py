"""Solutions to Chapter 4's exercises that need code: 2, 5, 7 and 8.

    python solutions.py        # from the lab/chapters/ch04 folder
"""
from math import prod

from budget import attention_share, by_part, load, shapes


def exercise_2():
    tiny = load("tiny_frozen")
    total = sum(by_part(tiny).values()) + tiny["vocab_size"] * tiny["d_model"]
    return total, round(2 * tiny["vocab_size"] * tiny["d_model"] / total, 3)


def exercise_5():
    tiny = dict(load("tiny_frozen"), ffn_hidden_dim=256)
    parts = by_part(tiny)
    total = sum(parts.values())
    return total, round(parts["ffn"] / total, 3)


def exercise_7():
    ref = load("reference_frozen")
    shares = {T: round(attention_share(ref, T), 2) for T in (128, 1024, 2048, 4096)}
    half = next(T for T in range(64, 8192, 64) if attention_share(ref, T) >= 0.5)
    return shares, half


def exercise_8():
    import torch
    tensors = {name: torch.empty(shape) for name, shape in shapes(load("tiny_frozen")).items()}
    n = sum(t.numel() for t in tensors.values())
    return n, sum(t.numel() * t.element_size() for t in tensors.values())


if __name__ == "__main__":
    print("2:", exercise_2())
    print("5:", exercise_5())
    print("7:", exercise_7())
    print("8:", exercise_8())
