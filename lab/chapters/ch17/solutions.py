"""Solutions to Chapter 17's exercises that need code: 4 to 8.

    python solutions.py        # from the lab/chapters/ch17 folder
"""
import time

import torch
import torch.nn.functional as F

from fast import (MODERN, bigram, build, causal_attention, fit, online_attention,
                  saved_bytes, sdpa_attention, use_fast)


def exercise_4():
    """The full training time of the modern model with the two attentions, in seconds."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for name, model in (("ours", build(MODERN)), ("sdpa", use_fast(build(MODERN)))):
        start = time.perf_counter()
        history, best, _ = fit(model, data, epochs=40, patience=3)
        out[name] = (best, round(history[best][2], 4), round(time.perf_counter() - start, 1))
    return out


def exercise_5(T=256):
    """SDPA with enable_gqa: keys and values with two heads, without repeating them."""
    torch.manual_seed(2026)
    q = torch.randn(1, 4, T, 16, requires_grad=True)
    k = torch.randn(1, 2, T, 16, requires_grad=True)
    v = torch.randn(1, 2, T, 16, requires_grad=True)
    repeated = lambda: F.scaled_dot_product_attention(
        q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), is_causal=True)
    grouped = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    same = torch.allclose(repeated(), grouped(), atol=1e-6)
    return same, round(saved_bytes(repeated) / 1e3, 1), round(saved_bytes(grouped) / 1e3, 1)


def exercise_6(T=1024):
    """The size of the largest score tensor, and the forward pass time, for blocks of different sizes."""
    torch.set_num_threads(1)
    q, k, v = [torch.randn(1, 4, T, 16) for _ in range(3)]
    out = {}
    with torch.no_grad():
        for block in (32, 128, 512):
            start = time.perf_counter()
            for _ in range(3):
                online_attention(q, k, v, block)
            ms = (time.perf_counter() - start) / 3 * 1000
            out[block] = (round(1 * 4 * T * block * 4 / 1e6, 2), round(ms, 1))
        start = time.perf_counter()
        for _ in range(3):
            causal_attention(q, k, v)
        out["full"] = (round(1 * 4 * T * T * 4 / 1e6, 2), round((time.perf_counter() - start) / 3 * 1000, 1))
    return out


def exercise_7(T=1024):
    """Our block version in training: are its gradients right? And how much does it save?"""
    torch.manual_seed(2026)
    q, k, v = [torch.randn(1, 4, T, 16, requires_grad=True) for _ in range(3)]
    grads = []
    for fn in (lambda: causal_attention(q, k, v)[0], lambda: online_attention(q, k, v, 128)):
        q.grad = k.grad = v.grad = None
        fn().pow(2).sum().backward()
        grads.append([t.grad.clone() for t in (q, k, v)])
    same = all(torch.allclose(a, b, atol=1e-4) for a, b in zip(*grads))
    sizes = [round(saved_bytes(fn) / 1e6, 1) for fn in (
        lambda: causal_attention(q, k, v)[0], lambda: online_attention(q, k, v, 128),
        lambda: sdpa_attention(q, k, v)[0])]
    return same, sizes


def exercise_8():
    """How much does the whole model save for one batch, and how much of that is for attention?"""
    data = bigram.load_data()
    x, y, mask = next(bigram.batches(data["train"]))
    out = {}
    for name, model in (("ours", build(MODERN)), ("sdpa", use_fast(build(MODERN)))):
        out[name] = round(saved_bytes(lambda: bigram.nll(model(x, mask), y)) / 1e6, 2)
    return tuple(x.shape), out


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
