"""Solutions to Chapter 15's exercises that need code: 4 to 8.

    python solutions.py        # from the lab/chapters/ch15 folder
"""
import math
import time

import torch
import torch.nn.functional as F
from torch import nn

import swiglu as S
from swiglu import ARMS, FeedForward, SwiGLU, bigram, compare, fit, make_ffn, make_kv


def exercise_4(reps=30):
    """The time of one training step for each arm, in milliseconds."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    x, y, mask = next(bigram.batches(data["train"]))
    out = {}
    for kind, f in ARMS:
        model = make_ffn(kind, f)
        for _ in range(5):
            s, n = bigram.nll(model(x, mask), y)
            (s / n).backward()
        t = time.perf_counter()
        for _ in range(reps):
            s, n = bigram.nll(model(x, mask), y)
            (s / n).backward()
        out[kind, f] = round((time.perf_counter() - t) / reps * 1000, 1)
    return out


def exercise_5():
    """Two more seeds for the four arms."""
    return {k: round(v[1], 3) for k, v in compare(seeds=(2029, 2030)).items()}


def with_default_bias(model, seed):
    """Feed-forward biases as PyTorch starts them: uniform between ±1/sqrt(number of inputs)."""
    g = torch.Generator().manual_seed(seed + 1)
    for block in model.blocks:
        for lin in (block.ffn.up, block.ffn.down):
            bound = 1 / math.sqrt(lin.in_features)
            with torch.no_grad():
                lin.bias.copy_((torch.rand(lin.bias.shape, generator=g) * 2 - 1) * bound)
    return model


def exercise_6(seeds=(2026, 2027, 2028, 2029, 2030)):
    """GELU with PyTorch's default biases instead of zeros."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for seed in seeds:
        for f in (256, 384):
            model = with_default_bias(make_ffn("gelu", f, seed), seed)
            history, best, _ = fit(model, data, epochs=40, patience=3)
            out[f, seed] = round(history[best][2], 3)
    return out


class GLUVariant(SwiGLU):
    """The same gate with another function: None means no function (bilinear)."""
    def __init__(self, d, f, act):
        super().__init__(d, f)
        self.act = act

    def forward(self, x):
        g = self.gate(x) if self.act is None else self.act(self.gate(x))
        return self.down(g * self.up(x))


def exercise_7(seeds=(2026, 2027, 2028), f=172):
    """The kinds of gate: sigmoid (GLU), ReLU (ReGLU), GELU (GEGLU), SiLU (SwiGLU), and no function."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    acts = {"sigmoid": torch.sigmoid, "relu": F.relu, "gelu": F.gelu, "silu": F.silu, "none": None}
    out = {}
    for name, act in acts.items():
        for seed in seeds:
            model = make_ffn("swiglu", f, seed)
            for block in model.blocks:
                block.ffn.__class__ = GLUVariant
                block.ffn.act = act
            history, best, _ = fit(model, data, epochs=40, patience=3)
            out[name, seed] = round(history[best][2], 3)
    return out


class SiLUFeedForward(FeedForward):
    def forward(self, x):
        return self.down(F.silu(self.up(x)))


def exercise_8(seeds=(2026, 2027, 2028)):
    """SiLU without a gate, at a width of 256: does the difference come from the function or from the gate?"""
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for seed in seeds:
        model = make_ffn("gelu", 256, seed)
        for block in model.blocks:
            block.ffn.__class__ = SiLUFeedForward
        history, best, _ = fit(model, data, epochs=40, patience=3)
        out[seed] = round(history[best][2], 3)
    return out


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
