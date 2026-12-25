"""Solutions to Chapter 16's exercises that need code: 4 to 8.

    python solutions.py        # from the lab/chapters/ch16 folder
"""
import time

import torch
from torch import nn

import modern as M
from modern import MODERN, VARIANTS, bigram, build, compare, fit


def exercise_4(seeds=(2029, 2030)):
    """The two models with two more seeds."""
    return {k: round(v[1], 3) for k, v in compare(["classical", "modern"], seeds).items()}


def exercise_5(reps=30):
    """The time of a training step, in milliseconds."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    x, y, mask = next(bigram.batches(data["train"]))
    out = {}
    for name in ("classical", "modern"):
        model = build(VARIANTS[name])
        for _ in range(5):
            s, n = bigram.nll(model(x, mask), y)
            (s / n).backward()
        t = time.perf_counter()
        for _ in range(reps):
            s, n = bigram.nll(model(x, mask), y)
            (s / n).backward()
        out[name] = round((time.perf_counter() - t) / reps * 1000, 1)
    return out


def train_best(model):
    torch.set_num_threads(1)
    history, best, _ = fit(model, bigram.load_data(), epochs=40, patience=3)
    return round(history[best][2], 3)


def exercise_6(seeds=(2026, 2027, 2028)):
    """Tying the language head to the embedding table in the modern model."""
    out = {}
    for seed in seeds:
        model = build(MODERN, seed)
        model.head.weight = model.emb.weight
        out[seed] = (sum(p.numel() for p in model.parameters()), train_best(model))
    return out


def exercise_7(seeds=(2026, 2027, 2028)):
    """Layer normalization without β in the modern model: we freeze the biases at zero."""
    out = {}
    for seed in seeds:
        model = build(MODERN, seed, norm="layer")
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.requires_grad_(False)
        out[seed] = train_best(model)
    return out


class RMSNormBias(M.RMSNorm):
    def __init__(self, d, eps=1e-5):
        super().__init__(d, eps)
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        return super().forward(x) + self.bias


def exercise_8(seeds=(2026, 2027, 2028)):
    """RMSNorm with β in the modern model."""
    original = M.RMSNorm
    M.RMSNorm = RMSNormBias
    try:
        return {seed: train_best(build(MODERN, seed)) for seed in seeds}
    finally:
        M.RMSNorm = original


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
