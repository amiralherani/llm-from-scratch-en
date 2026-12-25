"""Solutions to Chapter 12's exercises that need code: 4 to 8.

    python solutions.py        # from the lab/chapters/ch12 folder
"""
import time

import torch

from rmsnorm import (ClassicalLM, RMSNorm, bigram, fit, init_small, make,
                     use_postnorm, use_rmsnorm)
from norm import LayerNorm  # noqa: E402  its path is added by rmsnorm


def exercise_4(reps=300):
    """The time of a forward and backward pass for each normalization on a [8, 128, 64] batch, in microseconds."""
    torch.set_num_threads(1)
    x = torch.randn(8, 128, 64, requires_grad=True)
    out = {}
    for name, m in (("ours LayerNorm", LayerNorm(64)), ("ours RMSNorm", RMSNorm(64)),
                    ("torch LayerNorm", torch.nn.LayerNorm(64)),
                    ("torch RMSNorm", torch.nn.RMSNorm(64, eps=1e-5))):
        for _ in range(30):
            m(x).sum().backward()
        t = time.perf_counter()
        for _ in range(reps):
            m(x).sum().backward()
        out[name] = round((time.perf_counter() - t) / reps * 1e6)
    return out


def warmed_postnorm(warmup, lr=1e-2, L=8, epochs=40, patience=3):
    """Post-norm blocks at a rate of 0.01, with a linear warmup over the first warmup steps."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    model = make("post", 2026, L)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    best, best_epoch = bigram.evaluate(model, data["val"]), 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y, mask in bigram.batches(data["train"], seed=2026 + epoch):
            s, n = bigram.nll(model(x, mask), y)
            opt.zero_grad()
            (s / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        val = bigram.evaluate(model, data["val"])
        if val < best:
            best, best_epoch = val, epoch
        elif epoch - best_epoch >= patience:
            break
    return best_epoch, round(best, 2)


def exercise_5():
    """A warmup of 45 steps (3 epochs), then 150 (10 epochs), then 300 (20 epochs)."""
    return {w: warmed_postnorm(w) for w in (45, 150, 300)}


def exercise_6(seed=2026):
    """RMSNorm without the scale γ: we freeze it at one."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    model = make("rms", seed)
    for m in model.modules():
        if isinstance(m, RMSNorm):
            m.weight.requires_grad_(False)
    history, best, _ = fit(model, data, epochs=40, patience=3)
    return best, round(history[best][2], 2)


def exercise_7(seeds=(2026, 2027, 2028)):
    """RMSNorm in post-norm blocks."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    out = {}
    for seed in seeds:
        torch.manual_seed(seed)
        model = init_small(use_postnorm(use_rmsnorm(ClassicalLM())))
        history, best, _ = fit(model, data, epochs=40, patience=3)
        out[seed] = (best, round(history[best][2], 2))
    return out


@torch.no_grad()
def exercise_8(seed=2026):
    """The ratio of |mean| to the root mean square in what goes into each normalization, after training."""
    torch.set_num_threads(1)
    data = bigram.load_data()
    model = make("layer", seed)
    with torch.enable_grad():
        fit(model, data, epochs=40, patience=3)
    ratios = {}

    def hook(name):
        def f(module, args):
            x = args[0]
            mu = x.mean(dim=-1).abs()
            rms = (x ** 2).mean(dim=-1).sqrt()
            ratios.setdefault(name, []).append((mu / rms).mean().item())
        return f
    for name, m in model.named_modules():
        if isinstance(m, LayerNorm):
            m.register_forward_pre_hook(hook(name))
    x, _, mask = next(bigram.batches(data["val"]))
    model(x, mask)
    return {k: round(v[0], 2) for k, v in ratios.items()}


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
