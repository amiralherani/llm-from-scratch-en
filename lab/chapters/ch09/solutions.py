"""Solutions to Chapter 9's exercises that need code: 4, 5, 6, 7 and 8.

    python solutions.py        # from the lab/chapters/ch09 folder
"""
import torch
import torch.nn.functional as F
from torch import nn

import ffn as ch09
from ffn import AR, WORDS, FeedForward, accuracy, examples, gelu, tensors, train_same


def exercise_4():
    x = torch.zeros(1, requires_grad=True)
    y = gelu(x)
    y.backward()
    return y.item(), x.grad.item()


def exercise_5():
    original = ch09.gelu
    ch09.gelu = torch.relu                      # FeedForward calls gelu from the module
    try:
        model, train, test = train_same(True)
        return accuracy(model, train), accuracy(model, test)
    finally:
        ch09.gelu = original


class MeanPool(nn.Module):
    """Fixed weights 1/2 and 1/2 on the two words, instead of attention."""
    def __init__(self, use_ffn, d=16):
        super().__init__()
        self.emb = nn.Embedding(len(WORDS), d)
        self.out = nn.Linear(d, 2)
        self.ffn = FeedForward(d, 4 * d) if use_ffn else None

    def forward(self, x):
        h = self.emb(x[:, :2]).mean(dim=1)
        return self.out(self.ffn(h) if self.ffn is not None else h)


def exercise_6(steps=2000, seed=2026):
    train, test = examples()
    X, Y = tensors(train)
    result = {}
    for use_ffn in (False, True):
        torch.manual_seed(seed)
        model = MeanPool(use_ffn)
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            i = torch.randint(len(X), (64,), generator=g)
            loss = F.cross_entropy(model(X[i]), Y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        result[use_ffn] = (round(accuracy(model, train), 2), round(accuracy(model, test), 2))
    return result


def exercise_7():
    model, train, test = train_same(True)
    with torch.no_grad():
        return _ablate(model, train + test)


def _ablate(model, pairs):
    X, Y = tensors(pairs)
    h, _ = model.attn(model.emb(X))
    hidden = gelu(model.ffn.up(h[:, -1]))
    silent = int((hidden.max(dim=0).values < 0.05).sum())
    both_ar = torch.tensor([WORDS[x[0]] in AR and WORDS[x[1]] in AR for x, _ in pairs])
    means_ar = hidden[both_ar].mean(dim=0) - hidden[~both_ar].mean(dim=0)
    unit = int(means_ar.argmax())
    model.ffn.up.weight[unit] = 0
    model.ffn.up.bias[unit] = 0
    right = model(X).argmax(dim=-1) == Y
    return silent, unit, round(right[both_ar].float().mean().item(), 2), round(right[~both_ar].float().mean().item(), 2)


def exercise_8():
    torch.manual_seed(0)
    layer = nn.Sequential(nn.Linear(8, 32, bias=False), nn.GELU(), nn.Linear(32, 8, bias=False))
    with torch.no_grad():
        return torch.count_nonzero(layer(torch.zeros(8))).item()


if __name__ == "__main__":
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
