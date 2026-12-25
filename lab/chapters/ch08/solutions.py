"""Solutions to Chapter 8's exercises that need code: 1, 4, 5, 6, 7 and 8.

    python solutions.py        # from the lab/chapters/ch08 folder
"""
import math

import torch
import torch.nn.functional as F

from causal import (D, V, CausalSelfAttention, MultiHeadAttention, SelfAttention, TinyLM,
                    causal_attention, pair_accuracy, pair_examples, PairModel, two_accuracies)


def exercise_1():
    allowed = torch.tril(torch.ones(6, 6, dtype=torch.bool))
    key = torch.tensor([True] * 4 + [False] * 2)
    return int(allowed.sum()), int((allowed & key[None, :]).sum())


def exercise_4():
    torch.manual_seed(0)
    q, k, v = torch.randn(1, 6, 4), torch.randn(1, 6, 4), torch.randn(1, 6, 2)
    key = torch.tensor([[False, False, True, True, True, True]])
    _, w_free = causal_attention(q, k, v)
    out, w = causal_attention(q, k, v, key)
    return ([round(t, 2) for t in w_free[0, 2].tolist()[:3]],
            [round(t, 2) for t in w[0, 2].tolist()[:3]],
            torch.isnan(out[0, :2]).all().item())


def future_leaks(layer):
    """The Section 8.3 check: does the output of the past change when we change the future?"""
    torch.manual_seed(0)
    x = torch.randn(1, 6, 8)
    x2 = x.clone()
    x2[0, 4:] = torch.randn(2, 8) * 100
    with torch.no_grad():
        return not torch.equal(layer(x)[0][0, :4], layer(x2)[0][0, :4])


class WrongSplit(MultiHeadAttention):
    def split(self, z):
        B, T, d = z.shape
        return z.view(B, self.n_heads, T, d // self.n_heads)

    def forward(self, x, key_mask=None):
        B, T, d = x.shape
        q, k, v = self.split(self.W_q(x)), self.split(self.W_k(x)), self.split(self.W_v(x))
        out, w = causal_attention(q, k, v)
        return self.W_o(out.reshape(B, T, d)), w


def exercise_5():
    """The bug does not leak the future, but it changes the output: the causality check alone does not catch it."""
    torch.manual_seed(0)
    right = MultiHeadAttention(8, 2)
    wrong = WrongSplit(8, 2)
    wrong.load_state_dict(right.state_dict())
    x = torch.randn(1, 6, 8)
    with torch.no_grad():
        gap = (right(x)[0] - wrong(x)[0]).abs().max().item()
    return future_leaks(right), future_leaks(wrong), round(gap, 2)


class UpperSelfAttention(SelfAttention):
    def forward(self, x, key_mask=None):
        q, k, v = self.W_q(x), self.W_k(x), self.W_v(x)
        T = q.shape[-2]
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        scores = scores.masked_fill(~torch.triu(torch.ones(T, T, dtype=torch.bool)), -math.inf)
        w = torch.softmax(scores, dim=-1)
        return w @ v, w


def exercise_6():
    torch.manual_seed(0)
    return future_leaks(CausalSelfAttention(8, 8)), future_leaks(UpperSelfAttention(8, 8))


def exercise_7(steps=300):
    train, test = pair_examples()
    X, Y = torch.tensor([x for x, _ in train]), torch.tensor([y for _, y in train])
    result = {}
    for H in (1, 2, 4):
        accs = []
        for seed in range(5):
            torch.manual_seed(seed)
            model = PairModel(H)
            opt = torch.optim.AdamW(model.parameters(), lr=0.01)
            g = torch.Generator().manual_seed(seed)
            for _ in range(steps):
                i = torch.randint(len(X), (64,), generator=g)
                loss = F.cross_entropy(model(X[i])[0], Y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            accs.append(round(pair_accuracy(model, test), 2))
        result[H] = (accs, round(sum(accs) / len(accs), 2))
    return result


class NoPositionLM(TinyLM):
    def forward(self, x):
        h = self.emb(x)
        a, _ = self.attn(h)
        return self.out(h + a)


def exercise_8(steps=300, seed=2026):
    torch.manual_seed(seed)
    model = NoPositionLM(SelfAttention(D, D))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        seq = torch.randint(V, (64, 13), generator=g)
        loss = F.cross_entropy(model(seq[:, :-1]).reshape(-1, V), seq[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return round(loss.item() / math.log(V), 2), [round(a * V, 1) for a in two_accuracies(model)]


if __name__ == "__main__":
    print("1:", exercise_1())
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
