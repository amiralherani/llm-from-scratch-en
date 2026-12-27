"""Solutions to the exercises of Chapter 42.

    python solutions.py          # from lab/chapters/ch42
    python solutions.py 4 8      # chosen exercises

Each exercise runs a few processes on your machine, in seconds or a few minutes.
"""
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

import distributed as D

P = D.P


def exercise_1():
    n = sum(p.numel() for p in D.model_and_batches()[0].parameters())
    mb = n * 4 / 1e6
    for w in (2, 4, 1000):
        print("Exercise 1:", w, round(mb * 2 * (w - 1) / w, 2))


def exercise_3():
    N, w = 8e9, 8
    plans = {"DP": (4, 4, 8), "ZeRO-1": (4, 4, 8 / w),
             "ZeRO-2": (4, 4 / w, 8 / w), "ZeRO-3": (4 / w, 4 / w, 8 / w)}
    for name, (weights, grads, state) in plans.items():
        print("Exercise 3:", name, round(N * (weights + grads + state) / 1e9))


def ring_padded(t):
    """The ring all-reduce for any length: pad the array with zeros until it divides by world."""
    w = dist.get_world_size()
    flat = t.view(-1)
    pad = (-flat.numel()) % w
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    D.ring_all_reduce(flat)
    t.view(-1).copy_(flat[:t.numel()])
    return t


def compare_padded(rank, world, n):
    g = torch.Generator().manual_seed(D.SEED + rank)
    x = torch.randint(-1000, 1000, (n,), generator=g).float()
    ours, theirs = ring_padded(x.clone()), x.clone()
    dist.all_reduce(theirs)
    return (ours - theirs).abs().max().item()


def exercise_4():
    # with length 3 and four processes we do not run ring_all_reduce: all the processes would deadlock
    print("Exercise 4:", D.launch(D.compare_ring, 3, 1000, True)[0],
          len(torch.zeros(3).chunk(4)), D.launch(compare_padded, 4, 3)[0])


def exercise_5():
    single = D.train_single(threads=2)
    four = D.launch(D.train_dp, 4)
    print("Exercise 5:", f"{D.same(four[0], single, 'grad'):.1e}",
          D.same(four[0], four[3]), f"{D.same(four[0], single):.1e}")


def talk_in_buckets(rank, world, k, steps=D.STEPS):
    """The time to sum the gradients if we split them into k buckets of similar size."""
    model, batches = D.model_and_batches()
    D.sync_start(model)
    params = list(model.parameters())
    groups = [params[i::k] for i in range(k)]
    talk = 0.0
    for _, (x, y) in zip(range(steps), batches):
        x, y = D.my_share(x, y, rank, world)
        model.zero_grad(set_to_none=True)
        D.local_loss(model, x, y).backward()
        t0 = time.perf_counter()
        for group in groups:
            g = torch.cat([p.grad.reshape(-1) for p in group])
            dist.all_reduce(g)
        talk += time.perf_counter() - t0
    return talk


def exercise_6():
    for k in (1, 3, 7, 21):
        print("Exercise 6:", k, round(D.launch(talk_in_buckets, 2, k)[0], 2))


class ShardedAdamW2(D.ShardedAdamW):
    """ZeRO stage two: after the reduce, a process keeps only the gradients of what it owns."""

    @torch.no_grad()
    def step(self):
        for p, r in self.owner:
            dist.reduce(p.grad, dst=r)
            if r != self.rank:
                p.grad = None
        self.inner.step()
        for p, r in self.owner:
            dist.broadcast(p.data, src=r)

    def grad_numbers(self):
        return sum(p.grad.numel() for p in self.params if p.grad is not None)


def train_zero2(rank, world, steps=D.STEPS):
    model, batches = D.model_and_batches()
    D.sync_start(model)
    opt = ShardedAdamW2(model.parameters(), lr=P.LR)
    for _, (x, y) in zip(range(steps), batches):
        x, y = D.my_share(x, y, rank, world)
        opt.zero_grad()
        D.local_loss(model, x, y).backward()
        opt.step()
    return {"weights": D.flat(model), "grads": opt.grad_numbers()}


def exercise_7():
    zero2 = D.launch(train_zero2, 2)
    dp = D.launch(D.train_dp, 2)
    print("Exercise 7:", D.same(zero2[0], dp[0]), [z["grads"] for z in zero2])


def split_attention(rank, world):
    """Attention split across processes by heads: each process its own heads and its shared head."""
    sys.path.insert(0, str(D.CH / "ch13"))
    from rope import rope_angles, rotate
    model, _ = D.model_and_batches()
    attn = model.blocks[0].attn
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, P.T, P.CFG["d"], generator=g)
    with torch.no_grad():
        whole = attn(x)[0]
        B, T, d = x.shape
        h, dh = attn.n_heads, attn.d_h
        kv = attn.W_k.weight.shape[0] // dh
        q_rows = slice(rank * h // world * dh, (rank + 1) * h // world * dh)
        kv_rows = slice(rank * kv // world * dh, (rank + 1) * kv // world * dh)
        heads = lambda z: z.view(B, T, -1, dh).transpose(1, 2)
        q = heads(x @ attn.W_q.weight[q_rows].T)
        k = heads(x @ attn.W_k.weight[kv_rows].T)
        v = heads(x @ attn.W_v.weight[kv_rows].T)
        cos, sin = rope_angles(T, dh)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        group = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, -1) @ attn.W_o.weight[:, q_rows].T
        dist.all_reduce(out)
    return (out - whole).abs().max().item()


def exercise_8():
    print("Exercise 8:", f"{D.launch(split_attention, 2)[0]:.1e}")


ALL = {1: exercise_1, 3: exercise_3, 4: exercise_4, 5: exercise_5,
       6: exercise_6, 7: exercise_7, 8: exercise_8}

if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]] or ALL:
        ALL[n]()
