"""Distributed training from Chapter 42, as written in the text.

    python distributed.py       # from lab/chapters/ch42: all the chapter's experiments

Separate Python processes on the same machine, exchanging numbers with the gloo library
from torch.distributed. So it needs no GPU, and runs on Windows, Linux and macOS.
"""
import math
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch22"), str(CH / "ch23")]
import pretrain as P  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # Windows terminal

SEED, STEPS = 2026, 30
IGNORE = -100              # the target whose loss we do not count, from Chapter 18


# ---------------------------------------------------------------- launching

def _entry(rank, world, init, out, fn, args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init, rank=rank,
                            world_size=world)
    result = fn(rank, world, *args)
    torch.save(result, Path(out) / f"{rank}.pt")
    dist.barrier()          # we do not close the group ourselves: it closes when the process ends


def free_port():
    """An unused TCP port on this machine, where the processes first meet."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(fn, world, *args):
    """Runs fn(rank, world, *args) in world processes, and returns what each process returned."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        init = f"tcp://127.0.0.1:{free_port()}?use_libuv=0"  # torch on Windows is built without libuv
        os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")  # network warnings
        mp.spawn(_entry, args=(world, init, tmp, fn, args), nprocs=world,
                 join=True)
        return [torch.load(Path(tmp) / f"{r}.pt", weights_only=False)
                for r in range(world)]


def hello(rank, world):
    """Each process knows its number and the number of processes, then sums all the numbers."""
    t = torch.tensor([float(rank)])
    dist.all_reduce(t)
    return rank, world, t.item()


# ---------------------------------------------------------------- the ring all-reduce

def ring_all_reduce(t):
    """Sums t over all processes, in each: send right, receive left."""
    r, w = dist.get_rank(), dist.get_world_size()
    chunks = list(t.view(-1).chunk(w))
    right, left = (r + 1) % w, (r - 1) % w
    for s in range(w - 1):                      # reduce-scatter
        send, recv = (r - s) % w, (r - s - 1) % w
        buf = torch.empty_like(chunks[recv])
        req = dist.isend(chunks[send].clone(), right)
        dist.recv(buf, left)
        req.wait()
        chunks[recv] += buf
    for s in range(w - 1):                      # all-gather
        send, recv = (r - s + 1) % w, (r - s) % w
        buf = torch.empty_like(chunks[recv])
        req = dist.isend(chunks[send].clone(), right)
        dist.recv(buf, left)
        req.wait()
        chunks[recv].copy_(buf)
    return t


def compare_ring(rank, world, n, integers):
    """Our ring all-reduce against the library's all_reduce, on the same numbers."""
    g = torch.Generator().manual_seed(SEED + rank)
    x = (torch.randint(-1000, 1000, (n,), generator=g).float() if integers
         else torch.randn(n, generator=g))
    ours, theirs = ring_all_reduce(x.clone()), x.clone()
    dist.all_reduce(theirs)
    return (ours - theirs).abs().max().item()


def bandwidth(rank, world, sizes, repeat=20):
    """Milliseconds per all_reduce at each size: the mean of repeat calls in a row."""
    out = {}
    for n in sizes:
        x = torch.ones(n)
        dist.all_reduce(x)                      # one warm-up call we do not count
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(repeat):
            dist.all_reduce(x)
        out[n] = (time.perf_counter() - t0) / repeat * 1000
    return out


# ---------------------------------------------------------------- training

def model_and_batches(seed=SEED):
    torch.manual_seed(seed)
    model = P.use_doc(P.build(P.CFG, seed))
    batches = P.chunk_batches(P.read("train"), P.T, P.BATCH, seed=seed + 1,
                              shift=True)
    return model, batches


def flat(model, grad=False):
    return torch.cat([(p.grad if grad else p).detach().reshape(-1)
                      for p in model.parameters()])


def train_single(steps=STEPS, threads=None):
    """The reference: one process, and the whole batch."""
    if threads:
        torch.set_num_threads(threads)
    model, batches = model_and_batches()
    opt = P.AdamW(model.parameters(), lr=P.LR)
    first = None
    t0 = time.perf_counter()
    for _, (x, y) in zip(range(steps), batches):
        s, n = P.bigram.nll(model(x), y)
        opt.zero_grad()
        (s / n).backward()
        first = flat(model, grad=True) if first is None else first
        opt.step()
    return {"weights": flat(model), "grad": first,
            "seconds": time.perf_counter() - t0}


def my_share(x, y, rank, world):
    """This process's rows of the batch: a contiguous piece, in order."""
    return x.chunk(world)[rank], y.chunk(world)[rank]


def local_loss(model, x, y):
    """Our rows' summed loss, over the whole batch's token count."""
    s, n = P.bigram.nll(model(x), y)
    count = torch.tensor([float(n)])
    dist.all_reduce(count)
    return s / count


def sync_start(model):
    """The initial weights from process 0 to everyone."""
    for p in model.parameters():
        dist.broadcast(p.data, src=0)


def sum_grads(model, how="each"):
    """The sum of the gradients from every process, in every process."""
    params = list(model.parameters())
    if how == "bucket":                         # one message for all the gradients
        g = flat(model, grad=True)
        dist.all_reduce(g)
        i = 0
        for p in params:
            p.grad.copy_(g[i:i + p.numel()].view_as(p))
            i += p.numel()
        return
    for p in params:                            # one message per matrix
        ring_all_reduce(p.grad) if how == "ring" else dist.all_reduce(p.grad)


def train_dp(rank, world, steps=STEPS, how="each"):
    """Data-parallel training by hand: each process takes part of the batch."""
    model, batches = model_and_batches()
    sync_start(model)
    opt = P.AdamW(model.parameters(), lr=P.LR)
    talk, first = 0.0, None
    t0 = time.perf_counter()
    for _, (x, y) in zip(range(steps), batches):
        x, y = my_share(x, y, rank, world)
        opt.zero_grad()
        local_loss(model, x, y).backward()
        t1 = time.perf_counter()
        sum_grads(model, how)
        talk += time.perf_counter() - t1
        first = flat(model, grad=True) if first is None else first
        opt.step()
    return {"weights": flat(model), "grad": first,
            "seconds": time.perf_counter() - t0, "talk": talk}


class ShardedAdamW:
    """ZeRO stage 1: AdamW state for this process's share only."""

    def __init__(self, params, lr):
        self.params = list(params)
        self.rank, world = dist.get_rank(), dist.get_world_size()
        self.owner, load = [], [0] * world
        for p in sorted(self.params, key=lambda p: -p.numel()):
            r = load.index(min(load))           # least loaded gets it
            load[r] += p.numel()
            self.owner.append((p, r))
        mine = [p for p, r in self.owner if r == self.rank]
        self.inner = P.AdamW(mine, lr=lr)
        self.load = load

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for p, r in self.owner:                 # gradient to owner
            dist.reduce(p.grad, dst=r)
        self.inner.step()
        for p, r in self.owner:                 # weight from owner to all
            dist.broadcast(p.data, src=r)

    def state_numbers(self):
        return sum(m.numel() + v.numel()
                   for m, v in zip(self.inner.m, self.inner.v))


def train_zero(rank, world, steps=STEPS):
    model, batches = model_and_batches()
    sync_start(model)
    opt = ShardedAdamW(model.parameters(), lr=P.LR)
    for _, (x, y) in zip(range(steps), batches):
        x, y = my_share(x, y, rank, world)
        opt.zero_grad()
        local_loss(model, x, y).backward()
        opt.step()
    return {"weights": flat(model), "state": opt.state_numbers(),
            "load": opt.load}


def train_ddp(rank, world, steps=STEPS, global_mean=True):
    """For checking only: PyTorch's DistributedDataParallel, on the same data.

    DDP averages the gradients across processes. If we give it each process's own mean
    loss, the gradient becomes a mean of means. With global_mean we give it what restores
    the mean over the whole batch: our loss multiplied by the number of processes.
    """
    from torch.nn.parallel import DistributedDataParallel as DDP
    model, batches = model_and_batches()
    ddp = DDP(model)
    opt = P.AdamW(model.parameters(), lr=P.LR)
    first = None
    for _, (x, y) in zip(range(steps), batches):
        x, y = my_share(x, y, rank, world)
        opt.zero_grad()
        if global_mean:
            loss = local_loss(ddp, x, y) * world
        else:
            s, n = P.bigram.nll(ddp(x), y)
            loss = s / n
        loss.backward()
        first = flat(model, grad=True) if first is None else first
        opt.step()
    return {"weights": flat(model), "grad": first}


def counts(steps=STEPS, world=2):
    """In how many steps did the number of counted tokens differ between parts of the batch?"""
    _, batches = model_and_batches()
    differ = 0
    for _, (x, y) in zip(range(steps), batches):
        n = [int((part != IGNORE).sum()) for part in y.chunk(world)]
        differ += len(set(n)) > 1
    return differ


# ---------------------------------------------------------------- splitting the layer

def split_ffn(rank, world):
    """The feed-forward network split across processes: rows of gate and up, columns of down."""
    model, _ = model_and_batches()
    ffn = model.blocks[0].ffn
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4, P.T, P.CFG["d"], generator=g)
    with torch.no_grad():
        whole = ffn(x)
        gate = ffn.gate.weight.chunk(world, dim=0)[rank]   # f/world rows
        up = ffn.up.weight.chunk(world, dim=0)[rank]
        down = ffn.down.weight.chunk(world, dim=1)[rank]   # f/world columns
        h = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
        out = h @ down.T                        # part of the output
        dist.all_reduce(out)                    # the sum of the parts: the whole output
    return {"diff": (out - whole).abs().max().item(),
            "share": gate.numel() + up.numel() + down.numel(),
            "whole": sum(p.numel() for p in ffn.parameters())}


def same(a, b, what="weights"):
    """The largest difference between two results, in the weights or in the first step's gradient."""
    return (a[what] - b[what]).abs().max().item()


def check():
    """A quick check for lab_check.py: two processes, the ring all-reduce, and splitting the layer."""
    assert launch(hello, 2) == [(0, 2, 1.0), (1, 2, 1.0)]
    assert launch(compare_ring, 2, 101, True) == [0.0, 0.0]
    split = launch(split_ffn, 2)[0]
    assert split["diff"] < 1e-6 and 2 * split["share"] == split["whole"]


if __name__ == "__main__" and "--check" in sys.argv:
    check()
elif __name__ == "__main__":
    print(launch(hello, 4))
    print("ring:", launch(compare_ring, 4, 1000, True)[0],
          launch(compare_ring, 4, 1000, False)[0])
    single = train_single(threads=2)
    dp = launch(train_dp, 2)
    ring = launch(train_dp, 2, STEPS, "ring")
    bucket = launch(train_dp, 2, STEPS, "bucket")
    zero = launch(train_zero, 2)
    ddp = launch(train_ddp, 2)
    naive = launch(train_ddp, 2, STEPS, False)
    print("dp vs single:", same(dp[0], single), "ranks:", same(dp[0], dp[1]))
    print("ring vs dp:", same(ring[0], dp[0]))
    print("zero vs dp:", same(zero[0], dp[0]), [z["state"] for z in zero])
    print("ddp vs dp:", same(ddp[0], dp[0]), "naive:", same(naive[0], dp[0]),
          "steps with unequal counts:", counts())
    print("bucket vs dp:", same(bucket[0], dp[0]))
    print("seconds:", round(single["seconds"], 2),
          [(round(r[0]["seconds"], 2), round(r[0]["talk"], 2))
           for r in (dp, bucket)])
    print(launch(bandwidth, 2, [10 ** k for k in range(3, 8)])[0])
    print(launch(split_ffn, 2)[0])
