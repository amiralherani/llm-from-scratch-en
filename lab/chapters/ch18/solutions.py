"""Solutions to Chapter 18's practice and challenge exercises.

    python solutions.py       # from the lab/chapters/ch18 folder, about four minutes
"""
import json
import random
import tempfile
import tracemalloc
from pathlib import Path

import numpy as np
import torch

from engine import (BOS, CORPUS, IGNORE, MODERN, STORE, bigram, build,
                    build_store, chunk_batches, fit_batches, iter_docs,
                    read, use_doc)
from mini_data import read_jsonl, remove_exact_duplicates, split_by_group
from bigram import MERGES, encode

SEEDS = (2026, 2027, 2028)


def bigger_corpus(copies, path):
    """Copies of the corpus, with texts and groups changed slightly so they are not removed as duplicates."""
    with open(path, "w", encoding="utf-8") as f:
        for c in range(copies):
            for doc in iter_docs(CORPUS):
                doc = dict(doc, id=f"{doc['id']}-{c}",
                           group_id=f"{doc['group_id']}-{c}",
                           text=doc["text"] + f" ({c})")
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def load(path):
    """Like bigram.load_data, but from a file we choose."""
    splits = split_by_group(remove_exact_duplicates(read_jsonl(path)))
    return {n: [encode(d["text"], MERGES) for d in part]
            for n, part in splits.items()}


def exercise_4(copies=(1, 4)):
    """Memory in megabytes: (remaining, peak) for the two methods, for each number of copies."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for k in copies:
            bigger_corpus(k, tmp / "corpus.jsonl")
            tracemalloc.start()
            data = load(tmp / "corpus.jsonl")
            naive = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            del data
            tracemalloc.start()
            build_store(tmp / "corpus.jsonl", tmp / "tokens")
            stream = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            out[k] = {"naive": tuple(round(b / 1e6, 2) for b in naive),
                      "stream": tuple(round(b / 1e6, 2) for b in stream)}
    return out


def exercise_5(repeats=1000, batches=100):
    """The most that is allocated (megabytes) for a hundred batches: the order as a tensor, then as a Python list."""
    def as_list(tokens, T=128, size=6, seed=1):
        g = torch.Generator().manual_seed(seed)
        n = (len(tokens) - 1) // T
        order = torch.randperm(n, generator=g).tolist()   # the change
        for i in range(0, n, size):
            rows = [tokens[j * T: j * T + T + 1] for j in order[i:i + size]]
            yield np.stack(rows)

    big = STORE / "big.bin"
    np.tile(np.fromfile(STORE / "train.bin", dtype=np.uint16), repeats).tofile(big)
    out = {}
    for name, make in (("tensor", lambda t: chunk_batches(t, seed=1)),
                       ("list", as_list)):
        tokens = np.memmap(big, dtype=np.uint16, mode="r")
        tracemalloc.start()
        for k, _ in zip(range(batches), make(tokens)):
            pass
        out[name] = round(tracemalloc.get_traced_memory()[1] / 1e6, 2)
        tracemalloc.stop()
        del tokens
    big.unlink()
    return out


def exercise_6(seeds=SEEDS):
    """Segments of 64 with an offset, and 12 in a batch: the validation loss for each seed."""
    torch.set_num_threads(1)
    data, tokens = bigram.load_data(), read("train")
    batches = lambda s: chunk_batches(tokens, T=64, size=12, seed=s, shift=True)
    return {s: round(fit_batches(use_doc(build(MODERN, s)), batches,
                                 data["val"])[1], 3) for s in seeds}


def sequential(tokens, seed, T=128):
    """The segments in file order, with a random offset, as if they came as a stream."""
    g = torch.Generator().manual_seed(seed)
    start = int(torch.randint(T, (1,), generator=g))
    for j in range((len(tokens) - 1 - start) // T):
        yield np.asarray(tokens[start + j * T: start + j * T + T + 1])


def buffered(tokens, seed, K, size=6):
    """A shuffle buffer of K segments."""
    rng, buf, out = random.Random(seed), [], []
    for chunk in sequential(tokens, seed):
        buf.append(chunk)
        if len(buf) == K:
            out.append(buf.pop(rng.randrange(K)))
    rng.shuffle(buf)
    out += buf
    for i in range(0, len(out), size):
        c = torch.from_numpy(np.stack(out[i:i + size]).astype(np.int64))
        x, y = c[:, :-1], c[:, 1:].clone()
        y[y == BOS] = IGNORE
        yield x, y


def exercise_7(sizes=(6, 24), seeds=SEEDS):
    torch.set_num_threads(1)
    data, tokens = bigram.load_data(), read("train")
    return {K: {s: round(fit_batches(use_doc(build(MODERN, s)),
                                     lambda e: buffered(tokens, e, K),
                                     data["val"])[1], 3) for s in seeds}
            for K in sizes}


def shard(tokens, size, out):
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, i in enumerate(range(0, len(tokens), size)):
        paths.append(out / f"train_{k:03d}.bin")
        np.asarray(tokens[i:i + size]).tofile(paths[-1])
    return paths


def shard_batches(paths, T=128, size=6, seed=None):
    """Segments from many files: (file number, segment number), and no segment crosses two files."""
    files = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
    places = [(f, j) for f, t in enumerate(files)
              for j in range((len(t) - 1) // T)]
    if seed is not None:
        random.Random(seed).shuffle(places)
    for i in range(0, len(places), size):
        rows = [files[f][j * T: j * T + T + 1] for f, j in places[i:i + size]]
        c = torch.from_numpy(np.stack(rows).astype(np.int64))
        x, y = c[:, :-1], c[:, 1:].clone()
        y[y == BOS] = IGNORE
        yield x, y


def exercise_8(size=2048):
    tokens = read("train")
    one = sum(int((y != IGNORE).sum()) for _, y in chunk_batches(tokens))
    with tempfile.TemporaryDirectory() as tmp:
        paths = shard(tokens, size, Path(tmp))
        many = sum(int((y != IGNORE).sum()) for _, y in shard_batches(paths))
        n = len(paths)
    return {"files": n, "one_file": one, "shards": many}


if __name__ == "__main__":
    if not (STORE / "train.bin").exists():
        build_store(CORPUS, STORE)
    print("4:", exercise_4())
    print("5:", exercise_5())
    print("6:", exercise_6())
    print("7:", exercise_7())
    print("8:", exercise_8())
