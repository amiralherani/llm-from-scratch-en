"""The complete pipeline from Chapter 37, as written in the text.

    python pipeline.py [run]       # from the lab/chapters/ch37 folder

From web texts to the engine, in stages that record the fingerprint of every input and output, so we do not
rerun a stage when nothing before it changed, and we know which outputs come back as they were.
"""
import hashlib
import json
import modulefinder
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

CH = Path(__file__).resolve().parents[1]
LAB = CH.parent
sys.path[:0] = [str(CH / c) for c in ("ch23", "ch24", "ch25", "ch34",
                                       "ch36")]
import corpus as Cp  # noqa: E402
import harness as H  # noqa: E402
import pretrain as P  # noqa: E402
import serve as V  # noqa: E402

S, I, C, R, K, D = H.S, H.I, H.C, H.R, H.K, H.D
ROOT = LAB / "data/pipeline"


def sha(path):
    """A file's fingerprint: the SHA-256 of all its bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_of(entry):
    """The chapter files a file imports, directly or through others, and their fingerprints."""
    dirs = sorted(str(d) for d in CH.glob("ch[0-9]*") if d.is_dir())
    finder = modulefinder.ModuleFinder(path=dirs,
                                       excludes=["torch", "numpy"])
    finder.run_script(str(CH / entry))
    files = {str(CH / entry)}
    for m in finder.modules.values():
        if m.__file__ and Path(m.__file__).is_relative_to(CH):
            files.add(m.__file__)
    return {Path(f).relative_to(CH).as_posix(): sha(f)
            for f in sorted(files)}


def environment():
    """What may change the numbers without a line of our code changing."""
    return {"python": platform.python_version(),
            "torch": torch.__version__, "numpy": np.__version__,
            "system": platform.system(), "machine": platform.machine(),
            "threads": torch.get_num_threads()}


def run_corpus(root, params):
    Cp.prepare(params["vocab"], out=root / "tokens")


def run_pretrain(root, params):
    tokens = Cp.read("train", out=root / "tokens")
    state = P.fresh(params["seed"])
    P.pretrain(state, tokens, root / "pretrain")


def run_instructions(root, params):
    I.write(I.build(), root / "instructions")


def chat_model(root):
    """The fine-tuned model from the run folder, with the three role tokens."""
    model = C.add_tokens(P.load_model(root / "pretrain/best.pt"), 3)
    model.load_state_dict(torch.load(root / "sft/best.pt",
                                     weights_only=True))
    return model.eval()


def run_sft(root, params):
    model = C.add_tokens(P.load_model(root / "pretrain/best.pt"), 3)
    data = {k: S.encode_all(I.read(k, root / "instructions"))
            for k in ("train", "val")}
    S.finetune(model, data["train"], data["val"], seed=params["seed"],
               out=root / "sft")


def run_evaluate(root, params):
    model = chat_model(root)
    out = {}
    for name, records in (("heldout", H.load_heldout()),
                          ("old_test", I.read("test",
                                              root / "instructions"))):
        rows = H.run(model, records)
        states, n, tasks = H.card(rows)
        out[name] = {"correct": states.get("correct", 0), "n": n,
                     "states": dict(sorted(states.items())),
                     "tasks": tasks}
    (root / "evaluate.json").write_text(json.dumps(out, indent=1))


def run_serve(root, params):
    model = chat_model(root)
    held = H.load_heldout()
    reqs = [V.request(i, D.ask(r), 12) for i, r in enumerate(held)]
    res = V.serve(model, reqs, params["slots"])
    answers = {r["id"]: r["out"] for r in res["done"]}
    same = sum(K.generate_cached(model, D.ask(r), 12, temperature=0)[0]
               == answers[i] for i, r in enumerate(held))
    out = {"requests": len(reqs), "same_as_alone": same,
           "steps": res["steps"],
           "tokens": sum(len(a) for a in answers.values())}
    (root / "serve.json").write_text(json.dumps(out, indent=1))


TOKENS = ["merges.json", "train.bin", "ar_val.bin", "en_val.bin",
          "ar_test.bin", "en_test.bin"]
STAGES = [
    {"name": "corpus", "entry": "ch23/corpus.py", "run": run_corpus,
     "params": {"vocab": 2048},
     "inputs": ["data/web/ar.jsonl", "data/web/en.jsonl"],
     "outputs": [f"tokens/{f}" for f in TOKENS]},
    {"name": "pretrain", "entry": "ch23/pretrain.py",
     "run": run_pretrain, "params": {"seed": 2026},
     "inputs": ["tokens/train.bin", "data/web_tokens/ar_val.bin",
                "data/web_tokens/en_val.bin"],
     "outputs": ["pretrain/best.pt", "pretrain/log.csv"]},
    {"name": "instructions", "entry": "ch24/instructions.py",
     "run": run_instructions, "params": {},
     "inputs": ["project/data/ch24/train.jsonl",
                "project/data/ch24/val.jsonl",
                "project/data/ch24/test.jsonl"],
     "outputs": ["instructions/train.jsonl", "instructions/val.jsonl",
                 "instructions/test.jsonl"]},
    {"name": "sft", "entry": "ch25/sft.py", "run": run_sft,
     "params": {"seed": 2026},
     "inputs": ["pretrain/best.pt", "instructions/train.jsonl",
                "instructions/val.jsonl",
                "data/web_tokens/merges.json"],
     "outputs": ["sft/best.pt"]},
    {"name": "evaluate", "entry": "ch34/harness.py",
     "run": run_evaluate, "params": {},
     "inputs": ["sft/best.pt", "instructions/test.jsonl",
                "data/heldout34/heldout.jsonl"],
     "outputs": ["evaluate.json"]},
    {"name": "serve", "entry": "ch36/serve.py", "run": run_serve,
     "params": {"slots": 8},
     "inputs": ["sft/best.pt", "data/heldout34/heldout.jsonl"],
     "outputs": ["serve.json"]},
]


def where(name, root):
    """In the run folder, or in the lab if it starts with data/ or project/."""
    if name.startswith(("data/", "project/")):
        return LAB / name
    return root / name


def fingerprint(stage, root):
    """A stage's dependencies: input and code hashes, and parameters."""
    return {"inputs": {n: sha(where(n, root)) for n in stage["inputs"]},
            "code": code_of(stage["entry"]),
            "params": stage["params"]}


def outputs_of(stage, root):
    return {n: sha(where(n, root)) for n in stage["outputs"]
            if where(n, root).exists()}


def run(root=ROOT / "run", stages=STAGES, log=print):
    """Runs the stages in order, skipping those with nothing changed."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    for stage in stages:
        fp = fingerprint(stage, root)
        old = manifest.get(stage["name"], {})
        outs = outputs_of(stage, root)
        if old.get("fingerprint") == fp and old.get("outputs") == outs \
                and len(outs) == len(stage["outputs"]):
            log(stage["name"], "skipped")
            continue
        t0 = time.perf_counter()
        torch.manual_seed(0)
        stage["run"](root, stage["params"])
        manifest[stage["name"]] = {
            "fingerprint": fp, "outputs": outputs_of(stage, root),
            "seconds": round(time.perf_counter() - t0, 1),
            "environment": environment()}
        path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
        log(stage["name"], "ran", manifest[stage["name"]]["seconds"])
    return manifest


if __name__ == "__main__":
    run()
