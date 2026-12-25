"""The release from Chapter 40, as written in the text.

    python release.py                 # from the lab/chapters/ch40 folder
    python release.py "your question here"   # then ask the released model

A last stage in the pipeline: it gathers the model that Chapter 39's plan decided on, its tokenizer,
its configuration and its card in one folder, with a fingerprint for each file. Then we load it and check it before
we run it.
"""
import json
import shutil
import sys
from pathlib import Path

import torch

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch39")]
import align as A  # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "project/src"))
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

PL, F, P, H, E = A.PL, A.F, A.P, A.H, A.E
C, K, D, S = H.C, H.K, H.D, H.S
FILES = ["model.pt", "merges.json", "config.json", "card.json",
         "MODEL_CARD.md"]
SUMS = "SHA256SUMS"
TASKS = {"add": "addition", "copy": "copying", "max": "larger",
         "next": "next number", "translate": "translation"}


def card(root, size, seed):
    """The card from the files, not from memory: every number in it is measured."""
    res = A.results(root)
    name, other = f"{size}{seed}", f"small{seed}"
    a, b = res[other]["heldout"], res[name]["heldout"]
    gain, loss = E.paired(a, b)
    tasks = {}
    for x in b.values():
        tasks[x["task"]] = tasks.get(x["task"], 0) + x["greedy"]
    val = F.read_log(root / "big/log.csv")[-1]
    return {
        "name": f"llm-from-scratch-{name}",
        "params": sum(w.numel() for w in A.load(size, seed, root)
                      .parameters()),
        "heldout": {"correct": A.correct(res[name]), "n": len(b),
                    "by_task": dict(sorted(tasks.items())),
                    "seeds": {n: A.correct(e) for n, e in res.items()
                              if n.startswith(size)}},
        "versus_small": {"gain": gain, "loss": loss,
                         "p": round(E.sign_p(gain, loss), 4),
                         "interval": list(E.boot_groups(a, b))},
        "old_test": A.correct(res[name], "old_test"),
        "web_bits_after_sft": res[name]["bits"],
        "val_loss_before_sft": {"ar": val[1], "en": val[2]},
        "lineage": {n: PL.sha(root / n) for n in
                    ("tokens/train.bin", "big/best.pt",
                     "instructions/train.jsonl",
                     f"sft39/{name}/best.pt")},
    }


def model_card(c):
    """The model card for the reader, from the numbers in card.json alone."""
    h, vs = c["heldout"], c["versus_small"]
    tasks = ", ".join(f"{TASKS[k]} {v}"
                      for k, v in h["by_task"].items())
    seeds = ", ".join(str(v) for v in h["seeds"].values())
    low, high = vs["interval"]
    return "\n".join([
        f"# {c['name']}",
        "",
        "## What it is",
        f"A small language model with {c['params']:,} parameters,",
        "in Arabic and English, trained from scratch in the book",
        "*LLM from Scratch*.",
        "",
        "## What it was made for",
        "For learning only: to see every step from the byte to the answer.",
        "Not for use.",
        "",
        "## What it knows",
        f"- The frozen set: {h['correct']} right out of {h['n']}.",
        f"- By task, out of 24 each: {tasks}.",
        f"- With the three seeds of the same recipe: {seeds}.",
        f"- Against the base model with the same seed: it gained {vs['gain']}, and lost "
        f"{vs['loss']}, with a p-value of {vs['p']}, and a range of "
        f"{low} to {high}.",
        "",
        "## What it does not know",
        "- Addition and translation: close to zero. So trust no number and no meaning from it.",
        "- Free text: mostly correct words, with no meaning holding them together.",
        "- Anything outside Chapter 24's short questions.",
        "",
        "## The data",
        "Arabic and English web texts from Chapter 23,",
        "and questions made in Chapter 24.",
        "The fingerprints of every file are in card.json.",
        "",
    ])


def run_release(root, params):
    size, seed = params["size"], params["seed"]
    out = root / "release"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(A.path_of(size, seed, root), out / "model.pt")
    shutil.copyfile(PL.LAB / "data/web_tokens/merges.json",
                    out / "merges.json")
    cfg = A.load(size, seed, root).cfg
    files = {"config.json": cfg, "card.json": card(root, size, seed)}
    files["MODEL_CARD.md"] = model_card(files["card.json"])
    for name, value in files.items():
        if name.endswith(".md"):
            (out / name).write_text(value, encoding="utf-8",
                                    newline="\n")
            continue
        text = json.dumps(value, ensure_ascii=False, indent=1,
                          sort_keys=True)
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    lines = [f"{PL.sha(out / n)}  {n}" for n in FILES]
    (out / SUMS).write_text("\n".join(lines) + "\n", encoding="utf-8",
                            newline="\n")


STAGES = [
    {"name": "release", "entry": "ch40/release.py", "run": run_release,
     "params": {"size": "big", "seed": 2026},
     "inputs": ["sft39/big2026/best.pt", "evaluate39.json",
                "big/log.csv", "tokens/train.bin", "big/best.pt",
                "instructions/train.jsonl",
                "data/web_tokens/merges.json"],
     "outputs": [f"release/{n}" for n in FILES + [SUMS]]},
]
ALL = A.ALL + STAGES
RELEASE = PL.ROOT / "run/release"


def verify(folder=RELEASE):
    """Compares each file's fingerprint with what is written in SHA256SUMS, and returns what differs."""
    bad = []
    for line in (folder / SUMS).read_text("utf-8").splitlines():
        digest, name = line.split("  ")
        path = folder / name
        if not path.exists() or PL.sha(path) != digest:
            bad.append(name)
    return bad


def load_release(folder=RELEASE):
    """We do not load a model one of whose files changed after the release."""
    bad = verify(folder)
    if bad:
        raise ValueError(f"fingerprints that do not match: {bad}")
    merges = json.loads((folder / "merges.json").read_text("utf-8"))
    if [tuple(m) for m in merges] != S.MERGES:
        raise ValueError("the release tokenizer is not the chat tokenizer")
    cfg = json.loads((folder / "config.json").read_text("utf-8"))
    model = P.use_doc(P.build(cfg))
    model.load_state_dict(torch.load(folder / "model.pt",
                                     weights_only=True))
    return model.eval()


def ask(model, question, n_new=24):
    """One question, and one reply by the top token."""
    record = {"messages": [{"role": "user", "content": question},
                           {"role": "assistant", "content": ""}]}
    out, why = K.generate_cached(model, D.ask(record), n_new,
                                 temperature=0)
    return D.as_reply(out, why)[0]


if __name__ == "__main__":
    PL.run(PL.ROOT / "run", ALL)
    model = load_release()
    for q in sys.argv[1:] or [ar("ma al-akbar min al-'adadayn 7 wa-3?")]:
        print(q, "->", ask(model, q))
