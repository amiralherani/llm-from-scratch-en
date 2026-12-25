# The cumulative project of *LLM from Scratch*

This folder holds the complete project that the book builds, chapter by chapter: a small language model trained from scratch on Arabic and English text, with its tokenizer, data contracts, training, alignment, evaluation, inference engine and release.

It is a teaching project. The final model has 918,656 parameters, a vocabulary of 1,024 tokens and a context of 256 tokens. It was trained on a CPU and is not meant for use: Chapter 40's model card says what it knows and what it does not know.

## Layout

| Folder | What it holds |
|---|---|
| `src/arabic_llm/` | the project's package: tokenizer, data, model blocks, training, evaluation, inference and serving |
| `src/ar.py`, `src/ar.json` | the Arabic data the experiments use, by the Latin names the book uses, so no Arabic letter is typed in the code |
| `scripts/` | the scripts that run, reproduce and audit each chapter's experiment |
| `tests/` | the unit tests, about 1,900 of them |
| `configs/` | the frozen configurations of every experiment, with the fingerprints of the files they depend on |
| `data/` | the small original data sets and their data cards (`DATACARD.md` in each chapter's folder) |
| `artifacts/` | the reports, manifests and small weights the experiments wrote |

## Running

From this folder, with Python 3.12 and PyTorch 2.5.1 (CPU) as in Section 3.1 of the book:

```bash
export PYTHONPATH=src
python -m unittest discover -s tests
```

A few tests need the trained weights in `lab/data`; the lab's `README.md` says how to get them. Each chapter's own scripts are named after it, such as `scripts/run_ch23.py` and `scripts/reproduce_ch23.py`.

## What the numbers mean

Every number in the book was measured on two machines, and the experiments here write the reports it quotes. Fingerprints (SHA-256) tie each result to the exact files that produced it: a configuration pins the code and data it depends on, so a changed file is caught before an experiment runs.

The English lab's code is the same as the Arabic lab's; only its comments, docstrings and messages are in English, and its Arabic data is read by name through `ar()`. Because the source files differ in their text, their fingerprints in `configs/` and `artifacts/` were pinned again for this lab. The numbers are unchanged.

`docs/` holds English versions of the project's engineering records that its code reads (the contract and handoff notes of some chapters). The full set of these records, for every chapter, is in Arabic in the Arabic edition's lab.
