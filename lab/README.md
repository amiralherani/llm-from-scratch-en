# The lab of *LLM from Scratch*

Here is all the code the book builds, from the first byte to a trained language model. This is the English lab: its code, comments and messages are in English, and nothing in it asks you to type an Arabic letter. Arabic data that a program needs is read by its Latin name, as in `ar("qamar")` ("moon"), from `project/src/ar.json`.

| Folder | What it holds | When to use it |
|---|---|---|
| `chapters/` | A notebook and short files for each chapter | While you read |
| `project/` | The cumulative project: code, tests, data and weights | When a chapter sends you to it |

## Start here

Chapter 1 needs no library, only Python 3.10 or later:

```bash
python lab_check.py
```

Then choose what suits you:

- **The interactive tool:** open `chapters/ch01/bpe_playground.html` in a browser. It works offline, with nothing to install.
- **The experiment on real text:** `python chapters/ch01/real_text.py`.
- **The notebook:** `chapters/ch01/ch01_lab.ipynb` in Jupyter or Google Colab.

Every chapter from 1 to 42, and Appendix B, has the same three things: its experiment script, `solutions.py` for its exercises, and the notebook `chNN_lab.ipynb`. From Chapter 3 on they need PyTorch, and the CPU is enough. The times below are from our machine.

| Chapter | Run | What it does |
|---|---|---|
| 2 | `python chapters/ch02/experiments.py` (about half a minute) | The effect of repetition, of leakage, the relative cost of languages, and the project experiment |
| 3 | `python chapters/ch03/mini_batch.py` | The batch, and a learning experiment |
| 4 | `python chapters/ch04/budget.py` | The memory and compute budget |
| 5 | `python chapters/ch05/bigram.py` | Trains the bigram model and writes text, in a few seconds |
| 6 | `python chapters/ch06/norm.py` | Layers without normalization and with it |
| 7 | `python chapters/ch07/attention.py` | Trains the "bag" model and tests it on examples it has not seen |
| 8 | `python chapters/ch08/causal.py` | The cheating model and the causal model, and the heads experiment |
| 9 | `python chapters/ch09/ffn.py` | The "same language?" model with attention alone and with the feed-forward layer |
| 10 | `python chapters/ch10/transformer.py` | Counts the first full transformer's parameters, and tries eight blocks with and without residual connections |
| 11 | `python chapters/ch11/training.py` | Early stopping, generation, and data sizes; writes `chapters/ch11/best.pt`, which is not in the repository |
| 12 | `python chapters/ch12/rmsnorm.py` | Layer norm against RMSNorm, paired, with three seeds; `solutions.py` takes about six minutes |
| 13 | `python chapters/ch13/rope.py` (about three minutes) | The distance task, and a position table, no positions and RoPE on the corpus |
| 14 | `python chapters/ch14/gqa.py` (about two minutes) | Four, two and one key-value heads, with three seeds |
| 15 | `python chapters/ch15/swiglu.py` (about three minutes) | GELU against SwiGLU, with two budgets and three seeds |
| 16 | `python chapters/ch16/modern.py` (about seven minutes) | The classic and the modern model, and the eight add-and-remove experiments |
| 17 | `python chapters/ch17/fast.py` | The memory and time of our attention and of the fast function at different lengths; time differs from one machine to another |
| 18 | `python chapters/ch18/engine.py` | Builds and checks the token files in `data/tokens`, which are generated, not stored |
| 19 | `python chapters/ch19/learning.py` | Our AdamW against PyTorch's |
| 20 | `python chapters/ch20/mixed.py` | 32 bits, bfloat16 and gradient accumulation, with three seeds |
| 21 | `python chapters/ch21/resume.py`, then `--resume F` | Trains in one go, then resumes from a checkpoint in a new process; `data/checkpoints` is generated |
| 22 | `python chapters/ch22/monitor.py` | Three runs (healthy, memorizing, exploding), logged in `data/logs` |
| 23 | `python chapters/ch23/corpus.py`, then `python chapters/ch23/pretrain.py` | Downloads about 60 MB of web text (FineWeb2-HQ and FineWeb-Edu, ODC-By), cleans it, learns the tokenizer and writes `data/web_tokens` (two to five minutes); then pretrains from scratch into `data/pretrain` (two to six minutes), with `--resume` if interrupted. The source and license are in `data/web/README.md` |
| 24 | `python chapters/ch24/instructions.py` | Writes the instruction data in `data/instructions`, with its card; needs the base model of Chapter 23 |
| 25 | `python chapters/ch25/sft.py` (under a minute) | Fine-tunes the base model and keeps the best weights in `data/sft/best.pt` |
| 26 | `python chapters/ch26/dpo.py` (about a minute) | Builds preference pairs from the tuned model's mistakes and trains DPO, into `data/dpo` |
| 27 | `python chapters/ch27/reward.py` (about a minute) | Measures the learning signal with the verifier, eight samples per question |
| 28 | `python chapters/ch28/grpo.py` (about four minutes) | GRPO with the verifier's reward, three hundred steps, into `data/grpo` |
| 29 | `python chapters/ch29/evaluate.py` (about five minutes the first time) | Measures every model the same way, tunes with four more seeds in `data/sft_seeds`, and compares question by question |
| 30 | `python chapters/ch30/decode.py` (under a minute) | Generates from web-text openings with every way of choosing, and measures repetition and probability |
| 31 | `python chapters/ch31/cache.py` (under a minute) | Generation time with and without the key-value cache |
| 32 | `python chapters/ch32/quant.py` (under a minute) | Quantizes the tuned model seven ways, with size, correct answers, gains and losses |
| 33 | `python chapters/ch33/spec.py` (under a minute) | Speculative decoding with a bigram table as the draft |
| 34 | `python chapters/ch34/harness.py` | Builds and freezes the new test set, and prints its fingerprint |
| 35 | `python chapters/ch35/tools.py` (under a minute) | Tunes the model to call a tool if its weights are missing, then measures the agent loop |
| 36 | `python chapters/ch36/serve.py` (under a minute) | Serves 65 requests with three schedules |
| 37 | `python chapters/ch37/pipeline.py` (about ten minutes the first time, a second after) | Runs the whole pipeline in `data/pipeline/run`, from web text to the engine |
| 38 | `python chapters/ch38/final.py` (about ten minutes, after the pipeline) | The pilot and the full training of a 1.25 million parameter model; `solutions.py` takes about a quarter of an hour |
| 39 | `python chapters/ch39/align.py` (about five minutes, after Chapter 38) | Tunes both models with three seeds each and measures the six on the frozen set |
| 40 | `python chapters/ch40/release.py` (seconds, after Chapter 39) | Writes the release in `data/pipeline/run/release`: the model, its tokenizer, config, card and fingerprints, then loads it after checking them and asks it |
| 41 | `python chapters/ch41/scaling.py` (about forty minutes; resumes where it stopped) | Trains the scaling-law grid, freezes the prediction, tests it, then trains two models with Chapter 38's compute |
| 42 | `python chapters/ch42/distributed.py` (a few minutes) | Processes exchanging numbers with gloo: the ring all-reduce, data parallelism, optimizer state sharding, the DistributedDataParallel check, and tensor parallelism |
| B | `python chapters/appb/open_model.py` (downloads about 1.5 GB once) | Downloads the Qwen3-0.6B weights (Apache 2.0) to `data/qwen3-0.6b`, loads them into the Chapter 16 model, and asks it. The weights are not from this book and are not part of this repository |

Ask the released model your own question:

```bash
python chapters/ch40/release.py "Write this word again: house"
```

## The exercises

Each chapter from 1 to 42, and Appendix B, has a `chapters/chNN/EXERCISES_EN.md` file: eight exercises on three levels, for understanding, for practice and for challenge, with full answers at its end. The programmatic solutions of the practice and challenge exercises are in `chapters/chNN/solutions.py`. The numbers in the answers were measured on two machines, and may differ a little on yours.

## Arabic text in the terminal

The model learns from web text in Arabic and English, so some programs print Arabic text. You do not need to read it: the book says what each such output means. If your terminal shows boxes instead of letters, see Section 0.7 of the book.

## The cumulative project

The code in `project/` was run and tested on Linux with Python 3.12 and PyTorch 2.5.1. The Chapter 1 lab was also tested on Windows with Python 3.13.

```bash
cd project
PYTHONPATH=src python -m unittest discover -s tests
```

On Windows PowerShell:

```powershell
cd project
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -p "test_tokenizer.py"
```

**Known limits**

- The Chapter 38 model is a small teaching model, and does not answer correctly. Do not use it as an assistant.
- The full checkpoints (such as the Base weights) load only in an environment matching the training environment.
- The book's text is not here, so the inventory test `test_parent_inventory_is_pinned` and `audit_ch40.py --verify-final-manifest` fail here. This is expected, as are three other tests that need runs not stored in the repository (the Chapter 36 model, the Chapter 40 runtime and the Chapter 38 exact restore).
