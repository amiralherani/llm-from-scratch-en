<p align="center"><a href="https://amiralherani.github.io/llm-from-scratch-en/">Website</a> · <a href="lab/README.md">The lab</a> · <a href="https://github.com/amiralherani/llm-from-scratch">Arabic edition</a></p>

<p align="center"><img src="docs/assets/cover_front_en.jpg" width="300" alt="The book's cover"></p>

# LLM from Scratch — the companion lab

**Building a Large Language Model, Byte by Byte.** Dr. Amir Al-Herani, second edition, Dar Al-Jundi for Publishing and Distribution, Jerusalem, 2026. Translated from the Arabic.

A university textbook that builds a complete Arabic–English large language model from the first byte to a tuned model released with its own card. The reader writes every piece by hand: the tokenizer, attention, the modern transformer (RMSNorm, RoPE, GQA, SwiGLU), pretraining on web text, instruction tuning, DPO and GRPO, statistical evaluation, and a generation engine with a key-value cache, quantization and speculative decoding, plus tool calling. Every number in the book was measured, on two machines. A QR code in the book leads to this repository.

This is the lab of the English edition. Its code, comments and messages are in English, and nothing in it asks you to type an Arabic letter: Arabic data that a program needs is read by its Latin name, as in `ar("qamar")` ("moon"). The model still learns from Arabic and English web text, so some programs print Arabic text; the book says what each such output means. The Arabic edition has its own lab, at [amiralherani/llm-from-scratch](https://github.com/amiralherani/llm-from-scratch).

| Chapters | Stage | What you come away with |
|---|---|---|
| 1 to 11 | From text to a first transformer | A small, complete model you train and measure |
| 12 to 17 | The modern model | The components today's large models are built from |
| 18 to 23 | Pretraining | A model that learned from Arabic and English web text |
| 24 to 29 | Post-training | A model that answers, and a way to tell whether it improved |
| 30 to 36 | Generation and serving | An engine that generates fast and serves many requests |
| 37 to 40 | The full pipeline | A released final model, rebuilt by one command |
| 41 to 42 | Toward real scale | Scaling laws you measure yourself, and distributed training you build by hand |
| Appendix B | Your code on an open model | The Qwen3-0.6B weights in the book's own architecture, downloaded from their official page, not stored here |

## What is in the repository

| Path | What it holds |
|---|---|
| `lab/chapters/chNN/` | Each chapter's files and notebook, its eight exercises with answers (`EXERCISES_EN.md`), and their programmatic solutions (`solutions.py`) |
| `lab/project/` | The cumulative project: the `arabic_llm` package that grows chapter by chapter, with its tests and configs |
| `lab/lab_check.py` | Checks that your environment is ready, and that each chapter's examples give what the book shows |
| `weights/` | The trained weights of the book's models, as a convenience only: for whoever wants to continue a chapter without waiting for the training before it |
| `docs/` | The book's website, on GitHub Pages |

## Running it

```bash
git clone https://github.com/amiralherani/llm-from-scratch-en.git
cd llm-from-scratch-en/lab
python lab_check.py
```

Chapter 1 needs only Python 3.10 or later. From Chapter 3 on it needs PyTorch, and the CPU is enough. The details of each chapter are in [`lab/README.md`](lab/README.md).

The data is not stored in the repository: the reader downloads and builds it by running the chapters, as the book explains. The trained weights are in [`weights/`](weights/README.md), as a convenience only. Chapter 37 gathers everything into one pipeline that rebuilds the final model from raw web text.

## Citing the book

Al-Herani, A. (2026). *LLM from Scratch: Building a Large Language Model, Byte by Byte* (2nd ed., translated from the Arabic *Sina'at al-Namadhij al-Lughawiya al-Kabira min al-Sifr*). Jerusalem: Dar Al-Jundi for Publishing and Distribution.

## License

The lab's code and weights are released under the MIT License; see [`LICENSE`](LICENSE). The text of the book is © 2026 Dar Al-Jundi for Publishing and Distribution, all rights reserved.
