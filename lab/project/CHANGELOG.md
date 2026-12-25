# Changelog

The project grew in seven stages, one chapter at a time. Each stage was closed by its tests, a reproduction of its experiments byte for byte, and an independent audit.

## S07: Chapters 37–40, the final model (1.0.0)
- CH37: a complete pipeline from web text to a running engine, with fingerprints for every stage's inputs and outputs, on a small smoke model.
- CH38: final pretraining of a model three and a half times larger (918,656 parameters), with a plan written and frozen before training.
- CH39: fine-tuning the two models with the same recipe and three seeds, and comparing them on the frozen set.
- CH40: the release: the model, its tokenizer, its configuration, its card and the fingerprints of its files, checked before loading.

## S06: Chapters 30–36, inference
- The generation engine, the key-value cache, weight quantization (INT8 and INT4), speculative decoding, the evaluation harness, tool calling and the serving engine.

## S05: Chapters 24–29, post-training
- The chat format and instruction data, instruction fine-tuning (SFT), DPO, verifiable rewards, GRPO and post-training evaluation.

## S04: Chapters 18–23, pretraining
- The data engine, AdamW and its schedule, mixed precision and gradient accumulation, checkpoints and resuming, monitoring, and full pretraining on a larger corpus.

## S03: Chapters 12–17, the modern model
- RMSNorm, RoPE, grouped-query attention, SwiGLU, the modern model in one class, and fast attention.

## S02: Chapters 6–11, the classical transformer
- Layer normalization, attention, causal multi-head attention, the feed-forward network, the full transformer, and its training.

## S01: Chapters 1–5, from bytes to the first model
- The byte-level BPE tokenizer, data and splits, tensors and batches, the parameter and memory budget, and the bigram model.
