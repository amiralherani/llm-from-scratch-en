# Sample data

Short JSONL texts written for practice (not excerpts from books or sites). Each line is one document: id and text. The document-level split is fixed in advance: train for learning, val/test for measuring only. This is not a representative sample of the quality of Arabic, of code or of dialects; it is not suitable for training a general language model, and not enough to reach 8192 meaningful tokens.

The CH01 tokenizer is trained from train.jsonl only; val/test are encoded without updating the vocabulary. In CH02 we add checks for contamination, repetition and balance, on a suitable corpus with a documented license.
