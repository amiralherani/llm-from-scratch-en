# Card of the teaching base model: Tiny Frozen CH23

Type: a decoder-only autoregressive Transformer; 147,776 unique parameters, V=768, C=128, d=64, two layers, Q=4, KV=2, head 16, FFN=192. RMSNorm / RoPE / GQA / SwiGLU. The Byte-BPE tokenizer built from scratch in CH01–02, and original Arabic and English teaching documents from the CH04 contract; no training on a library outside the frozen sample.

Weights: artifacts/ch23_pretrained.ckpt, SHA-256=6ba366c843259fc90214cd70d19788e6af9e768edb67bd388f79dc9538fe13d5, 1,808,097 bytes. A container of JSON data and raw tensors, without pickle; check the file's soundness and link as in CH21. It holds the model's state, AdamW, the schedule, the pointer and RNG, and is not an absolute security guarantee.

Training from a random initialization, seed=2028, FP32 CPU, one thread, 12 epochs and 94 successful updates, 138,264 repeated training targets. Selection by val NLL without using test. The documents are short and few in topic, and the model is not a production LLM or an aligned assistant; its completions may be repetitive, ungrammatical or invalid UTF-8. Do not rely on it for answers or decisions. The larger Reference Frozen was not trained here.

Evaluation: artifacts/ch23_train_report.json and artifacts/ch23_heldout_report.json. Running: `python scripts/run_ch23.py --generate-from artifacts/ch23_pretrained.ckpt`. When moving to SFT we load the weights with a new contract and do not mix the frozen test with the instructions.
