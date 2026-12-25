# Handoff CH30 -> CH31 (KV Cache)

The weight is artifacts/ch28_grpo.ckpt; the file's SHA is b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5, and the SHA of the model's weights a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5. No change and no new selection.

The reference path is src/arabic_llm/inference_engine.py and src/arabic_llm/sampling.py. Separating next_logits allows building an extra cache; do not change the historical one. Store K after RoPE, and V, not Q, for each layer, at correct absolute positions and without applying RoPE again to the stored K. The shape [B,H_kv,T,D_head] for each K/V of each layer, not H_q. GQA and a mask aware of prefill/decode/chunk; no automatic square mask when Q/K differ. Context limits, and reset between requests.

The CH31 gate: parity of logits and IDs with full-prefix at the same seeds and settings; lengths, chunks, batches and errors/reset; no change to the weights or the tokenizer, no test evaluation, selection or quality claims. Baseline of 168 val paths: 354 forwards and 17,899 full-prefix token positions (not a time), all EOS and score=0. Distinguish prefill and decode, and measure time and memory when making a comparison; do not claim a speed-up from the number of positions alone.
