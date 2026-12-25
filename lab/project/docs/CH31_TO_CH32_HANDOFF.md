# Handoff CH31 -> CH32 (weight quantization)

- The same weight, artifacts/ch28_grpo.ckpt; the file's SHA-256 b45c65dcfa22110d801929eb63f02fe7384491b38f3845737f7c94271ab3e1a5, the fingerprint of the model's parameters a6b0647be7ce7ef6c3bb426f076d626252180bcc3e5a4cfa0436eae4fd730ab5. A path chosen by time, not the best weights.
- The CH30 full-prefix reference, the CH31 path CachedInferenceEngine/KVCache. Do not change the CH31 code or outputs. Keep the full comparison, the cache, the name map and the link with the tokenizer.
- CH32: real INT8 and INT4 weight quantization (per-row/group-wise, chosen in advance), explaining sym/asym, round/clamp and a safe zero. Check dequantization, rebuilding the shape and the tied weight; measure the bytes including scales, zero points and padding.
- Separate storing quantized weights from kernels that work directly on integers: if we dequantize to FP32, say so, and do not claim an INT4 speed-up. Quantizing KV itself is a separate topic.
- The conversion package does not change the original weight file; tests of zero/extreme values/odd dimensions, the numeric comparison and reloading. Define the logits/IDs metrics and the effect on val; no tuning on the used-up test.
- No claim of improved knowledge or reasoning. CPU first, and GPU if available, with a separate audit.

The actual CH31 gate: 168/168 matching IDs, 6,594,048 logits with a largest difference of 3.81e-6, 17,899 -> 8,586 positions, 27,136 bytes of the largest observed KV, 65,536 bytes for a context of 128; 0/168 right, as in CH30. 3/3 replay, stdlib audit PASS, 1,399 tests (1,398 passed and 1 CUDA skipped). The results are in artifacts/ch31_report.json and ch31_qa.json; the benchmark is independent and non-deterministic. No new weight.
