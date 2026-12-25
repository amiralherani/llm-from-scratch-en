# Handoff from CH39 to CH40
The next goal is to close the teaching project, not to realign or improve the results on the test set.
1. The CH38 terminal origin: 32c5643f9d0b965ec8e85c1750f2140887e9b67f1db750c0f810fee287104a02.
2. tokenizer: fa29e9afd886a669a9576c88a9c6cc5c82b1d93d2720b35f4f14318824b3df4c.
3. SFT: bf39df5858eaae76ac1dc72b5823ad03772d988e58a070ac4f132080dca63a04.
4. DPO: 776e9a9069ebe6a4c2025eed58be698a8460a995f12d31b989c1346523873061.
5. Check reloading, identity and the CLI for each stage. If a new technical test happens, keep it separate from the ability test, and do not choose a weight from the supervised test.
6. Keep the three weights, and show the 0/24 result without disguise. SFT improved the answer NLL, not the strict task; DPO did not improve accuracy and may have fallen back compared with SFT.
7. Link the techniques built in the historical chapters to their paths, and do not attribute them to the final lineage unless they were actually used. In particular, RLVR/GRPO, quantization and speculative decoding were not all trained or tested on CH39.
8. Deliver a model, cards, a README, a manifest, tests and the materials of Chapters 1–40, with frank engineering notes. Do not describe the model as production-ready. This package is original teaching material, and claims no historical precedence over every Arabic book.
