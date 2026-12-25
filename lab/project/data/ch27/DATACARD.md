# CH27 data: arithmetic problems with a verifiable reward

Small, original teaching examples; the operands were chosen on purpose to cover addition, subtraction, multiplication and exact division with short numbers. This is not an outside benchmark or a random sample for testing reasoning. Each task gives the operation and two integer operands in [-99,99]; division accepts no zero and no remainder. The expected answer is derived arithmetically from the operation and the operands. The JSONL stores the task's structure, the answer and two derived messages (system/user); the loader rejects any difference between the stored answer or prompt and what the structure gives. The expected answer is not put in the prompt.

Each group has an Arabic record and an English record with the same operands and operation. Translations are not split across splits. Model outputs are not part of the task data and do not affect the choice of operations or answers.

| Split | Groups | ar | en | Total | Records per operation |
|---|---:|---:|---:|---:|---:|
| train | 12 | 12 | 12 | 24 | 6 |
| val | 4 | 4 | 4 | 8 | 2 |
| test | 4 | 4 | 4 | 8 | 2 |

The training answers before the run: -3, 0, 13, 2, 3, 6, 7, 8, 9, each repeated in Arabic and English; 3, 7 and 9 each repeat for more than one task. Repeated answers are intended; success on a fixed number does not prove that every task can be solved. Balanced languages and operations do not mean balanced answers. Short tasks were chosen for a tiny model, which limits generalization.

## Data contract and audit
manifest.json pins the SHA-256 of the files and the content fingerprints of the records in order. We check the exact fields, the types of the operands and the answer, the groups and translations, the IDs, and the lexical requests normalized after NFKC/casefold and space folding against CH24 and CH26. The same arithmetic key may not appear in two groups, including swapped operands for addition and multiplication. The contract does not forbid semantic similarity with earlier data, and claims no semantic independence or absence of earlier contamination. Only val/train are used for tokenizing, generation and evaluation; test is held out for a later evaluation and was not tokenized, run through the model, or used to choose the starting point.

## Limits of use
The reward contract accepts one complete integer under its conditions (ASCII digits or one of the two Arabic decimal digit sets; an ASCII minus sign). It does not measure chain-of-thought, explanation, proof or general safety. Rejecting an arithmetically right answer in another form is a deliberate teaching decision. The data was written with AI assistance, and includes no third-party text, crowd human evaluation or judge model.
