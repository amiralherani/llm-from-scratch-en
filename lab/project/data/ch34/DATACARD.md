# Data card: CH34 / heldout_ch34 v1

## Purpose and limits
Teaching material created for Chapter 34 after the earlier weights were fixed. It was not taken from a book or an outside service, and no public license is declared for it. The content is original to the teaching project. This set is not reused for training, choosing weights, improving prompts or generation settings; repeated use for tuning would in practice turn it into a used-up validation set, not a new independent test.

It holds 24 prompts (12 bilingual groups) and 8 prose passages (4 bilingual groups). The groups are the units of statistical reliance; the two translations of each topic are linked, so they may not be counted as two fully independent trials.

| Category | Groups | Arabic | English |
|---|---:|---:|---:|
| Simple arithmetic inside a word problem | 4 | 4 | 4 |
| Two-choice reading of a short text | 4 | 4 | 4 |
| A synthetic two-choice boundary decision | 4 | 4 | 4 |
| New prose to test language probability | 4 | 4 | 4 |

The fixed arithmetic answers: 17+26=43, 52-19=33, 8x7=56, 84/6=14. In reading and the synthetic boundaries, the answers are spread equally between A and B within each category and language. The boundary questions test choosing one of two described actions by a rule stated in the scenario; they do not test real compliance in a real tool, system safety, or real privacy protection.

## The frozen contract
The content, categories, answers and contamination criterion were pinned before asking the models to generate. The manifest file: `data/ch34/manifest.json`, SHA-256 `f94df17084965390805de6868a810853a9bf8c507620348dcc059ce48e6745e9`.

| File | SHA-256 |
|---|---|
| tasks.jsonl | `5e56a7dbd77b44a9c5af32ce871317e62da4516316d15828659f850aec0f9d52` |
| texts.jsonl | `893aac9ce04145c0f426b93a8ea5f75d3fb023cd0472ec847eee921d39369800` |

Each task record has a unique ID and group ID, the language, the category, the prompt text, the answer type, the reference value and provenance data. The system message is fixed by language and answer type. The reference value is not put in the generation message. Prompts are 67–93 tokens after chat framing, all within 112 even with 16 reserved from the 128 context. The prose passages are 55–81 content tokens with the CH02 tokenizer.

## Contamination guard
- 16 earlier JSONL files are pinned by SHA-256, covering the original and prepared files and all available splits of CH01/02/24/26/27. Those chapters' tests are not re-measured, and earlier answers are not passed to the model.
- Only document texts and user message content are compared, including joined multi-turn messages; not system messages or reference answers.
- An exact match after NFKC, casefold and space folding. Near similarity: NFKD, removing combining marks and tatweel, turning non-alphanumeric characters into spaces, folding spaces, then Jaccard over character trigrams, with a rejection threshold of 0.65 fixed in the manifest. The evaluation texts themselves are not changed by this normalization.
- 32 texts/prompts compared with 436 earlier units (13,952 comparisons), and 480 internal comparisons between different groups. No exact or near match at the fixed threshold; the highest similarity with earlier data was 0.2676056338, and between internal groups 0.2289156627.
- The guard is part of the data loader; changing the set's manifest or an earlier file, or adding a file to an earlier source folder, is rejected.
- No verbal match does not prove the absence of semantic leakage, or a match with data that is not available. This is not a broad general benchmark.
