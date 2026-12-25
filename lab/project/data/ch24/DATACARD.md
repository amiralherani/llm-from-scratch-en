# CH24 instruction data card: an original teaching set

## Purpose and source
40 short, complete conversations written for this project, equally in Arabic and English. Each group is a pair of examples tied to the task in the two languages (the wording or the direction of translation may differ); they are not claimed to be literal translations. They cover simple arithmetic, classification, ordering, unit conversion, following an answer format, and short multi-turn follow-ups. They are synthetic, authored examples, not texts from outside sites or books, and not inferred from a ready-made model. No CH23 test material was used to write them.

The `provenance` field gives the authored source, and `license` a statement of teaching origin (not a legal check of a third-party license, and not an independent public license). No real personal data; names in the examples are illustrative. The `language` tag marks the example's main language; words of the other language may appear in translation and symbol tasks.

## Schema and split
Each JSONL line is an object holding only `id`, `group_id`, `language`, `messages`, `provenance` and `license`. The messages are role/content pairs with an optional System first, then alternating User/Assistant, ending with Assistant. train/val/test are separate files, and the group assignment is saved explicitly in `manifest.json`. No random redistribution after seeing training results.

| Split | Groups | Arabic | English | Total |
|---|---:|---:|---:|---:|
| train | 14 | 14 | 14 | 28 |
| val | 3 | 3 | 3 | 6 |
| test | 3 | 3 | 3 | 6 |
| Total | 20 | 20 | 20 | 40 |

Language-pair groups do not overlap between splits. The unit rejects repeated IDs, conversations repeated exactly (by canonical JSON), and any full User request repeated across splits after NFKC, casefold and folding spaces. Short answers, general System wording, or task types with different numbers may repeat; this is intended. These checks are not semantic detection or a guarantee against all similarity or leakage.

To check the separation from the pretraining set, its frozen fingerprint is checked, and the document and group IDs and the SHA-256 of each full normalized document text are taken from it; the CH23 texts are not returned or tokenized, and no model is run on them. A collision of IDs or groups, or a full message text matching a full earlier document after normalization, is rejected. This is not semantic or partial match detection.

## Use and limits
- `train` alone is the source of updates in the coming SFT; `val` is for selection; `test` is held out for measurement, and is not used for training or for changing the examples after seeing its scores.
- Chapter 24 handles the schema, encoding, decoding and shape checks only; no weight updates or language evaluation. All complete sequences fit within 128 tokens with the pinned tokenizer and template; no silent truncation.
- This is a very small sample for teaching data engineering. It does not represent dialects, the real variety of tasks, or safety, and is not enough to teach a general assistant or to judge a language model's quality.
