# CH26 preference data card

**Purpose:** a small, checkable, bilingual DPO experiment, not a general ability benchmark.

## Source and contract
40 preference pairs written for this chapter: no third-party text, no user logs, no crowd human ratings. The chosen and rejected answers are teaching examples written by hand in the authoring scripts (with AI assistance): a right arithmetic/lexical answer against a clearly wrong one. They are not the result of human preference ranking or a reward model; the labels are the premise of this teaching demonstration.

Each record holds id, group_id and language, then prompt (one user message and an optional system), chosen and rejected as two independent answer texts, provenance and license. Each group has an Arabic/English pair, moved together to the same split. Some examples carry a simple formal constraint; the preferences make no claim to cover safety, general honesty or style.

| Split | Groups | Arabic | English | Total |
|---|---:|---:|---:|---:|
| train | 12 | 12 | 12 | 24 |
| val | 4 | 4 | 4 | 8 |
| test | 4 | 4 | 4 | 8 |

## Checks and separation
manifest.json is frozen, with the SHA-256 of each JSONL file and the ordered fingerprints of its records. We also check the strict fields, repeated IDs, group_id overlap, lexical matching of the user text after NFKC, casefold and space folding (even when system differs), matching of normalized pairs, and the overlap of IDs/groups and user requests with CH24. This is **not** proof of semantic independence. Repeating a single answer text between different problems is allowed on purpose; the comparison is on the context and the pair, not the answer alone.

test data is not tokenized, not passed to the DPO policy or the reference, and not used to choose the epoch; here it serves only for schema checks, hashes and limits. val results are not used to choose the pairs again. When a PreferenceBatch is built for train/val, both answers are encoded with the same template, the token prefix is compared exactly (BOS, all earlier messages and the assistant header), and only the answer targets and EOS count. Padding is independent between the two branches, and an excess length is rejected without truncation. The file allows no earlier assistant answer inside the prompt.

## Limits
Only 40 pairs, 24 of them for training; they cannot prove generalization, reasoning, safety or broad language quality. Pairwise NLL or preference accuracy does not prove the ability to generate the right answer. The chapter has no outside benchmark and no RLVR or real reward. A larger, more varied set with reviewed labels is needed before any general use.
