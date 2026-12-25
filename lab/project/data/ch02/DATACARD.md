# Chapter 2 data card (CH02)

## Identity and source
- The raw file: `corpus.jsonl` (JSONL in UTF-8, one line per document, no BOM).
- A small teaching set of original Arabic and English texts written for this project; no quotations, imported files or outside sources; not a parallel translation.
- Each document is independent, with a unique ID and source group. General teaching topics repeat naturally, but no full text was copied between groups.
- No real people's names, and no personal or confidential information on purpose. The hypothetical sentences and examples do not claim to be documented field observations.
- The `source` field: `original generated teaching text for CH02; no external sources`.
- The `license` field: `original teaching text for this educational project; no public license asserted`. This states origin and purpose; it is not a legal grant of a public license, or a guarantee of rights for use outside the project.
- A document's language, `ar` or `en`, is the main tag the author assigned when writing it. A document may contain words, numbers, symbols or a short piece of code from another language; no automatic language classifier was used.
- Topics: measurement and observation, logic and mathematics, programming, maps, language, design, simple physics, the environment, writing, teaching and daily activities, chosen to vary the structure, partial vowel marking, punctuation and numbers, without aiming at full linguistic coverage.

## Final size

| Language | Documents | Unicode code points | Text bytes (UTF-8) |
|---|---:|---:|---:|
| Arabic | 72 | 13,083 | 23,738 |
| English | 72 | 16,802 | 16,807 |
| Total | 144 | 29,885 | 40,545 |

Text sizes leave out the JSONL fields and the container format, so they do not equal the file's size on disk. The number of code points is not necessarily the number of visible characters, words or tokens.

SHA-256 of the final raw file:
```
1a40039e1a063ccf1f7004a06e668cfb1def90c87551f24c2d5c14368024fccb
```

## The small sample, and how it was enlarged before training the tokenizer
First 96 independent documents were written (48 per language), before any training or test result. A numeric check of the tags only, with the declared split policy and seed 2026, showed no Arabic document in the validation set. That first file's fingerprint was `2dde54778f3aa37f2bcd6d3195a11faa07dcc4ff2bd9ee82e9186579ec3ecf16`.

Before training any BPE or computing any quality or compression measure, the set was enlarged with a full batch of 24 Arabic and 24 English documents written independently, with the next sequential IDs, without changing the seed, moving documents, or choosing documents by their final split. No line of the original set was removed or changed; it is still exactly the first 96 lines.

Even so, under the **initial policy** (a fixed hash, then 80/10/10 limits) Arabic validation held one document. So, still before any tokenizer training or measurement, the **split protocol, not the data, IDs or seed**, was changed to a stratified split at the level of document groups: groups ordered within each language stratum by a hash tied to seed 2026, then 80/10/10 quotas with rounding, and a minimum of 5 Arabic and 5 English documents in both validation and test. The saved split manifest gives:

| Language | Train | Validation | Test |
|---|---:|---:|---:|
| Arabic | 58 | 7 | 7 |
| English | 58 | 7 | 7 |
| Total | 116 | 14 | 14 |

The change rested on the size of the classes **only**, before the experiment, not on round-trip quality, compression results or any tokenizer metric, and no document was moved selectively. The validation and test sets stay small, so the chapter's experiment is not a stable statistical estimate or evidence of language quality. Once the protocol is fixed, changing the split on the basis of test metrics is forbidden.

## Use and limits
- The documents are split before any tokenizer is trained; training alone is used to learn the merge rules, validation to choose the setting, and test for the report after the choice, as in the chapter's protocol.
- Checking for identical full texts does not replace near-duplicate or paraphrase detection, and does not prove that the data is free of every kind of contamination in real systems.
- This is a sample of short, generated teaching texts. It does not represent Modern Standard Arabic in all its registers, the Arabic dialects, or English in all its domains, and token measurements on it do not support conclusions about language quality or the performance of a real, large model.
- The set should not be carried into large-scale training as sufficient or balanced data; its aim is a repeatable engineering experiment, auditing data contracts, and showing what tokenization measures mean.
- The original text is kept without silent normalization, so that the differences between bytes and visible text can be studied. The metadata fields are not part of the text given to the BPE learner.
