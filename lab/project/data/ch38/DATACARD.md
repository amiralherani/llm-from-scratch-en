# Chapter 38 data card: teaching pretraining

## Source and scope
100 original teaching paragraphs written for this chapter while preparing this package; no outside book files, quotations, personal data or data from the user's library. No public license to publish is claimed; the purpose is this project's teaching. The texts are synthetic, written automatically under engineering supervision, and do not represent a natural, complete distribution of Arabic or English text. The data is not an independent blind benchmark, nor a sample sufficient for a model of broad knowledge.

## Structure and split
50 separate topic groups. Each group has an Arabic and an English document treating the same idea or related sides of it. The topics include basics of computing, mathematics, natural science and engineering. The texts' original bytes are kept; no Unicode normalization before tokenizing. Exact repetition is rejected, with NFKC, casefold and space normalization for diagnosis only; semantic repetition is not detected.

The split is by topic group, in a deterministic SHA-256 order with seed=202638 and the requested quotas 70/15/15. Ties in the largest remainders go to validation before test, giving 35/8/7 groups, that is 70/16/14 documents (35/8/7 in each language). No BPE learning or conversion to token IDs for the test split. The raw test data is in the JSONL, so it is not secret; no model choice by it, and no loss computed on it in Chapter 38.

## Limits of use
The content is short and highly focused on topics, and some vocabulary and general ideas may overlap between groups. The experiment measures the course of pretraining and saving its weights, not the acquisition of broad knowledge or assistant quality. Larger training needs a review of the data sources and their rights, more variety, and measuring semantic repetition.
