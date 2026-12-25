# CH37 data card: the smoke integration sample

- Owner/source: original teaching texts written for this chapter; nothing copied from books or sites, and the experiment needs no network.
- Permission to use: the texts are for the teaching experiment within the book's project, with no public license declared and no legal guarantee for outside sources. No user logs, the large library, or old weights were used to generate them.
- 20 small topics x an Arabic and an English document parallel in meaning (written from scratch, not translated from an outside source): 40 documents, each with its own ID and a shared group ID. All are short, imagined classroom stories, not facts or real measurement results.
- The split before tokenizing: the inherited CH02 algorithm group_stratified_hash_rank, seed 202637, group quotas of 70/15/15 within the bilingual stratum; no group is split across splits. Expected 14/3/3 groups (28/6/6 documents).
- fit uses only the train texts, and the round trip and length are measured for train and val only. test is kept in the raw text, for illustration and structural checks, not a blind held-out set or a quality test; it is not tokenized or evaluated in CH37.
- Repeated IDs and full text matches after NFKC, casefold and space folding are rejected (without changing the training content itself); not all semantic overlap or rewording is detected.
- A small sample biased toward school and workshop activities; it does not represent Arabic or English, and is not enough to train a general assistant. The aim is integrating the execution path, not language quality or generalization.
- The new CH37 vocabulary and weights differ from the historical CH02–36 lineage; earlier weights are not loaded on this path. CH37 training is an independent smoke test, not the final CH38 production point.
