"""Tests of the data contract, the split and preventing exact repetition (CH02)."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from arabic_llm.corpus import (
    Document, group_bucket, near_duplicate_pairs, prepare_corpus, read_corpus,
    validate_splits, write_prepared,
)


def group_for(low, high, prefix):
    for i in range(10_000):
        g = f"{prefix}-{i:04}"
        if low <= group_bucket(g) < high:
            return g
    raise AssertionError("fixture group was not found")


def doc(id_, text, group_id, *, language="ar", license_="synthetic-explicit", source="fixture"):
    return Document(id_, text, language, source, license_, group_id)


def anchors():
    return [
        doc("anchor-train", "\u0646\u0635 \u0645\u0633\u062a\u0642\u0644 \u0644\u0644\u062a\u062f\u0631\u064a\u0628", group_for(0, 80, "train-anchor")),
        doc("anchor-val", "\u0646\u0635 \u0645\u0633\u062a\u0642\u0644 \u0644\u0644\u062a\u062d\u0642\u0642", group_for(80, 90, "val-anchor")),
        doc("anchor-test", "\u0646\u0635 \u0645\u0633\u062a\u0642\u0644 \u0644\u0644\u0627\u062e\u062a\u0628\u0627\u0631", group_for(90, 100, "test-anchor")),
    ]


class CorpusTests(unittest.TestCase):
    def test_groups_and_bucket(self):
        for group in ["example", "\u0639\u0627\u0626\u0644\u0629", "é"]:
            raw = json.dumps([2026, group], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            expected = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 100
            self.assertEqual(group_bucket(group), expected)
        self.assertEqual(
            list(prepare_corpus(anchors()).splits),
            ["train", "val", "test"],
        )

    def test_invalid_split_settings_and_empty_splits(self):
        for ratios in [(90, 9, 2), (0, 90, 10), (80.0, 10, 10), (90, 10), (True, 49, 50)]:
            with self.subTest(ratios=ratios), self.assertRaises(ValueError):
                prepare_corpus(anchors(), ratios=ratios)
        with self.assertRaises(ValueError):
            prepare_corpus(anchors(), seed=True)
        with self.assertRaisesRegex(ValueError, "empty split"):
            prepare_corpus(anchors()[:1])

    def test_exact_dedup_transitive_group_union(self):
        group_a = group_for(0, 80, "a-linked")
        group_b = group_for(80, 90, "b-linked")
        group_c = group_for(90, 100, "c-linked")
        docs = anchors() + [
            doc("01", "\u0646\u0633\u062e\u0629 \u0645\u062a\u0637\u0627\u0628\u0642\u0629", group_b),
            doc("02", "\u0646\u0633\u062e\u0629 \u0645\u062a\u0637\u0627\u0628\u0642\u0629", group_a),
            doc("03", "\u0635\u0644\u0629 \u062b\u0627\u0646\u064a\u0629", group_c),
            doc("04", "\u0635\u0644\u0629 \u062b\u0627\u0646\u064a\u0629", group_b),
            doc("05", "\u0642\u0631\u064a\u0628 \u0623\u0648\u0644", group_a),
            doc("06", "\u0642\u0631\u064a\u0628 \u062b\u0627\u0646", group_b),
            doc("07", "\u0642\u0631\u064a\u0628 \u062b\u0627\u0644\u062b", group_c),
        ]
        prepared = prepare_corpus(docs)
        self.assertEqual(prepared.manifest["input_count"], 10)
        self.assertEqual(prepared.manifest["duplicate_count"], 2)
        self.assertEqual(prepared.manifest["unique_count"], 8)
        self.assertEqual(
            [(r["kept_id"], r["discarded_id"]) for r in prepared.manifest["duplicates"]],
            [("01", "02"), ("03", "04")],
        )
        entries = {row["group_id"]: row for row in prepared.manifest["group_assignments"]}
        for g in (group_a, group_b, group_c):
            self.assertEqual(entries[g]["canonical_group_id"], group_a)
            self.assertEqual(entries[g]["split"], "train")
        train_ids = {d.id for d in prepared.splits["train"]}
        self.assertTrue({"01", "03", "05", "06", "07"} <= train_ids)
        self.assertTrue(train_ids.isdisjoint({"02", "04"}))

    def test_exact_bytes_not_normalized(self):
        docs = anchors() + [
            doc("nfc", "\u0623", "unicode-nfc"),
            doc("nfd", "\u0627\u0654", "unicode-nfd"),
            doc("blank", " ", "whitespace"),
            doc("double", "  ", "whitespace"),
        ]
        prepared = prepare_corpus(docs)
        self.assertEqual(prepared.manifest["duplicate_count"], 0)
        after = {d.id: d.text for split in prepared.splits.values() for d in split}
        self.assertEqual(after["nfc"], "\u0623")
        self.assertEqual(after["nfd"], "\u0627\u0654")
        self.assertEqual(after["double"], "  ")

    def test_conflicting_duplicate_labels_fail(self):
        for diff in [{"license_": "another-license"}, {"language": "en"}]:
            with self.subTest(diff=diff), self.assertRaisesRegex(ValueError, "conflicting"):
                prepare_corpus(anchors() + [
                    doc("d1", "same", "g1"), doc("d2", "same", "g2", **diff)
                ])

    def test_duplicate_id_is_error(self):
        with self.assertRaisesRegex(ValueError, "duplicate document ID"):
            prepare_corpus(anchors() + [anchors()[0]])

    def test_splits_reject_overlap(self):
        splits = {name: [d] for name, d in zip(("train", "val", "test"), anchors())}
        validate_splits(splits)
        val = splits["val"][0]
        self.assertRaises(ValueError, validate_splits, {**splits, "val": []})
        with self.assertRaisesRegex(ValueError, "duplicate document ID"):
            validate_splits({**splits, "val": [replace(val, id=splits["train"][0].id)]})
        with self.assertRaisesRegex(ValueError, "duplicate exact text"):
            validate_splits({**splits, "val": [replace(val, text=splits["train"][0].text)]})
        with self.assertRaisesRegex(ValueError, "group straddles splits"):
            validate_splits({**splits, "val": [replace(val, group_id=splits["train"][0].group_id)]})

    def test_serialization_reproducible_and_hashes(self):
        docs = anchors() + [doc("extra", "\u0633\u0637\u0631\n\u062b\u0627\u0646\u064d \t \u0645\u0639  \u062d\u0634\u0648", "other-group")]
        p1 = prepare_corpus(docs)
        p2 = prepare_corpus(reversed(docs))
        self.assertEqual(p1, p2)
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            write_prepared(p1, a)
            write_prepared(p2, b)
            for path in a.iterdir():
                self.assertEqual(path.read_bytes(), (b / path.name).read_bytes())
            for name in p1.splits:
                raw = (a / f"{name}.jsonl").read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), p1.manifest["splits"][name]["sha256"])
                self.assertEqual(tuple(read_corpus(a / f"{name}.jsonl")), p1.splits[name])
            self.assertEqual(json.loads((a / "manifest.json").read_text()), p1.manifest)
            p1.manifest["splits"]["train"]["sha256"] = "bad"
            with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
                write_prepared(p1, Path(tmp) / "bad")
            self.assertFalse((Path(tmp) / "bad").exists())

    def test_reader_strict_schema(self):
        good = asdict(doc("a", "\u0623\n\u0628  \t", "test-g"))
        cases = [
            json.dumps({**good, "extra": "no"}),
            json.dumps({k: v for k, v in good.items() if k != "license"}),
            json.dumps({**good, "license": ""}),
            json.dumps({**good, "language": "fr"}),
            json.dumps({**good, "source": " source "}),
            json.dumps({**good, "id": "x\ny"}),
            json.dumps({**good, "text": ""}),
            json.dumps({**good, "text": 7}),
            json.dumps({**good, "text": "\ud800"}),
            json.dumps(good)[:-1] + ',"id":"b"}',
            "[1,2,3]",
            "",
            "{unclosed",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"
            path.write_text(json.dumps(good) + "\n", encoding="utf-8")
            self.assertEqual(read_corpus(path)[0].text, good["text"])
            for bad in cases:
                with self.subTest(bad=bad):
                    path.write_text(bad + "\n", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        read_corpus(path)
            path.write_text((json.dumps(good) + "\n") * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate document ID"):
                read_corpus(path)

    def test_near_duplicate_diagnostic_no_mutation(self):
        d1 = doc("a", "\u0623\u064e\u0628\u0652\u062d\u064e\u0627\u062b \u0647\u0646\u0627 \u0648  Python", "g1")
        d2 = doc("b", "\u0627\u0654\u064e\u0628\u0652\u062d\u064e\u0627\u062b \u0647\u0646\u0627 \u0648 python", "g2")
        d3 = doc("c", "\u063a\u064a\u0631 \u0645\u0631\u062a\u0628\u0637", "g3")
        before = [x.text for x in (d1, d2, d3)]
        result = near_duplicate_pairs([d3, d2, d1], threshold=1.0)
        self.assertEqual(result, [{"id_a": "a", "id_b": "b", "similarity": 1.0}])
        self.assertEqual([x.text for x in (d1, d2, d3)], before)
        for kwargs in [{"max_docs": 2}, {"max_chars": 2}, {"threshold": float("nan")},
                       {"threshold": 0}, {"shingle_size": 0}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                near_duplicate_pairs([d1, d2, d3], **kwargs)
        self.assertEqual(near_duplicate_pairs([d1], threshold=1.0), [])


    def test_stratified_rank_balances_homogeneous_groups(self):
        docs = [
            doc(f"{lang}-{i}", f"content-{lang}-{i}", f"group-{lang}-{i}", language=lang)
            for lang in ("ar", "en") for i in range(60)
        ]
        p1 = prepare_corpus(docs, split_policy="group_stratified_hash_rank")
        p2 = prepare_corpus(reversed(docs), split_policy="group_stratified_hash_rank")
        self.assertEqual(p1, p2)
        self.assertEqual(p1.manifest["split_policy"], "group_stratified_hash_rank")
        for split, expected in {"train": 48, "val": 6, "test": 6}.items():
            self.assertEqual(
                p1.manifest["splits"][split]["language_counts"], {"ar": expected, "en": expected}
            )
        assignments = {a["group_id"]: a for a in p1.manifest["group_assignments"]}
        for lang in ("ar", "en"):
            groups = [f"group-{lang}-{i}" for i in range(60)]
            def digest(group):
                return hashlib.sha256(json.dumps([2026, group], ensure_ascii=False,
                                                separators=(",", ":")).encode()).hexdigest()
            for rank, group in enumerate(sorted(groups, key=lambda g: (digest(g), g))):
                a = assignments[group]
                self.assertEqual(a["rank_sha256"], digest(group))
                self.assertEqual(a["rank_in_stratum_zero_based"], rank)
                self.assertEqual(a["stratum_languages"], [lang])
                self.assertEqual(a["split"], "train" if rank < 48 else "val" if rank < 54 else "test")

    def test_stratified_linked_group_and_small_stratum(self):
        docs = [
            doc(f"{lang}-{i}", f"content-{lang}-{i}", f"group-{lang}-{i}", language=lang)
            for lang in ("ar", "en") for i in range(24)
        ] + [
            doc("linked-ar1", "\u0646\u0633\u062e\u0629", "linked-group-a"),
            doc("linked-ar2", "\u0646\u0633\u062e\u0629", "linked-group-b"),
            doc("linked-en", "A related English section", "linked-group-b", language="en"),
        ]
        result = prepare_corpus(docs, split_policy="group_stratified_hash_rank")
        assignments = {a["group_id"]: a for a in result.manifest["group_assignments"]}
        a, b = assignments["linked-group-a"], assignments["linked-group-b"]
        self.assertEqual(a["canonical_group_id"], b["canonical_group_id"])
        self.assertEqual(a["split"], b["split"])
        self.assertEqual(a["stratum_languages"], ["ar", "en"])
        self.assertEqual(a["split"], "train")  # stratum of one group; no val/test group
        strata = {tuple(row["languages"]): row for row in result.manifest["strata"]}
        # N=24: floor quotas (19,2,2), val wins the remainder tie with test.
        self.assertEqual(strata[("ar",)]["group_quotas"], {"train":19, "val":3, "test":2})
        self.assertEqual(strata[("en",)]["group_quotas"], {"train":19, "val":3, "test":2})
        self.assertEqual(strata[("ar", "en")]["group_quotas"], {"train":1, "val":0, "test":0})
        validate_splits(result.splits)
        with self.assertRaisesRegex(ValueError, "empty split"):
            prepare_corpus([docs[0]], split_policy="group_stratified_hash_rank")
        with self.assertRaisesRegex(ValueError, "unsupported split_policy"):
            prepare_corpus(docs, split_policy="unknown")


if __name__ == "__main__":
    unittest.main()
