"""Tests of determinism, full reversal, ID soundness and the model file."""
import json
from pathlib import Path
import tempfile
import unittest

from arabic_llm import ByteBPETokenizer


class TokenizerTests(unittest.TestCase):
    def test_base_utf8_roundtrip(self):
        tok = ByteBPETokenizer()
        self.assertEqual(tok.vocab_size, 259)
        text = "\u0645\u064e\u0631\u0652\u062d\u064e\u0628\u064b\u0627\u060c \u0627\u0644\u0639\u0627\u0644\u0645! Café 👩🏽‍💻\n\t\x00"
        self.assertEqual(tok.encode(text), list(text.encode("utf-8")))
        self.assertEqual(tok.decode(tok.encode(text)), text)

    def test_arabic_and_unseen_unicode_roundtrip(self):
        tok = ByteBPETokenizer().fit(["\u0627\u0644\u0644\u063a\u0629 \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u062c\u0645\u064a\u0644\u0629."] * 8, 290)
        for text in [
            "\u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u062c\u0645\u064a\u0644\u0629.",
            "東京 Привет 🐪",
            "\u0623",
            "\u0627\u0654",
            "\u0645\u0631\u062d\u0628\u0627   \n\t",
            "",
        ]:
            with self.subTest(text=text):
                ids = tok.encode(text)
                self.assertTrue(all(0 <= i < tok.vocab_size for i in ids))
                self.assertEqual(tok.decode(ids), text)
        # we do not treat the two representations as equal, although they are equivalent under NFC.
        self.assertNotEqual(tok.encode("\u0623"), tok.encode("\u0627\u0654"))

    def test_special_ids_are_explicit(self):
        tok = ByteBPETokenizer().fit(["<bos><eos><pad>"] * 3, 270)
        text = "<bos><eos><pad> \u0645\u0631\u062d\u0628\u0627"
        ids = tok.encode(text, add_bos=True, add_eos=True)
        self.assertEqual(ids[0], tok.BOS_ID)
        self.assertEqual(ids[-1], tok.EOS_ID)
        self.assertFalse(set(ids[1:-1]) & tok.SPECIAL_IDS)
        self.assertEqual(tok.decode([tok.PAD_ID, *ids, tok.PAD_ID]), text)
        with self.assertRaises(ValueError):
            tok.decode(ids, skip_special_tokens=False)

    def test_tie_break_and_document_order(self):
        a = ByteBPETokenizer().fit(["ba", "ab"], 260, min_frequency=1)
        b = ByteBPETokenizer().fit(["ab", "ba"], 260, min_frequency=1)
        self.assertEqual(a.merges, ((97, 98),))
        self.assertEqual(a.merges, b.merges)
        self.assertEqual(a.encode("ab"), [259])

    def test_merge_rank_not_leftmost_pair(self):
        # the rule bc has a higher priority than ab, even though ab appears first in the text abc.
        tok = ByteBPETokenizer().fit(["ab"] * 3 + ["bc"] * 4, 261)
        self.assertEqual(tok.merges, ((98, 99), (97, 98)))
        self.assertEqual(tok.encode("abc"), [97, 259])
        self.assertEqual(tok.decode([97, 259]), "abc")

    def test_overlapping_merges_are_nonoverlapping(self):
        tok = ByteBPETokenizer().fit(["aaaaa"], 260)
        self.assertEqual(tok.merges, ((97, 97),))
        self.assertEqual(tok.encode("aaaaa"), [259, 259, 97])
        self.assertEqual(tok.decode([259, 259, 97]), "aaaaa")

    def test_no_merge_between_documents(self):
        tok = ByteBPETokenizer().fit(["a", "b"], 260, min_frequency=1)
        self.assertEqual(tok.vocab_size, 259)
        self.assertEqual(tok.merges, ())
        self.assertEqual(tok.encode("ab"), [97, 98])

    def test_actual_vocab_may_stop_below_target(self):
        tok = ByteBPETokenizer().fit(["ab"], 1000)
        self.assertEqual(tok.vocab_size, 259)
        tok.fit(["ab"] * 3, 1000)
        self.assertEqual(tok.vocab_size, 260)
        self.assertEqual(tok.encode("ab"), [259])

    def test_reproducible_serialization_and_save_load(self):
        texts = ["\u0644\u063a\u0629 \u0639\u0631\u0628\u064a\u0629 \u062c\u0645\u064a\u0644\u0629", "\u0644\u063a\u0629 \u0639\u0631\u0628\u064a\u0629", "hello world"] * 4
        a = ByteBPETokenizer().fit(texts, 300)
        b = ByteBPETokenizer().fit(reversed(texts), 300)
        self.assertEqual(a.merges, b.merges)
        with tempfile.TemporaryDirectory() as tmp:
            path_a, path_b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            a.save(path_a)
            b.save(path_b)
            self.assertEqual(path_a.read_bytes(), path_b.read_bytes())
            loaded = ByteBPETokenizer.load(path_a)
            self.assertEqual(loaded.merges, a.merges)
            self.assertEqual(loaded.vocab_size, a.vocab_size)
            for text in texts + ["\u0646\u0635 \u062c\u062f\u064a\u062f 😀"]:
                self.assertEqual(loaded.encode(text), a.encode(text))
                self.assertEqual(loaded.decode(loaded.encode(text)), text)

    def test_invalid_ids_and_utf8(self):
        tok = ByteBPETokenizer()
        for ids in [[-1], [259], [False], [1.0], ["1"]]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                tok.decode(ids)
        with self.assertRaises(UnicodeDecodeError):
            tok.decode([0xD8])
        self.assertEqual(tok.decode([0xD8], errors="replace"), "\ufffd")
        with self.assertRaises(ValueError):
            tok.decode([0xD8], errors="ignore")
        with self.assertRaises(UnicodeEncodeError):
            tok.encode("\ud800")

    def test_invalid_fit_and_unchanged_previous_state(self):
        tok = ByteBPETokenizer().fit(["abc"] * 4, 261)
        before = tok.merges
        for target, threshold in [(258, 2), (True, 2), (260.0, 2), (260, 0)]:
            with self.subTest(target=target, threshold=threshold):
                with self.assertRaises(ValueError):
                    tok.fit(["ab"], target, min_frequency=threshold)
        for bad in ["not documents", ["abc", 123], b"abc"]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                tok.fit(bad, 260)
        self.assertEqual(tok.merges, before)

    def test_malformed_serialized_tokenizers(self):
        base = {
            "format": "arabic_llm.byte_bpe",
            "version": 1,
            "special_tokens": {"pad": 256, "bos": 257, "eos": 258},
            "vocab_size": 260,
            "merges": [[97, 98]],
        }
        malformed = [
            {**base, "version": 2},
            {**base, "version": True},
            {**base, "vocab_size": 261},
            {**base, "merges": [[97, 256]]},
            {**base, "merges": [[259, 98]]},
            {**base, "merges": [[-1, 98]]},
            {**base, "merges": [[True, 98]]},
            {**base, "merges": [[97]]},
            {**base, "merges": {"97": 98}},
            {**base, "merges": [[97, 98], [97, 98]], "vocab_size": 261},
            {**base, "special_tokens": {"pad": 0, "bos": 257, "eos": 258}},
            {**base, "extra": 1},
            [],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for payload in malformed:
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        ByteBPETokenizer.load(path)
            path.write_text('{"format":"a","format":"b"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                ByteBPETokenizer.load(path)


if __name__ == "__main__":
    unittest.main()
