"""CH37: split-first, train-only BPE, frozen binding and leak guards."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from arabic_llm.capstone_data import (
    CONFIG_PATH, CONFIG_SHA256, DEFAULT_ROOT, EXPECTED_COUNTS, LICENSE,
    OUTPUT_FILES, SOURCE, load_smoke_config, normalized_key, prepare_capstone_data,
    split_capstone_documents, validate_capstone_documents,
)
from arabic_llm.corpus import read_corpus
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import build_packed_dataset
from arabic_llm.tokenizer import ByteBPETokenizer


class CapstoneDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_smoke_config()
        cls.docs = read_corpus(DEFAULT_ROOT / cls.cfg["data"]["path"])
        cls.split = split_capstone_documents(cls.docs, cls.cfg).splits

    def _snapshot(self, root):
        for relative in (CONFIG_PATH, self.cfg["data"]["path"], self.cfg["data"]["datacard_path"]):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(DEFAULT_ROOT / relative, target)

    def test_config_is_frozen(self):
        self.assertEqual(sha256((DEFAULT_ROOT / CONFIG_PATH).read_bytes()).hexdigest(),
                         CONFIG_SHA256)
        self.assertEqual(self.cfg["chapter"], 37)
        self.assertEqual(self.cfg["training"]["epochs"], 2)

    def test_reject_config_bytes_tampered(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            self._snapshot(root)
            p = root / CONFIG_PATH
            p.write_bytes(p.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_smoke_config(root)

    def test_reject_corpus_bytes_tampered(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            self._snapshot(root)
            p = root / self.cfg["data"]["path"]
            p.write_bytes(p.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_capstone_data(root / "output", root=root)
            self.assertFalse((root / "output").exists())

    def test_reject_datacard_tampered(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            self._snapshot(root)
            p = root / self.cfg["data"]["datacard_path"]
            p.write_bytes(p.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_capstone_data(root / "output", root=root)
            self.assertFalse((root / "output").exists())

    def test_groups_and_languages(self):
        docs = validate_capstone_documents(self.docs)
        self.assertEqual(len(docs), 40)
        self.assertEqual(len({d.group_id for d in docs}), 20)
        self.assertEqual({d.source for d in docs}, {SOURCE})
        self.assertEqual({d.license for d in docs}, {LICENSE})
        seen = set()
        for split, items in self.split.items():
            self.assertEqual(len(items), EXPECTED_COUNTS[split])
            self.assertEqual(Counter(d.language for d in items),
                             {"ar": len(items) // 2, "en": len(items) // 2})
            group_ids = {d.group_id for d in items}
            self.assertFalse(seen & group_ids)
            seen |= group_ids
        self.assertEqual(len(seen), 20)

    def test_independent_sha_rank_and_shuffle_invariance(self):
        groups = {d.group_id for d in self.docs}
        seed = self.cfg["data"]["split_seed"]
        def rank(g):
            encoded = json.dumps([seed,g], ensure_ascii=False, separators=(",", ":")).encode()
            return (sha256(encoded).digest(), g)
        order = sorted(groups, key=rank)
        expected = {"train":set(order[:14]), "val":set(order[14:17]),
                    "test":set(order[17:])}
        for s, items in self.split.items():
            self.assertEqual({d.group_id for d in items}, expected[s])
        reverse = split_capstone_documents(reversed(self.docs), self.cfg).splits
        self.assertEqual(reverse, self.split)

    def test_reject_duplicate_ids(self):
        docs = [self.docs[0], self.docs[0], *self.docs[2:]]
        with self.assertRaisesRegex(ValueError, "duplicate document id"):
            validate_capstone_documents(docs)

    def test_normalized_duplicate_key(self):
        self.assertEqual(normalized_key("  ＡＢＣ\u00a0Def  "), "abc def")
        self.assertEqual(normalized_key("  \u0646\u0635  \u0639\u0631\u0628\u064a "), "\u0646\u0635 \u0639\u0631\u0628\u064a")

    def test_reject_normalized_duplicate_across_groups(self):
        docs = list(self.docs)
        docs[3] = replace(docs[3], text="  "+docs[1].text.upper().replace(" ", "  "))
        with self.assertRaisesRegex(ValueError, "duplicate normalized"):
            validate_capstone_documents(docs)

    def test_reject_bad_provenance(self):
        for field, val in (("source","unknown"),("license","unknown")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "provenance"):
                validate_capstone_documents([replace(self.docs[0], **{field: val}), *self.docs[1:]])

    def test_reject_bad_group_binding(self):
        with self.assertRaisesRegex(ValueError, "binding"):
            validate_capstone_documents([replace(self.docs[0], group_id="ch37-99-other"),
                                        *self.docs[1:]])

    def test_reject_unpaired_group(self):
        doc = replace(self.docs[0], id="ch37-99-extra-ar",group_id="ch37-99-extra")
        with self.assertRaisesRegex(ValueError, "exactly one Arabic"):
            validate_capstone_documents([doc,*self.docs[1:]])

    def test_reject_empty_or_control_or_excessive_document(self):
        for text in (" ", "x\x00y", "x"*2049):
            with self.subTest(text_length=len(text)), self.assertRaisesRegex(ValueError, "document text"):
                validate_capstone_documents([replace(self.docs[0], text=text), *self.docs[1:]])

    def test_train_only_fit_and_no_test_encode_even_on_packing(self):
        train = tuple(d.text for d in self.split["train"])
        corpus_text = {d.text for d in self.docs}
        forbidden = {d.text for d in self.split["test"]}
        original_fit, original_encode = ByteBPETokenizer.fit, ByteBPETokenizer.encode
        fits, encodes = [], []
        def fit_spy(instance, texts, *args, **kwargs):
            items = tuple(texts)
            fits.append(items)
            return original_fit(instance, items, *args, **kwargs)
        def encode_spy(instance, text, *args, **kwargs):
            if text in forbidden:
                raise AssertionError("reserved test must not reach tokenizer.encode")
            if text in corpus_text:
                encodes.append(text)
            return original_encode(instance, text, *args, **kwargs)
        with TemporaryDirectory() as d, patch.object(ByteBPETokenizer,"fit",fit_spy), \
             patch.object(ByteBPETokenizer,"encode",encode_spy):
            result = prepare_capstone_data(d)
            for split in ("train", "val"):
                build_packed_dataset(result.frozen_data, split, context_length=128,
                                     chunk_length=64, pack=True)
        self.assertEqual(fits, [train])
        self.assertEqual(set(encodes), corpus_text-forbidden)

    def test_byte_identical_fresh_preparation(self):
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            pa = prepare_capstone_data(a)
            pb = prepare_capstone_data(b)
            for name in OUTPUT_FILES:
                self.assertEqual((Path(a)/name).read_bytes(),(Path(b)/name).read_bytes())
            self.assertEqual(pa.profile,pb.profile)
            self.assertEqual(pa.frozen_data.hashes,pb.frozen_data.hashes)

    def test_model_profile_is_bound_to_new_tokenizer(self):
        with TemporaryDirectory() as d:
            result = prepare_capstone_data(d)
            m = load_model_config(Path(d)/"model_config.json",tokenizer_path=result.tokenizer_path)
            self.assertEqual(m,result.profile)
            self.assertEqual(m.vocab_size,512)
            self.assertEqual(m.tokenizer_sha256,
                             sha256(result.tokenizer_path.read_bytes()).hexdigest())
            self.assertNotEqual(m.tokenizer_sha256,
                                sha256((DEFAULT_ROOT/"artifacts/tokenizer_ch02.json").read_bytes()).hexdigest())
            self.assertEqual(len(result.tokenizer.merges),253)

    def test_manifest_and_packed_target_conservation(self):
        with TemporaryDirectory() as d:
            result = prepare_capstone_data(d)
            manifest = json.loads(result.manifest_path.read_bytes())
            self.assertEqual(manifest["parameter_budget"]["total"],131392)
            self.assertEqual(manifest["reserved_test"],{"document_count":6,"encoded_documents":0,
                         "encoded_tokens":0,"scored":False,"blind_benchmark":False})
            self.assertNotIn("test",manifest["encoding_stats"])
            self.assertEqual(manifest["tokenizer"]["fit_documents"],28)
            for split, content, targets, rows, segments in (("train",3044,3072,28,56),
                                                            ("val",719,725,7,13)):
                stats = manifest["encoding_stats"][split]
                self.assertEqual(stats["content_tokens"], content)
                self.assertEqual(stats["target_tokens"], targets)
                self.assertEqual(stats["roundtrip_documents"], EXPECTED_COUNTS[split])
                dataset = build_packed_dataset(result.frozen_data,split,context_length=128,
                                               chunk_length=64,pack=True)
                eos_count = sum(seg.labels.count(ByteBPETokenizer.EOS_ID)
                                for row in dataset.rows for seg in row.segments)
                self.assertEqual((dataset.target_count,len(dataset),dataset.segment_count),
                                 (targets,rows,segments))
                self.assertEqual(eos_count,EXPECTED_COUNTS[split])

    def test_existing_outputs_never_overwritten(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"model_config.json"
            p.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                prepare_capstone_data(d)
            self.assertEqual(p.read_bytes(),b"existing")
            self.assertFalse((Path(d)/"tokenizer.json").exists())

    def test_manifests_match_file_bytes(self):
        with TemporaryDirectory() as d:
            result = prepare_capstone_data(d)
            manifest = json.loads(result.manifest_path.read_bytes())
            for rel, digest in manifest["hashes"].items():
                root = Path(d) if rel in OUTPUT_FILES else DEFAULT_ROOT
                self.assertEqual(sha256((root/rel).read_bytes()).hexdigest(),digest)
            self.assertEqual(result.frozen_data.hashes["data_manifest.json"],
                             sha256(result.manifest_path.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
