"""Independent data-contract invariants for CH39; no evaluation encoding."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import importlib.util
import json
from collections import Counter
from hashlib import sha256
from arabic_llm.ch39_data import ROOT, CONFIG_SHA256, load_ch39_data, validate_groups, EvalTask
from arabic_llm.chat_template import Message
from arabic_llm.tokenizer import ByteBPETokenizer
from arabic_llm.instruction_data import normalize_request
from arabic_llm.tool_runtime import parse_envelope, Call

class CH39DataTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load_ch39_data(ROOT)

    def test_counts_and_kind_balance(self):
        d=self.data
        self.assertEqual({k:len(v) for k,v in d.sft.items()},{"train":60,"val":12})
        self.assertEqual({k:len(v) for k,v in d.preferences.items()},{"train":40,"val":8})
        self.assertEqual(Counter(r.kind for r in d.evaluation),{"arithmetic":6,"format":6,"context":6,"tool":6})

    def test_no_model_tokenization(self):
        with mock.patch.object(ByteBPETokenizer,"encode",side_effect=AssertionError("encoded")), \
             mock.patch.object(ByteBPETokenizer,"fit",side_effect=AssertionError("fit")):
            data=load_ch39_data(ROOT)
        self.assertEqual(data.audit["test_encoded"],0)
        self.assertFalse(data.audit["tokenizer_fitted"])

    def test_unique_split_groups(self):
        d=self.data
        trains={r.group_id for r in d.sft["train"]}
        vals={r.group_id for r in d.sft["val"]}
        evs={r.group_id for r in d.evaluation}
        self.assertFalse(trains&vals or trains&evs or vals&evs)
        self.assertEqual((len(trains),len(vals),len(evs)),(30,6,12))

    def test_primary_normalized_users_distinct(self):
        d=self.data
        prompts=[normalize_request(r.messages[-2].content) for v in d.sft.values() for r in v]
        prompts += [normalize_request(r.prompt[-1].content) for r in d.evaluation]
        self.assertEqual(len(prompts),96)
        self.assertEqual(len(set(prompts)),96)

    def test_disjoint_pretrain_passages(self):
        pretext={normalize_request(json.loads(x)["text"]) for x in (ROOT/"data/ch38/corpus.jsonl").read_text().splitlines()}
        d=self.data
        self.assertTrue(all(normalize_request(m.content) not in pretext for rows in d.sft.values() for r in rows for m in r.messages))
        self.assertTrue(all(normalize_request(r.expected) not in pretext for r in d.evaluation))

    def test_preferences_explicit_subset(self):
        d=self.data
        for split in ("train","val"):
            byid={r.id:r for r in d.sft[split]}
            for p in d.preferences[split]:
                s=byid[p.id.removesuffix("-pref")]
                self.assertEqual(p.prompt,s.messages[:-1])
                self.assertEqual(p.chosen,s.messages[-1].content)
                self.assertNotEqual(normalize_request(p.chosen),normalize_request(p.rejected))

    def test_same_split_bilingual(self):
        def check(rows):
            co=Counter((r.group_id,r.language) for r in rows)
            groups={r.group_id for r in rows}
            self.assertEqual(set(co),{(g,l) for g in groups for l in ("ar","en")})
            self.assertTrue(all(n==1 for n in co.values()))
        for rows in self.data.sft.values(): check(rows)
        for rows in self.data.preferences.values(): check(rows)
        check(self.data.evaluation)

    def test_tool_envelopes(self):
        for r in self.data.evaluation:
            if r.kind=="tool":
                self.assertIsInstance(parse_envelope(r.expected),Call)
        for rows in self.data.preferences.values():
            for r in rows:
                if r.chosen.startswith("{"):
                    self.assertIsInstance(parse_envelope(r.chosen),Call)
                    self.assertIsInstance(parse_envelope(r.rejected),Call)

    def test_manifest_tamper(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"configs/capstone").mkdir(parents=True)
            config=root/"configs/capstone/ch39_data.json"
            config.write_bytes((ROOT/"configs/capstone/ch39_data.json").read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
                load_ch39_data(root)

    def test_group_leakage_rejected(self):
        d=self.data; row=d.evaluation[0]
        target=d.sft["train"][0]
        bad=replace(row, id=target.group_id+"-"+row.language, group_id=target.group_id)
        with self.assertRaisesRegex(ValueError,"split group collision"):
            validate_groups(d.sft,d.preferences,(bad,*d.evaluation[1:]),set())

    def test_user_leakage_rejected(self):
        d=self.data; row=d.evaluation[0]
        bad=replace(row,prompt=(row.prompt[0],d.sft["train"][0].messages[1]))
        with self.assertRaisesRegex(ValueError,"duplicate user"):
            validate_groups(d.sft,d.preferences,(bad,*d.evaluation[1:]),set())

    def test_invalid_expected_int(self):
        row=next(r for r in self.data.evaluation if r.kind=="arithmetic")
        with self.assertRaisesRegex(ValueError,"noncanonical integer"):
            replace(row,expected="01")

    def test_config_sha_pinned(self):
        self.assertEqual(CONFIG_SHA256,sha256((ROOT/"configs/capstone/ch39_data.json").read_bytes()).hexdigest())

    def test_source_generator_byte_reproduction(self):
        spec=importlib.util.spec_from_file_location("builder",ROOT/"scripts/build_ch39_data.py")
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        payload,cfg=module.make()
        for name,raw in payload.items():
            self.assertEqual(raw,(ROOT/"data/ch39"/name).read_bytes())
        self.assertEqual(cfg,(ROOT/"configs/capstone/ch39_data.json").read_bytes())
