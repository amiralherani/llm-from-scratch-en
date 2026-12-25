"""CH32 protocol/experiment/audit fault tests."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import audit_ch32 as audit
import run_ch32 as run


class CH32ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=run.load_config()[0]
        cls.rows=audit.read_jsonl(ROOT/"artifacts/ch32_rollouts.jsonl")
        cls.old=audit.read_jsonl(ROOT/"artifacts/ch31_rollouts.jsonl")
        cls.report=audit.load(ROOT/"artifacts/ch32_report.json")

    def test_frozen_config(self):
        self.assertEqual([v["bits"] for v in self.cfg["variants"]],[8,4])
        self.assertEqual([v["group_size"] for v in self.cfg["variants"]],[32,32])
        self.assertEqual(self.cfg["budget"]["new_rollouts"],336)
        self.assertEqual(self.cfg["budget"]["test_model_evaluations"],0)

    def test_modified_config_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"config.json"
            p.write_text("{}")
            with patch.object(run,"CONFIG",p), self.assertRaisesRegex(RuntimeError,"SHA-256"):
                run.load_config()

    def test_false_dependency_rejected_even_with_new_config_hash(self):
        bad=copy.deepcopy(self.cfg)
        bad["references"]["ch31_rollouts"]["sha256"]="0"*64
        raw=json.dumps(bad,sort_keys=True).encode()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"config.json"
            p.write_bytes(raw)
            with patch.object(run,"CONFIG",p),patch.object(run,"CONFIG_SHA256",hashlib.sha256(raw).hexdigest()):
                with self.assertRaisesRegex(RuntimeError,"frozen reference"):
                    run.load_config()

    def test_destination_nonoverwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"ch32_int8.ckpt"
            p.write_bytes(b"sentinel")
            with self.assertRaisesRegex(RuntimeError,"exist"):
                run.execute(p.parent)
            self.assertEqual(p.read_bytes(),b"sentinel")

    def test_scalar_oracle_known_cases(self):
        s,c,r=audit.quant_scalar((-7.,0.,7.,0.),4)
        self.assertEqual((s,c,r),(1.,[0,7,14,7],[-7.,0.,7.,0.]))
        self.assertEqual(audit.quant_scalar((0.,0.),4),(1.,[7,7],[0.,0.]))
        s,c,r=audit.quant_scalar((-127.,.5,1.5,127.),8)
        self.assertEqual((s,c,r),(1.,[0,127,129,254],[-127.,0.,2.,127.]))

    def test_row_coverage_and_pairs(self):
        self.assertTrue(audit.validate_rows(self.rows,self.old,self.cfg))
        self.assertEqual(run.summary_rows(self.rows,self.cfg),self.report["summaries"])

    def test_reject_missing_duplicate_order(self):
        for bad in (self.rows[:-1],self.rows[:1]+self.rows[:-1],list(reversed(self.rows))):
            with self.subTest(n=len(bad)),self.assertRaises(RuntimeError):
                audit.validate_rows(bad,self.old,self.cfg)

    def test_false_diagnostics_rejected(self):
        for key,value in (("seed",0),("split","test"),("forward_token_positions",0),
                          ("same_generated_ids",False),("trace_logits_compared",0),
                          ("trace_top1_matches",10**9),("cache_max_scaled_error",1.1),
                          ("trace_error_sse",-1),("trace_max_abs_error",float("inf"))):
            bad=[dict(r) for r in self.rows]
            bad[0][key]=value
            with self.subTest(key=key),self.assertRaises(RuntimeError):
                audit.validate_rows(bad,self.old,self.cfg)

    def test_resealed_packed_byte_detected_by_scalar_oracle(self):
        # A syntactically sound file with one changed packed byte and updated tensor hash
        # must fail independent derivation, not just the CRC/hash check.
        original=ROOT/"artifacts/ch32_int4.ckpt"
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/"mutated.ckpt"
            with zipfile.ZipFile(original) as z:
                entries={n:z.read(n) for n in z.namelist()}
            mf=json.loads(entries["manifest.json"])
            desc=next(e for e in mf["tensors"] if e["name"].startswith("codes/"))
            n=desc["member"]
            raw=bytearray(entries[n]); raw[0]^=1; entries[n]=bytes(raw)
            desc["sha256"]=hashlib.sha256(raw).hexdigest()
            entries["manifest.json"]=audit.canonical(mf)
            with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_STORED) as z:
                for k,v in entries.items():
                    z.writestr(k,v)
            # ZIP and every tensor checksum were regenerated and pass raw check.
            audit.read_container(target)
            model_config,source=audit.source_raw(self.cfg)
            with self.assertRaisesRegex(RuntimeError,"scalar expected packed"):
                audit.check_quantized(target,self.cfg["variants"][1],self.cfg,model_config,source)

    def test_independent_audit_replay(self):
        got=audit.audit(ROOT/"artifacts")
        self.assertEqual(got,audit.load(ROOT/"artifacts/ch32_independent_audit.json"))
        self.assertEqual(got["model_forwards_by_audit"],0)
        self.assertEqual(got["test_tokenizations_by_audit"],0)


if __name__=="__main__":
    unittest.main()
