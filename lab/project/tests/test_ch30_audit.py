"""CH30 audit fault controls on invented rows; no held-out data or model."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import audit_ch30 as audit


class CH30AuditControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=audit.load(audit.CONFIG)
        cls.records={}
        cls.prompts={}
        cls.rows=[]
        for i in range(8):
            rid=f"fixture-{i:02d}"
            cls.records[rid] = {"id":rid,"group_id":f"fixture-group-{i//2:02d}",
                "language":"ar" if i%2==0 else "en","operation":"add",
                "operands":[0,0],"expected":0}
            cls.prompts[rid] = [257,48,258]
        for m in cls.cfg["modes"]:
            for rec in cls.records.values():
                for i in m["sample_indices"]:
                    seed=int(audit.sha(f'{cls.cfg["seed"]}|{rec["id"]}|{i}'.encode())[:16],16)%(1<<63)
                    cls.rows.append({**rec,"mode":m["name"],"model":"grpo","split":"val",
                        "sample_index":i,"temperature":m["temperature"],"top_k":m["top_k"],
                        "top_p":m["top_p"],"method":"greedy" if i==0 else "sample","seed":seed,
                        "prompt_ids":cls.prompts[rec["id"]],"generated_ids":[48,258],
                        "stop_reason":"eos","text":"0","utf8_valid":True,"reward":1,
                        "reason":"correct","parsed":0,"forward_calls":2,"forward_token_positions":7})

    def validate(self,rows):
        return audit.validate_rows(rows,self.cfg,self.records,self.prompts)

    def test_valid_inventory_and_summary(self):
        budget,reasons,stops=self.validate(self.rows)
        self.assertEqual(budget["rollouts"],168)
        self.assertEqual(budget["forward_calls"],336)
        self.assertEqual(budget["forward_token_positions"],1176)
        self.assertEqual(reasons,{"correct":168})
        self.assertEqual(stops,{"eos":168})
        modes=audit.summaries(self.rows,self.cfg)
        self.assertEqual([m["attempts"] for m in modes],[8]+[32]*5)
        self.assertTrue(all(m["reward_mean"]==1.0 for m in modes))

    def test_wrong_seed_is_rejected(self):
        rows=deepcopy(self.rows)
        rows[0]["seed"]+=1
        with self.assertRaisesRegex(RuntimeError,"stable paired seed"):
            self.validate(rows)

    def test_wrong_count_or_reward_is_rejected(self):
        for field in ("forward_calls","forward_token_positions","reward"):
            with self.subTest(field=field):
                rows=deepcopy(self.rows)
                rows[0][field]+=1
                with self.assertRaises(RuntimeError):
                    self.validate(rows)

    def test_duplicate_or_historical_change_is_rejected(self):
        rows=deepcopy(self.rows)
        rows[1]=rows[0]
        with self.assertRaisesRegex(RuntimeError,"ordered unique rollout coverage"):
            self.validate(rows)
        prior=[{k:r[k] for k in audit.ROW_FIELDS} for r in self.rows
               if r["mode"] in ("greedy","full")]
        self.assertTrue(audit.prior_parity(self.rows,prior)["all_exact"])
        prior[0]["generated_ids"]=[49,258]
        with self.assertRaisesRegex(RuntimeError,"historical full row"):
            audit.prior_parity(self.rows,prior)


if __name__ == "__main__":
    unittest.main()
