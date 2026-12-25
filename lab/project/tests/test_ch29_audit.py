"""Independent audit fault controls; synthetic rows, not heldout data."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import audit_ch29 as audit


class CH29AuditControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=audit.load(audit.CONFIG)
        cls.records={}
        cls.prompts={}
        cls.rows=[]
        # Fresh artificial fixtures, deliberately unrelated to CH27 gold.
        for s,n in audit.COUNTS.items():
            rec=[]
            for i in range(n):
                rid=f"fixture-{s}-{i:02d}"
                gid=f"fixture-{s}-g{i//2:02d}"
                record={"id":rid,"group_id":gid,"language":"ar" if i%2==0 else "en",
                        "operation":"add","operands":[0,0],"expected":0}
                rec.append(record)
                cls.prompts[rid]=[257,48,258]
            cls.records[s]=rec
        for m in audit.MODELS:
            for s in audit.SPLITS:
                for r in cls.records[s]:
                    for i in range(5):
                        seed=int(audit.sha(f'{cls.cfg["seed"]}|{r["id"]}|{i}'.encode())[:16],16)%(1<<63)
                        cls.rows.append({**r,"model":m,"split":s,"sample_index":i,
                            "temperature":0.0 if i==0 else 1.0,"top_k":None,
                            "method":"greedy" if i==0 else "sample","seed":seed,
                            "prompt_ids":cls.prompts[r["id"]],"generated_ids":[48,258],
                            "stop_reason":"eos","text":"0","utf8_valid":True,
                            "reward":1,"reason":"correct","parsed":0})

    def run_fixture(self, rows):
        return audit.check_rollouts(rows,self.records,self.prompts,self.cfg)

    def test_legal_complete_fixture(self):
        summary=self.run_fixture(self.rows)
        self.assertEqual(summary["rollouts"],1000)
        self.assertEqual(summary["test_rollouts"],200)
        self.assertEqual(summary["all_reason_counts"],{"correct":1000})

    def test_bad_seed(self):
        rows=deepcopy(self.rows)
        rows[12]["seed"]+=1
        with self.assertRaisesRegex(RuntimeError,"seed"):
            self.run_fixture(rows)

    def test_duplicate_row(self):
        rows=self.rows[:]
        rows[1]=rows[0]
        with self.assertRaisesRegex(RuntimeError,"evaluation inventory"):
            self.run_fixture(rows)

    def test_illegal_ids(self):
        rows=deepcopy(self.rows)
        rows[0]["generated_ids"]=[257,258]
        with self.assertRaisesRegex(RuntimeError,"legal"):
            self.run_fixture(rows)

    def test_laundered_reward(self):
        rows=deepcopy(self.rows)
        rows[0]["reward"]=0
        rows[0]["reason"]="incorrect"
        with self.assertRaisesRegex(RuntimeError,"reward"):
            self.run_fixture(rows)

    def test_paired_change_cancellation(self):
        pairs=[(0,1,"g1",False),(1,0,"g1",False),(1,1,"g2",True),(0,0,"g2",True)]
        got=audit.paired_stat(pairs,self.cfg,"base->sft","test","sample")
        self.assertEqual((got["improved"],got["regressed"],got["delta_rate"]),(1,1,0.0))
        self.assertEqual((got["cluster_bootstrap"]["lower"],got["cluster_bootstrap"]["upper"]),(0.0,0.0))


if __name__=="__main__":
    unittest.main()
