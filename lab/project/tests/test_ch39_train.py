from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import math
import unittest
import torch

from arabic_llm.ch39_data import load_ch39_data
from arabic_llm.ch39_train import (
    ROOT, BASE_CKPT_SHA, BASE_MODEL_SHA, TOKENIZER_SHA, CONFIG_REL, HYPER,
    prepare, make_order, digest, file_sha, check_reference, check_baseline, make_binding,
)
from arabic_llm.chat_template import encode_chat
from arabic_llm.preference_data import collate_preference_records
from arabic_llm.sft import make_sft_labels
from arabic_llm.tokenizer import ByteBPETokenizer

class TestCH39TrainingPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # test does not pass through the training interface, even as tokens, and BPE is not relearned.
        with patch.object(ByteBPETokenizer,"fit",side_effect=AssertionError("CH39 fit forbidden")), \
             patch("arabic_llm.ch39_train.encode_chat",wraps=encode_chat) as sft_spy, \
             patch("arabic_llm.ch39_train.collate_preference_records",wraps=collate_preference_records) as dpo_spy:
            cls.cfg,cls.plan,cls.tok,cls.profile=prepare(ROOT)
            cls.sft_seen={tuple(c.args[1]) for c in sft_spy.call_args_list}
            cls.dpo_seen={r.id for c in dpo_spy.call_args_list for r in c.args[0]}
        cls.data=load_ch39_data(ROOT)

    def test_frozen_config_exact(self):
        self.assertEqual(self.cfg,json.loads((ROOT/CONFIG_REL).read_bytes()))
        self.assertEqual(self.cfg["base"]["checkpoint_sha256"],BASE_CKPT_SHA)
        self.assertEqual(self.cfg["data"]["tokenizer_sha256"],TOKENIZER_SHA)
        self.assertEqual(self.cfg["geometry"]["vocab_size"],1024)

    def test_record_counts_and_coverage(self):
        for stage,rows,expected in (("sft",self.data.sft,90),("dpo",self.data.preferences,40)):
            p=self.cfg["plans"][stage]
            self.assertEqual(p["planned_updates"],expected)
            self.assertEqual(p["plan_sha256"],digest(p["data_plan"]))
            expected_ids=sorted(r.id for r in rows["train"])
            for ep in p["data_plan"]:
                self.assertEqual(sorted(i for w in ep["windows"] for b in w["microbatch_record_ids"] for i in b),expected_ids)

    def test_only_train_val_encoded(self):
        self.assertEqual(self.sft_seen,{r.messages for s in ("train","val") for r in self.data.sft[s]})
        self.assertEqual(self.dpo_seen,{r.id for s in ("train","val") for r in self.data.preferences[s]})

    def test_assistant_mask_excludes_other_roles_padding(self):
        count=0
        for b in self.plan["sft"]["fixed"]["train"]:
            labels=make_sft_labels(b)
            self.assertTrue(torch.equal(labels.ne(-100),b.assistant_candidate_mask))
            self.assertTrue((labels[~b.valid_mask]==-100).all())
            self.assertTrue(torch.equal(labels[b.assistant_candidate_mask],b.target_ids[b.assistant_candidate_mask]))
            count+=b.assistant_candidate_count
        self.assertEqual(count,830)

    def test_per_pass_units(self):
        p=self.cfg["plans"]
        self.assertEqual(p["sft"]["observation_per_pass"]["train"]["assistant_targets"],830)
        self.assertEqual(p["sft"]["observation_per_pass"]["val"]["assistant_targets"],228)
        self.assertEqual(p["dpo"]["observation_per_pass"]["train"],{"pairs":40,"chosen_targets":584,"rejected_targets":588})

    def test_reference_storage_and_grad_guards(self):
        p=torch.nn.Linear(2,2)
        r=torch.nn.Linear(2,2).requires_grad_(False).eval()
        check_reference(r,p)
        r.train()
        with self.assertRaises(ValueError):
            check_reference(r,p)
        r.eval()
        r.weight.grad=torch.ones_like(r.weight)
        with self.assertRaises(ValueError):
            check_reference(r,p)
        r.weight.grad=None
        r.weight=torch.nn.Parameter(p.weight.detach(),requires_grad=False)
        with self.assertRaises(ValueError):
            check_reference(r,p)

    def test_order_keeps_tail_exactly(self):
        ids=[str(i) for i in range(11)]
        w=make_order(ids,1,7,2,2)
        self.assertEqual(w,make_order(ids,1,7,2,2))
        self.assertEqual(sorted(i for x in w for b in x for i in b),sorted(ids))
        self.assertEqual(len(w[-1][-1]),1)
        with self.assertRaises(ValueError):
            make_order(["x","x"],1,7,2,2)

    def test_baseline_gate_does_not_use_metric_values(self):
        cfg_sha=file_sha(ROOT/CONFIG_REL)
        row={"status":"PASS","stage":"base","model_sha256":BASE_MODEL_SHA,
             "checkpoint_sha256":BASE_CKPT_SHA,"tokenizer_sha256":TOKENIZER_SHA,
             "training_config_sha256":cfg_sha,"evaluation_plan_sha256":self.cfg["evaluation_protocol_sha256"],
             "data_manifest_sha256":self.cfg["data"]["manifest_sha256"],"arbitrary_score":0}
        with TemporaryDirectory() as d:
            f=Path(d)/"base.json"
            f.write_text(json.dumps(row)); self.assertEqual(check_baseline(f,cfg_sha,self.cfg),file_sha(f))
            row["arbitrary_score"]=999
            f.write_text(json.dumps(row)); self.assertEqual(check_baseline(f,cfg_sha,self.cfg),file_sha(f))
            row["evaluation_plan_sha256"]="0"*64
            f.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                check_baseline(f,cfg_sha,self.cfg)

    def test_binding_terminal_and_lineage(self):
        conf=file_sha(ROOT/CONFIG_REL)
        s=make_binding("sft",self.cfg,conf,self.profile,
                       {"epoch":6,"successful_updates":90,"val":{"mean_nll":1.0}},BASE_CKPT_SHA)
        d=make_binding("dpo",self.cfg,conf,self.profile,
                       {"epoch":4,"successful_updates":40,"val":{"mean_loss":math.log(2)}},"a"*64,"b"*64)
        self.assertEqual(s.base_checkpoint_sha256,BASE_CKPT_SHA)
        self.assertEqual(d.sft_checkpoint_sha256,"a"*64)
        self.assertEqual(d.reference_model_sha256,"b"*64)
        self.assertEqual(d.beta,HYPER["dpo"]["beta"])

if __name__=="__main__":
    unittest.main()
