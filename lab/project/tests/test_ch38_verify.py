"""Auditor/oracle tests use fresh synthetic fixtures, not CH38 model or test corpus."""
import importlib.util
import json
import struct
import zipfile
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from arabic_llm.capstone_inference import CapstoneBackend, file_sha, frame_continuation
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.serving_protocol import ServingRequest
from arabic_llm.serving_worker import WorkerRequestError
from arabic_llm.sft_checkpoint import model_digest
from arabic_llm.tokenizer import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/"scripts"/(name+".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit = module("audit_ch38")
verify = module("verify_ch38_inference")


class IndependentAuditTests(unittest.TestCase):
    def test_group_quota_and_order(self):
        g = ["a","b","c","d","e","f","g"]
        a = audit.ranked_split(g, 73, (70,15,15))
        self.assertEqual(a, audit.ranked_split(reversed(g), 73, (70,15,15)))
        self.assertEqual([len(a[x]) for x in ("train","val","test")], [5,1,1])
        self.assertEqual(set.union(*a.values()), set(g))
        self.assertEqual(sum(map(len, a.values())), len(g))

    def test_bpe_does_not_merge_across_documents(self):
        self.assertEqual(audit.independent_bpe(["a","b","a","b"], 260, 1),
                         ([], [[97],[98],[97],[98]]))

    def test_bpe_tie_break_and_frequency(self):
        rules, ids = audit.independent_bpe(["cdcd","abab"], 260, 2)
        self.assertEqual(rules, [[97,98]])
        self.assertEqual(ids, [[99,100,99,100], [259,259]])
        self.assertEqual(audit.independent_bpe(["ab","cd"], 270, 2)[0], [])

    def test_bpe_overlap_and_priority(self):
        self.assertEqual(audit.merge_once([97]*5, (97,97), 259), [259,259,97])
        rules = [[97,98],[259,99]]
        self.assertEqual(audit.encode_known("abcabc", rules), [260,260])

    def test_unicode_bpe_matches_fixture_implementation(self):
        docs = ["\u0623\u0644\u0641 \u0623\u0644\u0641", "\u0628\u064a\u062a \u0628\u064a\u062a", "the book"]
        rules, _ = audit.independent_bpe(docs, 270, 2)
        tok = ByteBPETokenizer().fit(docs, 270, min_frequency=2)
        self.assertEqual(rules, list(map(list,tok.merges)))
        self.assertEqual(audit.encode_known("\u0628\u064a\u062a \u062c\u062f\u064a\u062f", rules), tok.encode("\u0628\u064a\u062a \u062c\u062f\u064a\u062f"))

    def test_formula_and_shapes(self):
        c = dict(vocab_size=1024,d_model=128,n_layers=4,n_kv_heads=2,
                 head_dim=32,ffn_hidden_dim=384,tie_embeddings=True,linear_bias=False)
        self.assertEqual(audit.count_expected_parameters(c), 918656)
        shapes = audit.expected_shapes(c)
        self.assertEqual(len(shapes), 38)
        self.assertEqual(shapes["blocks.3.attention.qkv.k_weight"],[64,128])
        self.assertEqual(sum(math.prod(v) for v in shapes.values()),918656)


class CheckpointByteAuditTests(unittest.TestCase):
    """Create an independent tiny archive fixture; not a trainable checkpoint."""
    def make_archive(self, path, *, negative_second=False, bad_moment_shape=False):
        c = dict(vocab_size=259, d_model=4, n_layers=1, n_kv_heads=1,
                 head_dim=2, ffn_hidden_dim=8, tie_embeddings=True, linear_bias=False)
        shapes = audit.expected_shapes(c)
        run = {"fixture": True}
        data_sha = "b"*64
        binding = {"data_sha256": data_sha, "config": c, "run_sha256": audit.digest(audit.canonical(run)),
                   "windows_per_epoch": [1]}
        metadata = {"binding": binding, "cursor":{"epoch":1,"next_window":0},
                    "engine":{"completed_updates":1,"attempted_windows":1,"precision":"fp32",
                              "scaler":None,"schedule":{"total_steps":1}},
                    "model":{"modes":{"":False},"trainable":{p:True for p in shapes}},
                    "optimizer":{"groups":[{"params":list(shapes)}],"steps":{p:1 for p in shapes}}}
        entries, contents, weights = [], {}, {}
        for role in ("model","moment1","moment2"):
            for j,(param,shape) in enumerate(shapes.items()):
                if bad_moment_shape and role=="moment1" and j==0:
                    shape=[math.prod(shape)]  # Same bytes and count, wrong architecture.
                value = -1.0 if negative_second and role=="moment2" and j==0 else 0.25
                raw=struct.pack("<f",value)*math.prod(shape)
                member=f"tensor-{len(entries):06d}.bin"
                h=audit.digest(raw)
                entries.append({"name":role+"/"+param,"shape":shape,"dtype":"float32",
                                "nbytes":len(raw),"sha256":h,"member":member})
                contents[member]=raw
                if role=="model":
                    weights[param]={"shape":shape,"dtype":"torch.float32","sha256":h}
        raw=b"rng"
        member=f"tensor-{len(entries):06d}.bin"
        entries.append({"name":"rng/torch_cpu","shape":[len(raw)],"dtype":"uint8",
                        "nbytes":len(raw),"sha256":audit.digest(raw),"member":member})
        contents[member]=raw
        mraw=audit.canonical(metadata)
        manifest={"byte_order":"little","metadata":{"nbytes":len(mraw),"sha256":audit.digest(mraw)},
                  "tensors":entries}
        with zipfile.ZipFile(path,"w") as z:
            z.writestr("manifest.json",audit.canonical(manifest))
            z.writestr("metadata.json",mraw)
            for member, raw in contents.items():
                z.writestr(member,raw)
        report={"checkpoint_sha256":audit.file_sha(path),"checkpoint_bytes":path.stat().st_size,
                "binding":binding,"run_contract":run,"cursor":metadata["cursor"],
                "successful_updates":1,"attempted_windows":1,"parameters":audit.count_expected_parameters(c),
                "final_model_sha256":audit.digest(audit.canonical(weights)),"initial_model_sha256":"a"*64}
        return report,c,data_sha

    def test_fresh_small_archive_and_corrupted_digest(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)/"fixture.ckpt"
            r,c,h=self.make_archive(p)
            out=audit.check_checkpoint(p,r,c,h)
            self.assertEqual(out["parameters"],r["parameters"])
            self.assertTrue(out["all_model_and_moment_floats_finite"])
            r["checkpoint_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"checkpoint SHA"):
                audit.check_checkpoint(p,r,c,h)

    def test_semantic_moment_rejections_even_with_valid_hashes(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)/"negative.ckpt"
            r,c,h=self.make_archive(p,negative_second=True)
            with self.assertRaisesRegex(ValueError,"negative AdamW"):
                audit.check_checkpoint(p,r,c,h)
            p=Path(folder)/"shape.ckpt"
            r,c,h=self.make_archive(p,bad_moment_shape=True)
            with self.assertRaisesRegex(ValueError,"exact architecture"):
                audit.check_checkpoint(p,r,c,h)


class InferenceOracleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"tokenizer.json"
        self.tok = ByteBPETokenizer()
        self.tok.save(self.path)
        self.cfg = ModelConfig(profile="verify_fixture",vocab_size=self.tok.vocab_size,
                               context_length=128,d_model=16,n_layers=1,n_q_heads=2,
                               n_kv_heads=1,head_dim=8,ffn_hidden_dim=32,binding_mode="frozen",
                               tokenizer_sha256=file_sha(self.path))
        self.model = PackedDecoderLM(self.cfg,seed=37,dtype=torch.float32,device="cpu",
                                     backend="sdpa_math").eval()
        self.sha = model_digest(self.model)
        self.backend = CapstoneBackend(self.model,self.tok,self.path,self.sha,"a"*64)

    def test_boundary_and_repeat_plan(self):
        plan = verify.request_plan(self.tok,128)
        self.assertEqual(len(plan),7)
        self.assertEqual([s for _,s in plan],["ok"]*4+["context_limit"]*2+["ok"])
        self.assertEqual(plan[0][0].prompt,plan[-1][0].prompt)
        for req,status in plan:
            size = len(frame_continuation(self.tok,req.prompt))+req.max_new_tokens
            self.assertEqual(size<=128,status=="ok")
        self.assertEqual(len(frame_continuation(self.tok,plan[3][0].prompt)),127)

    def test_tie_and_smallest_allowed_argmax(self):
        class Dummy:
            config=SimpleNamespace(context_length=8,vocab_size=259)
            def __call__(self,x,**kwargs):
                return torch.zeros((1,x.shape[1],259),dtype=torch.float32)
        out = verify.direct_greedy(Dummy(),self.tok,[self.tok.BOS_ID],3)
        self.assertEqual(out["generated_ids"],[0,0,0])
        self.assertEqual(out["minimum_top1_top2_logit_margin"],0.0)
        self.assertEqual(out["forward_token_positions"],6)

    def test_eos_and_strict_unicode(self):
        class Dummy:
            config=SimpleNamespace(context_length=8,vocab_size=259)
            def __init__(self, sequence):
                self.sequence=iter(sequence)
            def __call__(self,x,**kwargs):
                out=torch.zeros((1,x.shape[1],259),dtype=torch.float32)
                out[0,-1,next(self.sequence)]=1
                return out
        out = verify.direct_greedy(Dummy([self.tok.EOS_ID]),self.tok,[self.tok.BOS_ID],3)
        self.assertEqual(out["stop_reason"],"eos")
        self.assertTrue(out["utf8_valid"])
        bad = verify.direct_greedy(Dummy([255]),self.tok,[self.tok.BOS_ID],1)
        self.assertFalse(bad["utf8_valid"])
        self.assertEqual(bad["text"],"\ufffd")

    def test_full_vs_cache(self):
        req=ServingRequest("fixture","hello",5)
        ids=frame_continuation(self.tok,req.prompt)
        cached=self.backend(req)
        direct=verify.direct_greedy(self.model,self.tok,ids,5)
        self.assertEqual(cached["generated_ids"],direct["generated_ids"])
        self.assertEqual(cached["text"],direct["text"])
        self.assertEqual(cached["utf8_valid"],direct["utf8_valid"])
        self.assertEqual(cached["stop_reason"],direct["stop_reason"])
        self.assertEqual(model_digest(self.model),self.sha)

    def test_context_reject_before_generation(self):
        with patch.object(self.backend.engine,"generate_ids") as gen:
            with self.assertRaises(WorkerRequestError) as err:
                self.backend(ServingRequest("fixture","x"*126,2))
            self.assertEqual(err.exception.code,"context_limit")
            gen.assert_not_called()
        with self.assertRaises(ValueError):
            verify.direct_greedy(self.model,self.tok,[self.tok.BOS_ID]*128,1)

    def test_fp64_nll_oracle_uniform(self):
        class Dummy:
            config=SimpleNamespace(vocab_size=259)
            def __call__(self,x,**kwargs):
                return torch.zeros((1,x.shape[1],259),dtype=torch.float32)
        segs=(SimpleNamespace(input_ids=[257,3],labels=[3,258]),
              SimpleNamespace(input_ids=[257,6,8],labels=[6,8,258]))
        ds=SimpleNamespace(rows=[SimpleNamespace(segments=segs)],target_count=5)
        got=verify.standalone_nll(Dummy(),ds)
        self.assertEqual((got["targets"],got["segments"]),(5,2))
        self.assertAlmostEqual(got["standalone_fp64_mean_nll"],math.log(259),places=13)


if __name__ == "__main__":
    unittest.main()
