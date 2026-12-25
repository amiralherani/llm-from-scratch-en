"""CH33: a real path with control of the logits, to test every rejection and bonus branch."""
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from arabic_llm.cached_inference_engine import CachedInferenceEngine
from arabic_llm.chat_generation import ChatGenerationResult
from arabic_llm.chat_template import Message
from arabic_llm.model_config import ModelConfig
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.sampling import SamplingConfig
from arabic_llm.speculative_cache import RollbackKVCache
from arabic_llm.speculative_engine import SpeculativeInferenceEngine, SpeculativeInferenceResult
from arabic_llm.tokenizer import ByteBPETokenizer
from ar import ar  # Arabic data by its Latin name: project/src/ar.json

PAD, BOS, EOS = 256, 257, 258


def completion(r):
    return ChatGenerationResult(r.prompt_ids, r.generated_ids, r.ids, r.text, r.utf8_valid, r.stop_reason)


class SpeculativeEngineTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tokenizer.json"
        self.tokenizer = ByteBPETokenizer()
        self.tokenizer.save(self.path)
        self.cfg = ModelConfig(
            profile="speculative_test", vocab_size=259, context_length=96,
            d_model=8, n_layers=2, n_q_heads=2, n_kv_heads=1, head_dim=4,
            ffn_hidden_dim=16, binding_mode="frozen",
            tokenizer_sha256=sha256(self.path.read_bytes()).hexdigest(),
        )
        self.build()

    def build(self, context=None):
        config = self.cfg if context is None else replace(self.cfg, context_length=context)
        self.target = PackedDecoderLM(config, seed=23)
        self.draft = PackedDecoderLM(config, seed=97)
        self.engine = SpeculativeInferenceEngine(self.target, self.draft, self.tokenizer, tokenizer_path=self.path)
        self.reference = CachedInferenceEngine(self.target, self.tokenizer, tokenizer_path=self.path)

    def counters(self, r):
        self.assertIsInstance(r, SpeculativeInferenceResult)
        self.assertEqual(r.rounds, len(r.events))
        self.assertEqual(r.target_forward_calls, r.rounds)
        self.assertEqual(r.draft_forward_calls, r.rounds + r.proposed_tokens)
        self.assertEqual(r.forward_calls, r.target_forward_calls + r.draft_forward_calls)
        self.assertEqual(r.forward_token_positions, r.target_forward_token_positions + r.draft_forward_token_positions)
        self.assertEqual(r.target_forward_token_positions, sum(e.target_input_positions for e in r.events))
        self.assertEqual(r.draft_forward_token_positions, sum(e.draft_input_positions for e in r.events))
        self.assertEqual(r.proposed_tokens, sum(len(e.candidates) for e in r.events))
        self.assertEqual(r.accepted_tokens, sum(e.accepted_count for e in r.events))
        self.assertEqual(r.discarded_tokens, r.proposed_tokens-r.accepted_tokens)
        self.assertEqual(r.rejections, r.correction_tokens)
        self.assertEqual(r.rejections, sum(e.correction_token is not None for e in r.events))
        self.assertEqual(r.bonus_tokens, sum(e.bonus_token is not None for e in r.events))
        self.assertEqual(r.target_rollback_positions, r.discarded_tokens)
        self.assertEqual(r.draft_rollback_positions, r.discarded_tokens)
        self.assertEqual(len(r.generated_ids), r.accepted_tokens+r.correction_tokens+r.bonus_tokens)
        prefix = list(r.prompt_ids)
        peak = 0
        for i, e in enumerate(r.events):
            self.assertEqual(e.prefix_length, len(prefix))
            self.assertEqual(e.candidates.count(EOS), int(e.candidates[-1] == EOS))
            self.assertEqual(e.target_input_positions, (len(r.prompt_ids) if i == 0 else 1) + len(e.candidates))
            self.assertEqual(e.target_input_positions, e.draft_input_positions)
            peak = max(peak, len(prefix)+len(e.candidates))
            prefix.extend(e.candidates[:e.accepted_count])
            if e.correction_token is not None:
                prefix.append(e.correction_token)
                self.assertIsNone(e.bonus_token)
            if e.bonus_token is not None:
                prefix.append(e.bonus_token)
        self.assertEqual(tuple(prefix), r.ids)
        c = self.target.config
        per_pos = 2*c.n_layers*c.n_kv_heads*c.head_dim*4
        self.assertEqual(r.peak_target_cache_bytes, peak*per_pos)
        self.assertEqual(r.peak_draft_cache_bytes, peak*per_pos)
        self.assertEqual(r.peak_combined_cache_bytes, 2*peak*per_pos)

    def scripted(self, policy):
        """Replace every row after a real forward; we record the history to catch a shift error."""
        self.seen = []
        self.truncations = []
        self.prefixes = {}
        original_forward = RollbackKVCache.forward
        original_truncate = RollbackKVCache.truncate

        def forward(cache, x):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(any(m.training for m in cache._model.modules()))
            logits = original_forward(cache, x)
            target = cache._model is self.target
            prefix = self.prefixes.setdefault(cache, [])
            output = torch.full_like(logits, -1000.)
            self.seen.append((cache, target, tuple(x[0].tolist())))
            for j, token in enumerate(x[0].tolist()):
                prefix.append(token)
                row = policy(target, tuple(prefix))
                if isinstance(row, int):
                    row = {row: 100.0}
                for i, value in row.items():
                    output[0,j,i] = value
            self.assertEqual(cache.length, len(prefix))
            return output

        def truncate(cache, length):
            self.truncations.append((cache._model is self.target, cache.length, length))
            original_truncate(cache, length)
            del self.prefixes[cache][length:]

        self.enterContext(mock.patch.object(RollbackKVCache, "forward", new=forward))
        self.enterContext(mock.patch.object(RollbackKVCache, "truncate", new=truncate))

    def test_joint_target_alignment_bonus_then_eos_and_real_counters(self):
        prompt = (BOS, 98)
        def policy(target, prefix):
            return [65, 66, 67, 68, EOS][min(4, max(0,len(prefix)-2))]
        self.scripted(policy)
        r = self.engine.generate_ids(prompt, gamma=2, max_new_tokens=8)
        self.assertEqual(r.generated_ids, (65,66,67,68,EOS))
        self.assertEqual(r.stop_reason, "eos")
        self.assertEqual([chunk for _,t,chunk in self.seen if t], [(BOS,98,65,66),(67,68,EOS)])
        self.assertEqual([chunk for _,t,chunk in self.seen if not t], [prompt,(65,),(66,),(67,),(68,),(EOS,)])
        self.assertEqual(r.bonus_tokens, 1)
        self.assertEqual(r.target_forward_calls, 2)
        self.assertEqual(self.truncations, [])
        self.assertTrue(all(cache.length == cache.nbytes == 0 for cache,_,_ in self.seen))
        self.counters(r)

    def test_middle_rejection_discards_suffix_and_resyncs_both(self):
        prompt = (BOS,)
        def policy(target, prefix):
            mp = {
                prompt:65, prompt+(65,):(66 if target else 90),
                prompt+(65,90):91, prompt+(65,66):67, prompt+(65,66,67):EOS,
            }
            return mp.get(prefix, 88)
        self.scripted(policy)
        r = self.engine.generate_ids(prompt, gamma=3, max_new_tokens=4)
        self.assertEqual(r.generated_ids, (65,66,67,EOS))
        self.assertEqual(r.events[0].candidates, (65,90,91))
        self.assertEqual(r.events[0].accepted_count, 1)
        self.assertEqual(r.events[0].correction_token, 66)
        self.assertEqual(r.events[1].candidates, (67,EOS))
        self.assertEqual(self.truncations, [(True,4,2),(False,4,2)])
        self.assertEqual([chunk for _,t,chunk in self.seen if t], [(BOS,65,90,91),(66,67,EOS)])
        self.counters(r)

    def test_reject_draft_eos_then_stop_on_accepted_eos(self):
        self.scripted(lambda target,prefix: 65 if target and prefix==(BOS,) else EOS)
        r = self.engine.generate_ids([BOS], gamma=4, max_new_tokens=6)
        self.assertEqual(r.generated_ids,(65,EOS))
        self.assertEqual([e.candidates for e in r.events], [(EOS,), (EOS,)])
        self.assertEqual(r.rejections,1)
        self.assertEqual(r.bonus_tokens,0)
        self.counters(r)

    def test_correction_eos_stops_even_if_draft_has_other_suffix(self):
        self.scripted(lambda target,prefix: EOS if target else 65)
        r = self.engine.generate_ids([BOS], gamma=3, max_new_tokens=6)
        self.assertEqual(r.generated_ids,(EOS,))
        self.assertEqual(r.events[0].candidates,(65,65,65))
        self.assertEqual(r.discarded_tokens,3)
        self.assertEqual(r.rounds,1)
        self.assertEqual(r.stop_reason,"eos")
        self.counters(r)

    def test_budget_and_context_stop_without_bonus(self):
        self.build(context=4)
        self.scripted(lambda target,prefix:65)
        for prompt,budget,reason in [([BOS],2,"max_new_tokens"),([BOS,EOS],9,"context_limit")]:
            r=self.engine.generate_ids(prompt,gamma=20,max_new_tokens=budget)
            self.assertEqual(r.generated_ids,(65,65))
            self.assertEqual(r.bonus_tokens,0)
            self.assertEqual(r.stop_reason,reason)
            self.counters(r)

    def test_zero_budget_and_full_context_no_cache(self):
        self.build(context=3)
        with mock.patch("arabic_llm.speculative_engine.RollbackKVCache",side_effect=AssertionError("unexpected cache")):
            for prompt,budget,reason in [([BOS],0,"max_new_tokens"),([BOS,65,EOS],6,"context_limit")]:
                r=self.engine.generate_ids(prompt,gamma=4,max_new_tokens=budget)
                self.assertEqual(r.generated_ids,())
                self.assertEqual(r.stop_reason,reason)
                self.counters(r)

    def test_real_greedy_parity_across_gamma_and_distinct_models(self):
        self.target.blocks[0].eval()
        self.draft.blocks[1].eval()
        flags=[m.training for model in (self.target,self.draft) for m in model.modules()]
        weights=[{k:v.clone() for k,v in model.state_dict().items()} for model in (self.target,self.draft)]
        rng=torch.random.get_rng_state().clone()
        history=[Message("user",ar("marhaban")),Message("assistant","Hi"),Message("user","A")]
        expected=self.reference.generate_chat(history,max_new_tokens=9)
        for gamma in (1,2,4,16):
            with self.subTest(gamma=gamma):
                actual=self.engine.generate_chat(history,max_new_tokens=9,gamma=gamma,seed=88)
                self.assertEqual(completion(actual),completion(expected))
                self.counters(actual)
                self.assertTrue(all(not e.acceptance_probabilities and not e.acceptance_uniforms for e in actual.events))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertEqual(flags,[m.training for model in (self.target,self.draft) for m in model.modules()])
        for model,before in zip((self.target,self.draft),weights):
            self.assertTrue(all(torch.equal(v,before[k]) for k,v in model.state_dict().items()))
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_real_sampling_seed_reproducibility_and_filters(self):
        rng=torch.random.get_rng_state().clone()
        for cfg in (
            SamplingConfig(temperature=1.0),
            SamplingConfig(temperature=0.7),
            SamplingConfig(temperature=1.0,top_k=20),
            SamplingConfig(temperature=1.0,top_p=0.9),
            SamplingConfig(temperature=0.9,top_k=20,top_p=0.9),
        ):
            with self.subTest(cfg=cfg):
                kw=dict(sampling=cfg,gamma=3,max_new_tokens=8,seed=12)
                r=self.engine.generate_ids([BOS,65],**kw)
                self.assertEqual(r,self.engine.generate_ids([BOS,65],**kw))
                self.assertNotIn(PAD,r.generated_ids)
                self.assertNotIn(BOS,r.generated_ids)
                for e in r.events:
                    n=e.accepted_count+int(e.correction_token is not None)
                    self.assertEqual(len(e.acceptance_probabilities),n)
                    self.assertEqual(len(e.acceptance_uniforms),n)
                    for i,(a,u) in enumerate(zip(e.acceptance_probabilities,e.acceptance_uniforms)):
                        self.assertTrue(0<=a<=1 and 0<=u<1)
                        self.assertEqual(u<a,i<e.accepted_count)
                self.counters(r)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_sampled_disjoint_topk_correction_and_no_q_support_overlap(self):
        self.scripted(lambda target,prefix:66 if target else 65)
        r=self.engine.generate_ids([BOS],sampling=SamplingConfig(temperature=1.,top_k=1),
                                   gamma=2,max_new_tokens=2)
        self.assertEqual(r.generated_ids,(66,66))
        self.assertEqual(r.accepted_tokens,0)
        self.assertEqual(r.correction_tokens,2)
        self.assertTrue(all(e.acceptance_probabilities==(0.0,) for e in r.events))
        self.counters(r)

    def test_sampled_rejection_draws_positive_residual_not_target_distribution(self):
        # p(A)=.2,q(A)=.8: force proposing A and u=.9; the positive remainder is B only.
        def policy(target,prefix):
            return {65:math.log(.2 if target else .8),66:math.log(.8 if target else .2)}
        self.scripted(policy)
        seen=[]
        def draw_dist(probs,generator):
            seen.append(probs.clone())
            return int(probs.argmax().item())
        with mock.patch("arabic_llm.speculative_engine.draw_distribution",side_effect=draw_dist):
            with mock.patch("arabic_llm.speculative_engine.torch.rand",return_value=torch.tensor(.9,dtype=torch.float64)):
                r=self.engine.generate_ids([BOS],sampling=SamplingConfig(temperature=1.,top_k=2),
                                           gamma=1,max_new_tokens=1)
        self.assertEqual(r.generated_ids,(66,))
        self.assertAlmostEqual(r.events[0].acceptance_probabilities[0],.25,places=6)
        self.assertEqual(len(seen),2)
        self.assertAlmostEqual(float(seen[0][65]),.8,places=6)
        self.assertEqual(float(seen[1][65]),0.)
        self.assertEqual(float(seen[1][66]),1.)
        self.counters(r)

    def test_sampled_equal_distribution_accepts_and_has_bonus(self):
        self.scripted(lambda target,prefix:65)
        r=self.engine.generate_ids([BOS],sampling=SamplingConfig(temperature=1.,top_k=1),
                                   gamma=1,max_new_tokens=2)
        self.assertEqual(r.generated_ids,(65,65))
        self.assertEqual(r.events[0].acceptance_probabilities,(1.,))
        self.assertEqual(r.bonus_tokens,1)
        self.assertEqual(r.rejections,0)
        self.counters(r)

    def test_sampled_empirical_small_distribution(self):
        # a small statistical test independent of the weights; not used to prove the law.
        target=self.target
        class CheapCache:
            def __init__(self,model):
                self.model=model
                self.length=0
            @property
            def nbytes(self):
                return self.length*64
            def forward(self,x):
                self.length+=x.shape[1]
                logits=torch.full((1,x.shape[1],259),-1000.,dtype=torch.float32)
                prob=.3 if self.model is target else .8
                logits[:,:,65]=math.log(prob)
                logits[:,:,66]=math.log(1-prob)
                return logits
            def truncate(self,n):
                self.length=n
            def reset(self):
                self.length=0
        with mock.patch("arabic_llm.speculative_engine.RollbackKVCache",CheapCache):
            samples=[self.engine.generate_ids([BOS],sampling=SamplingConfig(temperature=1.,top_k=2),
                         gamma=1,max_new_tokens=1,seed=i).generated_ids[0] for i in range(384)]
        self.assertTrue(set(samples)<={65,66})
        self.assertLess(abs(samples.count(65)/len(samples)-.3),.09)

    def test_invalid_utf8_keeps_ids(self):
        self.scripted(lambda target,prefix:255 if len(prefix)==1 else EOS)
        r=self.engine.generate_ids([BOS],gamma=3,max_new_tokens=4)
        self.assertEqual(r.generated_ids,(255,EOS))
        self.assertFalse(r.utf8_valid)
        self.assertTrue(r.text)
        self.counters(r)

    def test_independent_models_and_same_context_enforced(self):
        with self.assertRaisesRegex(ValueError,"independent"):
            SpeculativeInferenceEngine(self.target,self.target,self.tokenizer,tokenizer_path=self.path)
        other=PackedDecoderLM(replace(self.cfg,context_length=97),seed=78)
        with self.assertRaisesRegex(ValueError,"context"):
            SpeculativeInferenceEngine(self.target,other,self.tokenizer,tokenizer_path=self.path)
        self.draft.token_embedding.weight=torch.nn.Parameter(self.target.token_embedding.weight.detach())
        with self.assertRaisesRegex(ValueError,"storage"):
            self.engine.generate_ids([BOS],max_new_tokens=0)

    def test_invalid_arguments_fail_even_when_no_work(self):
        cases=[
            ([BOS],{"gamma":0}),([BOS],{"gamma":True}),([BOS],{"seed":-1}),
            ([BOS],{"seed":True}),([BOS],{"max_new_tokens":-1}),
            ([BOS],{"max_new_tokens":True}),([BOS],{"sampling":SamplingConfig(top_k=258)}),
            ([PAD],{}),([BOS,BOS],{}),([BOS,999],{}),([],{}),([BOS,True],{}),
        ]
        for prompt,kw in cases:
            with self.subTest(prompt=prompt,kw=kw),self.assertRaises(ValueError):
                self.engine.generate_ids(prompt,**kw)

    def test_flags_and_cache_reset_even_when_verification_fails(self):
        self.target.blocks[0].eval()
        self.draft.blocks[1].eval()
        flags=[m.training for model in (self.target,self.draft) for m in model.modules()]
        def policy(target,prefix):
            if target:
                raise RuntimeError("forced verification failure")
            return 65
        self.scripted(policy)
        with self.assertRaisesRegex(RuntimeError,"forced"):
            self.engine.generate_ids([BOS],gamma=3,max_new_tokens=4)
        self.assertTrue(all(cache.length == cache.nbytes == 0 for cache,_,_ in self.seen))
        self.assertEqual(flags,[m.training for model in (self.target,self.draft) for m in model.modules()])
