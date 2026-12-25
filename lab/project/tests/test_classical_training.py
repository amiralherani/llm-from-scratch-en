"""CH11 tests for the loss, evaluation, real training and gradient control."""
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        raise unittest.SkipTest("PyTorch not installed; CH11 tests not executed") from exc
    raise

from arabic_llm.classical_decoder import ClassicalConfig, ClassicalDecoderLM
from arabic_llm.classical_training import (
    evaluate_classical, masked_next_token_nll, train_classical_epoch,
)
from arabic_llm.tensor_batch import IGNORE_INDEX, collate_content_ids
from arabic_llm.tokenizer import ByteBPETokenizer

V = ByteBPETokenizer.BASE_VOCAB_SIZE
PAD = ByteBPETokenizer.PAD_ID


def batch(*docs, vocab_size=V, max_context=8):
    return collate_content_ids(docs, vocab_size=vocab_size, max_context=max_context)


def make_model(**overrides):
    args = dict(vocab_size=V, max_context=8, embedding_dim=16, num_heads=2,
                hidden_dim=24, num_layers=1, pad_id=PAD)
    args.update(overrides)
    return ClassicalDecoderLM(ClassicalConfig(**args), seed=701)


def adam(model, lr=0.01):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01,
                             foreach=False, fused=False)


def modes(model):
    return [m.training for m in model.modules()]


class MaskedNLLTests(unittest.TestCase):
    def test_uniform_logits(self):
        logits = torch.zeros(2, 3, 7, requires_grad=True)
        labels = torch.tensor([[0, 1, IGNORE_INDEX], [2, IGNORE_INDEX, IGNORE_INDEX]])
        total, count = masked_next_token_nll(logits, labels)
        self.assertEqual(count, 3)
        self.assertAlmostEqual(total.item(), 3 * math.log(7), places=5)

    def test_stable_scalar_reference(self):
        logits = torch.tensor([[[1000., 999., -1000.], [-300., 1., 400.]]],
                              dtype=torch.float64)
        labels = torch.tensor([[0, 2]])
        nll, count = masked_next_token_nll(logits, labels)
        vals = logits.tolist()[0]
        expected = sum(
            math.log(sum(math.exp(y-max(row)) for y in row)) + max(row) - row[t]
            for row, t in zip(vals, labels.tolist()[0])
        )
        self.assertEqual(count, 2)
        self.assertAlmostEqual(nll.item(), expected, places=12)

    def test_ignored_logits_and_gradient(self):
        x = torch.tensor([[[3., 1., 2.], [8., 9., 10.]]], requires_grad=True)
        y = torch.tensor([[1, IGNORE_INDEX]])
        nll, count = masked_next_token_nll(x, y)
        nll.backward()
        self.assertEqual(count, 1)
        self.assertTrue(torch.equal(x.grad[0, 1], torch.zeros(3)))
        expected = x.detach()[0, 0].softmax(-1) - torch.tensor([0., 1., 0.])
        torch.testing.assert_close(x.grad[0, 0], expected)

    def test_change_ignored_row(self):
        y = torch.tensor([[0, IGNORE_INDEX]])
        x = torch.tensor([[[2., 3.], [10., -2.]]])
        xx = x.clone()
        xx[:, 1] = torch.tensor([-70., 50.])
        a, _ = masked_next_token_nll(x, y)
        b, _ = masked_next_token_nll(xx, y)
        self.assertTrue(torch.equal(a, b))

    def test_low_precision_loss_promoted(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                x = torch.zeros(1, 1, 7, dtype=dtype, requires_grad=True)
                loss, count = masked_next_token_nll(x, torch.tensor([[2]]))
                self.assertEqual(loss.dtype, torch.float32)
                self.assertEqual(count, 1)
                loss.backward()
                self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_all_ignored_rejected(self):
        with self.assertRaisesRegex(ValueError, "valid target"):
            masked_next_token_nll(torch.zeros(1, 1, 5), torch.tensor([[IGNORE_INDEX]]))

    def test_bad_target_id_rejected(self):
        for invalid in (-1, 5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                masked_next_token_nll(torch.zeros(1, 1, 5), torch.tensor([[invalid]]))

    def test_nonfinite_logits_rejected_even_on_ignored_position(self):
        x = torch.zeros(1, 2, 5)
        x[0, 1, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            masked_next_token_nll(x, torch.tensor([[0, IGNORE_INDEX]]))

    def test_shapes_rejected(self):
        with self.assertRaises(ValueError):
            masked_next_token_nll(torch.zeros(2, 5), torch.zeros(2, dtype=torch.long))

    def test_dtypes_rejected(self):
        x = torch.zeros(1, 1, 5)
        with self.assertRaises(TypeError):
            masked_next_token_nll(x, torch.zeros(1, 1))
        with self.assertRaises(TypeError):
            masked_next_token_nll(x.long(), torch.zeros(1, 1, dtype=torch.long))


class EvaluationTests(unittest.TestCase):
    def test_uniform_metrics(self):
        m = make_model()
        with torch.no_grad():
            m.lm_head_weight.zero_()
        stats = evaluate_classical(m, [batch([0, 5], []), batch([1, 2, 3])])
        self.assertEqual(stats["target_tokens"], 8)
        self.assertAlmostEqual(stats["mean_nll"], math.log(V), places=5)
        self.assertAlmostEqual(stats["nll_sum"], 8 * math.log(V), places=4)
        self.assertAlmostEqual(stats["perplexity"] / V, 1, places=5)
        self.assertEqual(stats["top1_accuracy"], 1/8)

    def test_target_weighting(self):
        m = make_model()
        batches = [batch([4]), batch([8, 7, 6, 5], [9, 2])]
        with torch.no_grad():
            m.lm_head_weight.mul_(30)
            sums = [F.cross_entropy(m(b.input_ids)[b.valid_mask], b.labels[b.valid_mask],
                                    reduction="sum").item() for b in batches]
        counts = [b.valid_mask.sum().item() for b in batches]
        expected = sum(sums)/sum(counts)
        wrong = sum(s/c for s, c in zip(sums, counts))/len(sums)
        got = evaluate_classical(m, batches)["mean_nll"]
        self.assertAlmostEqual(got, expected, places=5)
        self.assertGreater(abs(got-wrong), 1e-4)

    def test_mixed_padding_equals_single_rows(self):
        m = make_model()
        docs = [[], [1, 2, 3, 4], [4, 2]]
        a = evaluate_classical(m, [batch(*docs)])
        b = evaluate_classical(m, [batch(d) for d in docs])
        self.assertEqual(a["target_tokens"], b["target_tokens"])
        self.assertAlmostEqual(a["mean_nll"], b["mean_nll"], places=5)
        self.assertEqual(a["top1_accuracy"], b["top1_accuracy"])

    def test_preserves_modes_weights_and_existing_gradients(self):
        m = make_model()
        m.train()
        m.blocks[0].ffn.eval()
        prior_modes = modes(m)
        p = m.lm_head_weight
        p.grad = torch.ones_like(p)
        grad_ref = p.grad
        before = [x.detach().clone() for x in m.parameters()]
        evaluate_classical(m, [batch([1, 3])])
        self.assertEqual(modes(m), prior_modes)
        self.assertIs(p.grad, grad_ref)
        self.assertTrue(torch.equal(p.grad, torch.ones_like(p)))
        self.assertTrue(all(torch.equal(a, b) for a,b in zip(m.parameters(), before)))
        self.assertTrue(all(x.grad is None for x in m.parameters() if x is not p))

    def test_empty_batches_rejected(self):
        m = make_model()
        with self.assertRaisesRegex(ValueError, "valid target"):
            evaluate_classical(m, [])

    def test_vocabulary_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            evaluate_classical(make_model(), [batch([1], vocab_size=V+1)])

    def test_context_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_context"):
            evaluate_classical(make_model(max_context=2), [batch([1, 2])])

    def test_invalid_padding_rejected(self):
        m = make_model()
        b = batch([1, 2], [3])
        labels = b.labels.clone()
        labels[~b.valid_mask] = 6
        with self.assertRaisesRegex(ValueError, "padding"):
            evaluate_classical(m, [replace(b, labels=labels)])

    def test_invalid_target_pad_rejected(self):
        b = batch([1])
        labels = b.labels.clone()
        labels[0,0] = PAD
        with self.assertRaisesRegex(ValueError, "PAD"):
            evaluate_classical(make_model(), [replace(b, labels=labels)])

    def test_bad_model_pad_contract_rejected(self):
        with self.assertRaisesRegex(ValueError, "pad_id"):
            evaluate_classical(make_model(pad_id=1), [batch([2])])

    def test_mode_restored_after_eval_failure(self):
        m = make_model()
        m.eval()
        m.blocks[0].ffn.train()
        prior = modes(m)
        with self.assertRaises(TypeError):
            evaluate_classical(m, [None])
        self.assertEqual(modes(m), prior)


class TrainingTests(unittest.TestCase):
    def test_real_training_decreases_loss(self):
        m = make_model()
        samples = [batch([4, 3, 2, 1], [4, 3, 2, 1], [4, 5, 6])]
        opt = adam(m)
        initial = evaluate_classical(m, samples)["mean_nll"]
        before = [p.detach().clone() for p in m.parameters()]
        for _ in range(24):
            train_classical_epoch(m, samples, opt)
        final = evaluate_classical(m, samples)["mean_nll"]
        self.assertLess(final, initial - 1.)
        self.assertTrue(any(not torch.equal(a, b) for a,b in zip(m.parameters(), before)))

    def test_step_and_target_count_and_stats(self):
        m = make_model()
        opt = adam(m)
        result = train_classical_epoch(m, [batch([1,2], []), batch([4,5,6])], opt)
        self.assertEqual(result["optimizer_steps"], 2)
        self.assertEqual(result["target_tokens"], 8)
        self.assertAlmostEqual(result["nll_sum"]/8, result["mean_nll"], places=6)
        self.assertGreater(result["gradient_norm_max"], 0)
        self.assertGreaterEqual(result["gradient_norm_max"], result["gradient_norm_mean"])
        self.assertIn(result["clipped_steps"], (0, 1, 2))
        self.assertEqual(int(opt.state[m.lm_head_weight]["step"].item()), 2)

    def test_online_nll_not_unweighted_batch_average(self):
        m = make_model()
        data = [batch([]), batch([3,4,5,6], [1,2,3])]
        expected = evaluate_classical(m, data)["mean_nll"]
        opt = adam(m, 0.0)
        observed = train_classical_epoch(m, data, opt)["mean_nll"]
        self.assertAlmostEqual(expected, observed, places=6)

    def test_clip_norm_is_pre_clip(self):
        m = make_model()
        b = batch([4, 1], [8])
        loss = F.cross_entropy(m(b.input_ids)[b.valid_mask], b.labels[b.valid_mask])
        loss.backward()
        expected = math.sqrt(sum(float(p.grad.double().square().sum().item())
                                 for p in m.parameters()))
        result = train_classical_epoch(m, [b], adam(m, 0), gradient_clip=0.05)
        actual = math.sqrt(sum(float(p.grad.double().square().sum().item())
                               for p in m.parameters()))
        self.assertEqual(result["clipped_steps"], 1)
        self.assertAlmostEqual(result["gradient_norm_max"], expected, places=5)
        self.assertAlmostEqual(result["gradient_norm_mean"], expected, places=5)
        self.assertLessEqual(actual, 0.0500001)

    def test_none_clip_and_pad_embedding_grad(self):
        m = make_model()
        result = train_classical_epoch(m, [batch([1,2,3], [7])], adam(m, 0),
                                       gradient_clip=None)
        actual = math.sqrt(sum(float(p.grad.double().square().sum().item())
                               for p in m.parameters()))
        self.assertEqual(result["clipped_steps"], 0)
        self.assertAlmostEqual(result["gradient_norm_max"], actual, places=6)
        self.assertEqual(torch.count_nonzero(m.token_embedding.weight.grad[PAD]).item(), 0)

    def test_restore_mixed_modes(self):
        m = make_model()
        m.eval()
        m.blocks[0].ffn.train()
        prior = modes(m)
        train_classical_epoch(m, [batch([1])], adam(m))
        self.assertEqual(modes(m), prior)

    def test_empty_training_rejected(self):
        with self.assertRaisesRegex(ValueError, "valid target"):
            m = make_model()
            train_classical_epoch(m, [], adam(m))

    def test_optimizer_subset_rejected(self):
        m = make_model()
        opt = torch.optim.SGD([m.lm_head_weight], lr=1)
        with self.assertRaisesRegex(ValueError, "optimizer must cover"):
            train_classical_epoch(m, [batch([3])], opt)

    def test_optimizer_different_model_rejected(self):
        m = make_model()
        with self.assertRaisesRegex(ValueError, "optimizer must cover"):
            train_classical_epoch(m, [batch([1])], adam(make_model()))

    def test_optimizer_extra_parameter_rejected(self):
        m = make_model()
        other = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([*m.parameters(), other], lr=1)
        with self.assertRaisesRegex(ValueError, "optimizer must cover"):
            train_classical_epoch(m, [batch([1])], opt)

    def test_bad_optimizer_type(self):
        with self.assertRaisesRegex(TypeError, "optimizer"):
            train_classical_epoch(make_model(), [batch([1])], None)

    def test_invalid_clipping_values(self):
        m = make_model()
        opt = adam(m)
        for invalid in (True, 0.0, -1.0, float("nan"), float("inf"), "1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                train_classical_epoch(m, [batch([1])], opt, gradient_clip=invalid)

    def test_missing_gradient_detected_before_step(self):
        m = make_model()
        m.eval()
        opt = adam(m)
        # a head connected to the pass only; the other parameters do not enter the graph.
        def broken(ids, *, valid_mask=None):
            return m.lm_head_weight[:, 0].expand(*ids.shape, -1)
        with patch.object(m, "forward", broken):
            with self.assertRaisesRegex(ValueError, "missing or nonfinite"):
                train_classical_epoch(m, [batch([2, 1])], opt)
        self.assertFalse(m.training)
        self.assertEqual(len(opt.state), 0)
        self.assertTrue(all(p.grad is None for p in m.parameters()))

    def test_nonfinite_gradient_detected_before_step(self):
        m = make_model()
        opt = adam(m)
        handle = m.lm_head_weight.register_hook(lambda g: g * float("nan"))
        prior = [p.detach().clone() for p in m.parameters()]
        try:
            with self.assertRaisesRegex(ValueError, "missing or nonfinite"):
                train_classical_epoch(m, [batch([1])], opt)
        finally:
            handle.remove()
        self.assertEqual(len(opt.state), 0)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(m.parameters(), prior)))

    def test_nonfinite_optimizer_update_rejected(self):
        m = make_model()
        opt = adam(m)
        actual_step = opt.step

        def broken():
            actual_step()
            with torch.no_grad():
                m.lm_head_weight[0,0] = float("inf")
        with patch.object(opt, "step", broken):
            with self.assertRaisesRegex(ValueError, "nonfinite parameter"):
                train_classical_epoch(m, [batch([1])], opt)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertEqual(int(opt.state[m.lm_head_weight]["step"].item()), 1)


if __name__ == "__main__":
    unittest.main()
