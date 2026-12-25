"""CH05 training and evaluation tests; the measure is the token targets, not the padding size."""

from dataclasses import replace
import math
import unittest

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        raise unittest.SkipTest("PyTorch not installed; CH05 tests not executed") from exc
    raise

from arabic_llm.bigram import BigramLM
from arabic_llm.bigram_training import (
    evaluate_bigram,
    evaluate_unigram,
    train_bigram_epoch,
    unigram_log_probs,
)
from arabic_llm.tensor_batch import IGNORE_INDEX, collate_content_ids
from arabic_llm.tokenizer import ByteBPETokenizer


V = ByteBPETokenizer.BASE_VOCAB_SIZE
BOS = ByteBPETokenizer.BOS_ID
EOS = ByteBPETokenizer.EOS_ID


def batch(*docs, vocab_size=V):
    return collate_content_ids(docs, vocab_size=vocab_size, max_context=8)


class BigramEvaluationTests(unittest.TestCase):
    def test_zero_logits_uniform_loss_accuracy_and_perplexity(self):
        model = BigramLM(V)
        samples = [batch([0, 7], [], [8]), batch([1])]
        result = evaluate_bigram(model, samples)
        self.assertEqual(result["target_tokens"], 8)
        self.assertAlmostEqual(result["mean_nll"], math.log(V), places=5)
        self.assertAlmostEqual(result["perplexity"] / V, 1.0, places=5)
        # on a tie argmax picks the smallest ID, which is 0 once here.
        self.assertEqual(result["top1_accuracy"], 1 / 8)
        self.assertAlmostEqual(result["nll_sum"], 8 * math.log(V), places=4)

    def test_token_weighting_not_average_of_batch_means(self):
        model = BigramLM(V)
        with torch.no_grad():
            w = next(model.parameters())
            w[BOS, 4] = 5.0
            w[4, 4] = 1.0
        batches = [batch([4]), batch([7, 7, 7], [8, 8])]
        sums = [
            float(F.cross_entropy(
                model(b.input_ids)[b.valid_mask], b.labels[b.valid_mask], reduction="sum"
            ).item()) for b in batches
        ]
        counts = [int(b.valid_mask.sum().item()) for b in batches]
        expected = sum(sums) / sum(counts)
        wrong = sum(s / c for s, c in zip(sums, counts)) / 2
        result = evaluate_bigram(model, batches)
        self.assertAlmostEqual(result["mean_nll"], expected, places=5)
        self.assertGreater(abs(result["mean_nll"] - wrong), 0.1)

    def test_evaluation_preserves_parameters_gradients_and_mode(self):
        model = BigramLM(V)
        param = next(model.parameters())
        param.grad = torch.ones_like(param)
        previous = param.detach().clone()
        original_grad = param.grad.clone()
        for training in (True, False):
            model.train(training)
            evaluate_bigram(model, [batch([3])])
            self.assertEqual(model.training, training)
            self.assertTrue(torch.equal(param, previous))
            self.assertTrue(torch.equal(param.grad, original_grad))

    def test_invalid_batch_rejected_and_mode_restored(self):
        model = BigramLM(V).train()
        b = batch([7], [4, 8])
        bad = replace(b, labels=b.labels.clone())
        bad.labels[0, 2] = 5  # a PAD position; it must carry IGNORE_INDEX
        with self.assertRaises(ValueError):
            evaluate_bigram(model, [bad])
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            evaluate_bigram(model, [batch([1], vocab_size=V + 1)])
        with self.assertRaises(ValueError):
            evaluate_bigram(model, [])

    def test_nonfinite_loss_rejected(self):
        model = BigramLM(V)
        with torch.no_grad():
            next(model.parameters())[BOS, 0] = float("nan")
        with self.assertRaises(ValueError):
            evaluate_bigram(model, [batch([1])])


class UnigramTests(unittest.TestCase):
    def test_laplace_from_train_counts_only_full_vocabulary(self):
        training = [batch([4, 4], [7]), batch([])]
        logs = unigram_log_probs(training, V)
        self.assertEqual(logs.shape, (V,))
        self.assertEqual(logs.dtype, torch.float64)
        probs = logs.exp()
        # 2 targets of ID 4, one target of 7, and 3 EOS targets = 6 targets.
        denominator = 6 + V
        self.assertAlmostEqual(probs[4].item(), 3 / denominator, places=14)
        self.assertAlmostEqual(probs[7].item(), 2 / denominator, places=14)
        self.assertAlmostEqual(probs[EOS].item(), 4 / denominator, places=14)
        self.assertAlmostEqual(probs[BOS].item(), 1 / denominator, places=14)
        self.assertAlmostEqual(probs[ByteBPETokenizer.PAD_ID].item(), 1 / denominator, places=14)
        self.assertAlmostEqual(probs.sum().item(), 1.0, places=14)

    def test_unigram_validation_metrics_and_no_update(self):
        logs = unigram_log_probs([batch([5, 5, 5], [])], V, alpha=0.5)
        frozen = logs.clone()
        evaluation = [batch([5]), batch([9, 9, 9], [])]
        # 7 targets = 1 of ID 5, 3 of ID 9 and 3 EOS.
        expected = float(-logs[5] - 3 * logs[9] - 3 * logs[EOS])
        result = evaluate_unigram(logs, evaluation)
        self.assertEqual(result["target_tokens"], 7)
        self.assertAlmostEqual(result["nll_sum"], expected, places=12)
        self.assertAlmostEqual(result["mean_nll"], expected / 7, places=12)
        self.assertAlmostEqual(result["perplexity"], math.exp(expected / 7), places=10)
        self.assertEqual(result["top1_accuracy"], 1 / 7)
        self.assertTrue(torch.equal(logs, frozen))

    def test_unigram_rejects_empty_or_incompatible_inputs(self):
        for alpha in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    unigram_log_probs([batch([1])], V, alpha)
        with self.assertRaises(ValueError):
            unigram_log_probs([], V)
        with self.assertRaises(ValueError):
            unigram_log_probs([batch([1])], V + 1)
        logs = unigram_log_probs([batch([3])], V)
        with self.assertRaises(ValueError):
            evaluate_unigram(logs, [])
        with self.assertRaises(ValueError):
            evaluate_unigram(logs + 1.0, [batch([2])])
        with self.assertRaises(ValueError):
            evaluate_unigram(logs[:-1], [batch([1])])


class BigramTrainingTests(unittest.TestCase):
    def test_one_sgd_step_matches_independent_masked_reference(self):
        model = BigramLM(V)
        ref = BigramLM(V)
        sample = batch([4, 4, 7], [])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.75)
        ref_opt = torch.optim.SGD(ref.parameters(), lr=0.75)
        # we run an independent reference by extracting the valid positions before CrossEntropy.
        ref_loss = F.cross_entropy(
            ref(sample.input_ids)[sample.valid_mask], sample.labels[sample.valid_mask]
        )
        ref_opt.zero_grad()
        ref_loss.backward()
        ref_opt.step()
        model.eval()
        result = train_bigram_epoch(model, [sample], optimizer)
        self.assertFalse(model.training)
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertEqual(result["target_tokens"], 5)
        self.assertAlmostEqual(result["mean_nll"], ref_loss.item(), places=5)
        torch.testing.assert_close(
            next(model.parameters()), next(ref.parameters()), rtol=1e-6, atol=1e-8,
        )

    def test_training_reduces_fixed_dataset_nll_and_reports_count(self):
        model = BigramLM(V)
        training = [batch([6, 7, 6, 7], [6, 7]), batch([6, 7])]
        optimizer = torch.optim.SGD(model.parameters(), lr=2.0)
        before = evaluate_bigram(model, training)["mean_nll"]
        result = train_bigram_epoch(model, training, optimizer, gradient_clip=1.0)
        after = evaluate_bigram(model, training)["mean_nll"]
        self.assertEqual(result["optimizer_steps"], 2)
        self.assertEqual(result["target_tokens"], 11)
        self.assertLess(after, before)
        self.assertLess(after, result["mean_nll"])

    def test_training_rejects_invalid_clip_empty_or_wrong_optimizer(self):
        model = BigramLM(V)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for clip in (0, -1, float("inf"), True):
            with self.subTest(clip=clip):
                with self.assertRaises(ValueError):
                    train_bigram_epoch(model, [batch([1])], optimizer, gradient_clip=clip)
        with self.assertRaises(ValueError):
            train_bigram_epoch(model, [], optimizer)
        other = BigramLM(V)
        with self.assertRaises(ValueError):
            train_bigram_epoch(model, [batch([1])],
                               torch.optim.SGD(other.parameters(), lr=0.1))

    def test_nonfinite_gradient_rejected_before_step(self):
        model = BigramLM(V).eval()
        param = next(model.parameters())
        before = param.detach().clone()
        handle = param.register_hook(lambda grad: torch.full_like(grad, float("nan")))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        try:
            with self.assertRaisesRegex(ValueError, "nonfinite gradient"):
                train_bigram_epoch(model, [batch([4])], optimizer)
        finally:
            handle.remove()
        self.assertTrue(torch.equal(param, before))
        self.assertFalse(model.training)
        self.assertIsNone(param.grad)


if __name__ == "__main__":
    unittest.main()
