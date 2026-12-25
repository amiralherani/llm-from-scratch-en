"""CH05 tests for the Bigram model, the stable loss and generation."""
import math
import unittest

import torch
from torch import nn

from arabic_llm.bigram import BigramLM, next_token_nll, generate_ids
from arabic_llm.tensor_batch import collate_content_ids, IGNORE_INDEX


class BigramTests(unittest.TestCase):
    def test_weight_is_registered_and_initialized_without_rng(self):
        before = torch.get_rng_state().clone()
        model = BigramLM(4)
        self.assertEqual(tuple(model.weight.shape), (4, 4))
        self.assertIsInstance(model.weight, nn.Parameter)
        self.assertEqual(list(model.parameters()), [model.weight])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 16)
        self.assertTrue(torch.equal(model.weight, torch.zeros(4, 4)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_forward_selects_rows_and_is_local(self):
        model = BigramLM(4)
        with torch.no_grad():
            model.weight.copy_(torch.arange(16, dtype=torch.float32).reshape(4, 4))
        a = torch.tensor([[1, 2, 3], [2, 1, 0]])
        b = torch.tensor([[0, 2, 1], [3, 1, 3]])
        actual = model(a)
        self.assertEqual(tuple(actual.shape), (2, 3, 4))
        torch.testing.assert_close(actual, model.weight[a], atol=0, rtol=0)
        # changing the past and the future does not change the output for the same input.
        torch.testing.assert_close(actual[:, 1], model(b)[:, 1], atol=0, rtol=0)
        self.assertTrue(torch.equal(actual[0, 0], torch.tensor([4., 5., 6., 7.])))

    def test_uniform_loss_and_token_count(self):
        v = 768
        model = BigramLM(v)
        batch = collate_content_ids([[10, 20, 30], [30]], vocab_size=v, max_context=4)
        total, count = next_token_nll(model(batch.input_ids), batch.labels)
        self.assertEqual(count, 6)
        self.assertAlmostEqual(float(total.item()) / count, math.log(v), places=5)

    def test_masked_gradient_on_logits_and_weight(self):
        model = BigramLM(4).double()
        ids = torch.tensor([[0, 1, 1, 3]])
        labels = torch.tensor([[2, 3, IGNORE_INDEX, IGNORE_INDEX]])
        logits = model(ids)
        logits.retain_grad()
        total, count = next_token_nll(logits, labels)
        self.assertEqual(count, 2)
        total.backward()
        expected = torch.tensor(
            [[[.25,.25,-.75,.25],[.25,.25,.25,-.75],[0,0,0,0],[0,0,0,0]]],
            dtype=torch.float64)
        torch.testing.assert_close(logits.grad, expected, rtol=0, atol=0)
        weight_grad = torch.zeros((4,4), dtype=torch.float64)
        weight_grad[0] = expected[0,0]
        weight_grad[1] = expected[0,1]
        torch.testing.assert_close(model.weight.grad, weight_grad, rtol=0, atol=0)

    def test_manual_logsumexp_reference(self):
        logits = torch.tensor([[[2.,0.,-1.],[4.,1.,2.],[1.,1.,1.]]],
                              dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([[1, 0, IGNORE_INDEX]])
        total, count = next_token_nll(logits, labels)
        expected = torch.logsumexp(logits[0,0], 0)-logits[0,0,1]
        expected += torch.logsumexp(logits[0,1], 0)-logits[0,1,0]
        torch.testing.assert_close(total, expected, rtol=1e-15, atol=1e-15)
        self.assertEqual(count, 2)

    def test_extreme_finite_logits_and_low_precision(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                logits = torch.tensor([[[10000., -10000.],[-10000.,10000.]]],
                                      dtype=dtype, requires_grad=True)
                total, count = next_token_nll(logits, torch.tensor([[1,1]]))
                self.assertEqual(count, 2)
                self.assertTrue(torch.isfinite(total).item())
                self.assertEqual(total.dtype, torch.float64 if dtype == torch.float64 else torch.float32)
                self.assertEqual(total.item(), float(logits[0,0,0])-float(logits[0,0,1]))
                total.backward()
                self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_optimizer_can_learn_transition(self):
        model = BigramLM(4)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        ids = torch.tensor([[1,1,1,1]])
        labels = torch.tensor([[2,2,2,2]])
        initial = next_token_nll(model(ids), labels)[0].item()
        for _ in range(10):
            optimizer.zero_grad(set_to_none=True)
            total, count = next_token_nll(model(ids), labels)
            (total / count).backward()
            optimizer.step()
        final = next_token_nll(model(ids), labels)[0].item()
        self.assertLess(final, initial * .2)
        self.assertEqual(int(model.weight[1].argmax().item()), 2)
        self.assertTrue(torch.equal(model.weight[0], torch.zeros(4)))

    def test_invalid_model_ids(self):
        for v in (0, -1, True, 2.0):
            with self.subTest(v=v), self.assertRaises(ValueError):
                BigramLM(v)
        model = BigramLM(4)
        for ids in ([1], torch.tensor([[1.0]]), torch.tensor([[1]], dtype=torch.int32)):
            with self.subTest(ids=ids), self.assertRaises(TypeError):
                model(ids)
        for ids in (torch.tensor([1]), torch.empty((0, 3), dtype=torch.long),
                    torch.tensor([[4]]), torch.tensor([[-1]]),
                    torch.zeros(1,1,1,dtype=torch.long),
                    torch.empty((1,1), device="meta", dtype=torch.long),
                    torch.sparse_coo_tensor([[0],[0]],[1],(1,1),dtype=torch.long)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                model(ids)

    def test_invalid_loss_values_shapes_and_dtypes(self):
        logits = torch.zeros(1, 2, 4)
        labels = torch.tensor([[0, 3]])
        for bad in (torch.ones(1,2,4, dtype=torch.long), float(2)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                next_token_nll(bad, labels)
        with self.assertRaises(TypeError):
            next_token_nll(logits, labels.float())
        for bad in (torch.zeros(2,4), torch.empty(1,2,0),
                    torch.full((1,2,4), float("nan")),
                    torch.full((1,2,4), float("inf")),
                    torch.empty(1,2,4,device="meta")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_token_nll(bad, labels)
        for bad in (torch.tensor([[0,4]]), torch.tensor([[0,-1]]),
                    torch.full((1,2), IGNORE_INDEX, dtype=torch.long),
                    torch.tensor([0,1]), torch.tensor([[0]])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_token_nll(logits, bad)


class GenerationTests(unittest.TestCase):
    def test_steps_depend_on_last_id_and_eos_stop(self):
        model = BigramLM(5)
        with torch.no_grad():
            model.weight.fill_(-100)
            model.weight[0,1] = 100
            model.weight[1,2] = 100
            model.weight[2,4] = 100
        prompt = [3,0]
        result = generate_ids(model, prompt, max_new_tokens=10, eos_id=4)
        self.assertEqual(result, [3,0,1,2,4])
        self.assertEqual(prompt, [3,0])
        self.assertEqual(generate_ids(model, [4], max_new_tokens=10,eos_id=4), [4])
        self.assertEqual(generate_ids(model, [0], max_new_tokens=0), [0])

    def test_generation_repeated_seed_and_no_global_rng_or_state_change(self):
        model = BigramLM(7)
        before = torch.get_rng_state().clone()
        w = model.weight.detach().clone()
        result = generate_ids(model, [4], max_new_tokens=20,seed=33,forbidden_ids=(0,4))
        repeated = generate_ids(model, [4], max_new_tokens=20,seed=33,forbidden_ids=(0,4))
        self.assertEqual(result,repeated)
        self.assertEqual(len(result),21)
        self.assertFalse(set(result[1:]) & {0,4})
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(w, model.weight))
        self.assertIsNone(model.weight.grad)

    def test_forbidden_tokens_and_tiny_temperature(self):
        model = BigramLM(4).double()
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[3000.,3.,2.,-4.]] * 4,dtype=torch.float64))
        before = model.weight.detach().clone()
        ids = generate_ids(model, [0], max_new_tokens=4,temperature=1e-300,
                           forbidden_ids=(0,))
        self.assertEqual(ids,[0,1,1,1,1])
        self.assertTrue(torch.equal(model.weight,before))

    def test_invalid_generation_input(self):
        model = BigramLM(4)
        for prompt in ([],[-1],[4],[True]):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                generate_ids(model,prompt,max_new_tokens=1)
        for kwargs in (dict(max_new_tokens=-1),dict(max_new_tokens=True),
                       dict(seed=-1),dict(seed=True),dict(seed=2**63),
                       dict(temperature=0),dict(temperature=-1),dict(temperature=float("nan")),
                       dict(temperature=float("inf")),dict(temperature=10**999),
                       dict(forbidden_ids=(0,1,2,3)),dict(forbidden_ids=(4,)),
                       dict(eos_id=4),dict(eos_id=True),dict(eos_id=1,forbidden_ids=(1,))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_ids(model,[0],**({"max_new_tokens":1} | kwargs))
        with self.assertRaises(TypeError):
            generate_ids(model,[0],max_new_tokens=1,temperature=True)
        with self.assertRaises(TypeError):
            generate_ids(model,"a",max_new_tokens=1)
        with torch.no_grad():
            model.weight[0,0] = float("nan")
        with self.assertRaises(ValueError):
            generate_ids(model,[0],max_new_tokens=1)


if __name__ == "__main__":
    unittest.main()
