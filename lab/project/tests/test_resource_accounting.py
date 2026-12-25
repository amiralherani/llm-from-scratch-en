"""CH23: tests of the denominators, padding and tensor sizes."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import torch

from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.packed_data import chunk_content_ids, pack_segments, collate_packed_rows
from arabic_llm.resource_accounting import (
    WindowCost, window_cost, measured_rates, logical_training_tensor_bytes,
)


def synthetic_batch(split="train"):
    s = []
    for name, ids in (("short", [65]), ("long", [65, 66, 67])):
        s.extend(chunk_content_ids(name, ids, vocab_size=768, chunk_length=8, split=split))
    return collate_packed_rows(pack_segments(s, context_length=8, pack=False),
                               vocab_size=768, max_context=8, split=split)


def result(attempt=1, update=1, micro=2, processed=2, target=10, skip=False):
    return SimpleNamespace(attempt=attempt, update=update, micro_batches=micro,
                           processed_micro_batches=processed, target_count=target, skipped=skip)


class WindowCostTests(TestCase):
    def test_targets_and_padding(self):
        b = synthetic_batch()
        self.assertEqual(tuple(b.input_ids.shape), (2, 4))
        cost = window_cost([b])
        self.assertEqual(cost, WindowCost(1, 6, 8))
        self.assertEqual(cost.padding_slots, 2)

    def test_multiple_micro_batches(self):
        b = synthetic_batch()
        self.assertEqual(window_cost([b, b]), WindowCost(2, 12, 16))

    def test_reject_empty_or_other_splits(self):
        for batches in ([], [synthetic_batch("val")], [synthetic_batch("test")]):
            with self.assertRaises(ValueError):
                window_cost(batches)

    def test_reject_modified_batch(self):
        b = synthetic_batch()
        with self.assertRaises(ValueError):
            window_cost([replace(b, valid_mask=torch.ones_like(b.valid_mask))])

    def test_window_counts_validity(self):
        for counts in ((0, 1, 1), (1, 0, 1), (1, 2, 1), (2, 1, 4),
                       (True, 1, 1), (1, 1.0, 1)):
            with self.assertRaises(ValueError):
                WindowCost(*counts)


class ThroughputTests(TestCase):
    def test_weighted_by_total_time_and_targets(self):
        c = [WindowCost(2, 10, 12), WindowCost(1, 4, 4)]
        r = [result(), result(2, 2, micro=1, processed=1, target=4)]
        measures = measured_rates(c, r, 2.)
        self.assertEqual(measures["successful_updates"], 2)
        self.assertEqual(measures["micro_batches"], 3)
        self.assertEqual(measures["target_tokens"], 14)
        self.assertEqual(measures["padded_slots"], 16)
        self.assertEqual(measures["padding_slots"], 2)
        self.assertEqual(measures["target_fraction_of_slots"], 14 / 16)
        self.assertEqual(measures["target_tokens_per_second"], 7)
        self.assertEqual(measures["padded_slots_per_second"], 8)
        self.assertEqual(measures["updates_per_second"], 1)

    def test_reject_failed_or_partial_window(self):
        for record in (result(skip=True), result(update=None), result(processed=1),
                       result(target=11), result(update=2), result(update=True)):
            with self.assertRaises(ValueError):
                measured_rates([WindowCost(2, 10, 12)], [record], 1.)

    def test_fail_noncontiguous_windows(self):
        with self.assertRaises(ValueError):
            measured_rates([WindowCost(2, 10, 12)] * 2,
                           [result(), result(3, 2)], 1.)

    def test_reject_invalid_elapsed_or_lengths(self):
        for elapsed in (0, -1., True, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                measured_rates([WindowCost(2, 10, 12)], [result()], elapsed)
        for c, r in (([], []), ([], [result()]), ([WindowCost(2, 10, 12)], [])):
            with self.assertRaises(ValueError):
                measured_rates(c, r, 1.)


class TensorPayloadTests(TestCase):
    def model(self):
        m = torch.nn.Module()
        m.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 3)))
        m.register_parameter("alias", m.weight)  # tied weight must count once.
        m.register_buffer("buffer", torch.ones(4, dtype=torch.int16))
        opt = ReferenceAdamW(m.parameters())
        return m, opt

    def test_initial_state_no_grad_or_adam(self):
        model, opt = self.model()
        info = logical_training_tensor_bytes(model, opt)
        self.assertEqual(info["parameter_elements"], 6)
        self.assertEqual(info["parameter_tensors"], 1)
        self.assertEqual(info["weights_bytes"], 24)
        self.assertEqual(info["gradients_bytes"], 0)
        self.assertEqual(info["adam_first_moment_bytes"], 0)
        self.assertEqual(info["adam_second_moment_bytes"], 0)
        self.assertEqual(info["model_buffer_logical_bytes"], 8)
        self.assertEqual(info["all_counted_tensor_bytes"], 32)

    def test_after_real_update(self):
        model, opt = self.model()
        model.weight.sum().backward()
        opt.step()
        info = logical_training_tensor_bytes(model, opt)
        for key in ("weights_bytes", "gradients_bytes", "adam_first_moment_bytes",
                    "adam_second_moment_bytes"):
            self.assertEqual(info[key], 24)
        self.assertEqual(info["weight_gradient_adam_total_bytes"], 96)
        self.assertEqual(info["all_counted_tensor_bytes"], 104)
        self.assertEqual(info["adam_state_parameter_count"], 1)

    def test_reject_foreign_optimizer(self):
        model, _ = self.model()
        _, another_optimizer = self.model()
        with self.assertRaises(ValueError):
            logical_training_tensor_bytes(model, another_optimizer)

    def test_reject_aliasing_moment(self):
        model, opt = self.model()
        model.weight.sum().backward()
        opt.step()
        opt.state[model.weight]["exp_avg_sq"] = opt.state[model.weight]["exp_avg"]
        with self.assertRaises(ValueError):
            logical_training_tensor_bytes(model, opt)
