"""CH33: the soundness of dropping the suffix with real causal attention."""
from pathlib import Path
from unittest import TestCase, mock

import torch

from arabic_llm.kv_cache import KVCache
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.speculative_cache import RollbackKVCache

ROOT = Path(__file__).resolve().parents[1]
ATOL, RTOL = 3e-5, 1e-5


def full_reference(model, x):
    b, t = x.shape
    with torch.inference_mode():
        return model(x, segment_ids=torch.zeros_like(x),
                     position_ids=torch.arange(t)[None, :].expand(b, t),
                     valid_mask=torch.ones_like(x, dtype=torch.bool))


class RollbackKVCacheTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_model_config(ROOT / "configs/model/tiny_frozen.json",
                                       tokenizer_path=ROOT / "artifacts/tokenizer_ch02.json")

    def setUp(self):
        self.model = PackedDecoderLM(self.config, seed=2033).eval()
        self.cache = RollbackKVCache(self.model)

    def ids(self, b, t, seed=33):
        return torch.randint(1, 128, (b, t),
                             generator=torch.Generator().manual_seed(seed))

    def test_rollback_prefix_and_branch(self):
        x = self.ids(2, 11)
        replacement = self.ids(2, 7, seed=202)
        self.cache.forward(x[:, :4])
        before = self.cache.layers
        self.cache.forward(x[:, 4:])
        self.cache.truncate(4)
        self.assertEqual(self.cache.length, 4)
        self.assertEqual(self.cache.batch_size, 2)
        self.assertEqual(self.cache.nbytes, 4096)
        for (k, v), (oldk, oldv) in zip(self.cache.layers, before):
            self.assertTrue(torch.equal(k, oldk))
            self.assertTrue(torch.equal(v, oldv))
        output = self.cache.forward(replacement)
        ref = full_reference(self.model, torch.cat((x[:, :4], replacement), dim=1))
        torch.testing.assert_close(output, ref[:, 4:], atol=ATOL, rtol=RTOL)

    def test_truncate_inside_chunk_and_continue(self):
        x = self.ids(2, 19)
        self.cache.forward(x[:, :7])
        self.cache.forward(x[:, 7:])
        old = self.cache.layers
        self.cache.truncate(10)
        for (k, v), (oldk, oldv) in zip(self.cache._layers, old):
            self.assertTrue(torch.equal(k, oldk[:, :, :10, :]))
            self.assertTrue(torch.equal(v, oldv[:, :, :10, :]))
            for t in (k, v):
                self.assertTrue(t.is_contiguous())
                self.assertEqual(t.untyped_storage().nbytes(), t.numel() * t.element_size())
        replacement = self.ids(2, 3, seed=100)
        restored = self.cache.forward(replacement)
        other = KVCache(self.model)
        other.forward(x[:, :10])
        torch.testing.assert_close(restored, other.forward(replacement), atol=ATOL, rtol=RTOL)

    def test_storage_does_not_retain_discarded_suffix(self):
        self.cache.forward(self.ids(1, 16))
        old = self.cache._layers
        self.cache.truncate(1)
        self.assertEqual(self.cache.nbytes, 512)
        for new, prior in zip(self.cache._layers, old):
            for a, b in zip(new, prior):
                self.assertNotEqual(a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr())
                self.assertEqual(a.untyped_storage().nbytes(), a.numel() * 4)

    def test_same_length_no_op(self):
        self.cache.forward(self.ids(1, 6))
        old = self.cache._layers
        self.cache.truncate(6)
        self.assertIs(self.cache._layers, old)

    def test_empty_and_zero_reset(self):
        self.cache.truncate(0)
        self.cache.forward(self.ids(2, 7))
        self.cache.truncate(0)
        self.assertEqual(self.cache.nbytes, 0)
        self.assertEqual(self.cache.length, 0)
        self.assertEqual(self.cache.layers, ())
        self.assertIsNone(self.cache.batch_size)
        self.cache.forward(self.ids(3, 2))
        self.assertEqual(self.cache.batch_size, 3)

    def test_bad_lengths_keep_state(self):
        self.cache.forward(self.ids(1, 6))
        old = self.cache._layers
        for n in (-1, 7, True, False, 2.0, None, "2"):
            with self.subTest(length=n), self.assertRaisesRegex(ValueError, "truncate"):
                self.cache.truncate(n)
            self.assertEqual(self.cache.length, 6)
            self.assertIs(self.cache._layers, old)

    def test_no_extension_of_empty_cache(self):
        with self.assertRaises(ValueError):
            self.cache.truncate(1)

    def test_stale_weights_rejected_nonempty_prefix(self):
        self.cache.forward(self.ids(1, 6))
        old = self.cache._layers
        with torch.no_grad():
            self.model.token_embedding.weight.add_(1e-4)
        for n in (2, 6):
            with self.subTest(length=n), self.assertRaisesRegex(ValueError, "changed"):
                self.cache.truncate(n)
            self.assertIs(self.cache._layers, old)
            self.assertEqual(self.cache.length, 6)
        # reset is allowed after the model changes, then a new prefix.
        self.cache.truncate(0)
        self.cache.forward(self.ids(1, 3))
        self.assertEqual(self.cache.length, 3)

    def test_revision_changes_during_truncate_not_committed(self):
        self.cache.forward(self.ids(1, 6))
        old = self.cache._layers
        with mock.patch.object(self.cache, "_model_revision",
                               side_effect=[self.cache._revision, object()]):
            with self.assertRaisesRegex(ValueError, "during truncate"):
                self.cache.truncate(3)
        self.assertIs(self.cache._layers, old)
        self.assertEqual(self.cache.length, 6)

    def test_clone_failure_does_not_commit(self):
        self.cache.forward(self.ids(1, 6))
        old = self.cache._layers
        saved_clone = torch.Tensor.clone
        count = 0

        def unstable_clone(t, **kw):
            nonlocal count
            count += 1
            if count == 3:
                raise RuntimeError("injected clone failure")
            return saved_clone(t, **kw)

        with mock.patch.object(torch.Tensor, "clone", unstable_clone):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.cache.truncate(3)
        self.assertIs(self.cache._layers, old)
        self.assertEqual(self.cache.length, 6)

    def test_context_recovered_after_rejection(self):
        length = self.config.context_length
        x = self.ids(1, length)
        self.cache.forward(x)
        self.cache.truncate(length - 3)
        branch = self.ids(1, 3, seed=77)
        out = self.cache.forward(branch)
        actual = full_reference(self.model, torch.cat((x[:, :-3], branch), dim=1))
        torch.testing.assert_close(out, actual[:, -3:], atol=ATOL, rtol=RTOL)
        self.assertEqual(self.cache.length, length)
        with self.assertRaisesRegex(ValueError, "context"):
            self.cache.forward(branch[:, :1])

    def test_other_cache_untouched(self):
        x = self.ids(1, 7)
        other = RollbackKVCache(self.model)
        other.forward(x)
        self.cache.forward(x)
        before = other.layers
        self.cache.truncate(3)
        self.assertEqual(other.length, 7)
        for now, prior in zip(other.layers, before):
            for a, b in zip(now, prior):
                self.assertTrue(torch.equal(a, b))
