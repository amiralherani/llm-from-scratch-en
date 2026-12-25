import dataclasses
import random
import unittest
from collections import Counter

import torch

from arabic_llm.corpus import Document
from arabic_llm.data_contract import FrozenData, load_frozen_data
from arabic_llm.packed_data import (
    PAD, BOS, EOS, PackedBatch, PackedDataset, PackedRow, Segment,
    SlotBatchSampler, build_packed_dataset, chunk_content_ids,
    collate_packed_rows, make_packed_loader, pack_segments, validate_packed_batch,
)

V = 259


def chunk(doc, ids, c=4, split=None):
    return chunk_content_ids(doc, ids, vocab_size=V, chunk_length=c, split=split)


def dataset(records, context=8, chunk_length=None, pack=True, split=None):
    chunk_length = context if chunk_length is None else chunk_length
    segments = tuple(s for name, ids in records for s in chunk(name, ids, chunk_length, split))
    return PackedDataset(pack_segments(segments, context_length=context, pack=pack),
                         V, context, split, chunk_length)


class SegmentTests(unittest.TestCase):
    def test_shift_before_cut(self):
        segs = chunk('a', [9, 10, 11, 12, 13], 3)
        self.assertEqual([s.offset for s in segs], [0, 3])
        self.assertEqual([s.input_ids for s in segs], [(BOS, 9, 10), (11, 12, 13)])
        self.assertEqual([s.labels for s in segs], [(9, 10, 11), (12, 13, EOS)])
        self.assertEqual([s.doc_target_count for s in segs], [6, 6])
        self.assertEqual([s.is_final for s in segs], [False, True])

    def test_tail_shorter_than_limit(self):
        segs = chunk('a', [1, 2, 3, 4], 2)
        self.assertEqual([s.length for s in segs], [2, 2, 1])
        self.assertEqual(segs[-1].input_ids, (4,))
        self.assertEqual(segs[-1].labels, (EOS,))

    def test_context_one(self):
        segs = chunk('a', [7, 8], 1)
        self.assertEqual([s.input_ids for s in segs], [(BOS,), (7,), (8,)])
        self.assertEqual([s.labels for s in segs], [(7,), (8,), (EOS,)])

    def test_empty_content_supervises_eos(self):
        s, = chunk('a', [], 1)
        self.assertEqual(s.input_ids, (BOS,))
        self.assertEqual(s.labels, (EOS,))
        self.assertEqual(s.target_count, 1)
        self.assertTrue(s.is_final)

    def test_bad_chunk_length(self):
        for c in (0, -1, True, 2.0):
            with self.subTest(c=c), self.assertRaises(ValueError):
                chunk('a', [1], c)

    def test_bad_content_id(self):
        for token in (-1, V, True, 1.5, PAD, BOS, EOS):
            with self.subTest(token=token), self.assertRaises(ValueError):
                chunk('a', [token])

    def test_bad_vocab(self):
        with self.assertRaises(ValueError):
            chunk_content_ids('a', [1], vocab_size=258, chunk_length=4)

    def test_bad_doc_id(self):
        for name in ('', ' ', 3):
            with self.subTest(name=name), self.assertRaises(ValueError):
                chunk(name, [1])

    def test_invalid_offset_and_count(self):
        for offset, n in ((-1, 2), (True, 2), (0, 0), (2, 2)):
            with self.subTest(offset=offset, n=n), self.assertRaises(ValueError):
                Segment('a', offset, n, (BOS,), (EOS,))

    def test_initial_requires_bos(self):
        with self.assertRaisesRegex(ValueError, 'BOS'):
            Segment('a', 0, 1, (6,), (EOS,))

    def test_continuation_rejects_fake_bos(self):
        with self.assertRaisesRegex(ValueError, 'continuation'):
            Segment('a', 3, 4, (BOS,), (EOS,))

    def test_nonfinal_rejects_fake_eos(self):
        with self.assertRaisesRegex(ValueError, 'EOS'):
            Segment('a', 0, 4, (BOS,), (EOS,))

    def test_final_requires_eos(self):
        with self.assertRaisesRegex(ValueError, 'EOS'):
            Segment('a', 0, 1, (BOS,), (7,))

    def test_shift_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'shifted'):
            Segment('a', 0, 2, (BOS, 8), (7, EOS))

    def test_immutable_tuple(self):
        with self.assertRaises(TypeError):
            Segment('a', 0, 1, [BOS], (EOS,))
        s, = chunk('a', [1])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.offset = 1

    def test_invalid_split(self):
        with self.assertRaisesRegex(ValueError, 'split'):
            chunk('a', [1], split='unknown')


class PackingTests(unittest.TestCase):
    def setUp(self):
        self.segs = (*chunk('a', [1, 2, 3, 4]), *chunk('b', [8, 9]),
                     *chunk('c', [10, 11, 12]))

    def test_next_fit_preserves_order(self):
        rows = pack_segments(self.segs, context_length=4)
        self.assertEqual([r.length for r in rows], [4, 4, 4])
        self.assertEqual(tuple(s for row in rows for s in row.segments), self.segs)
        self.assertEqual([s.doc_id for s in rows[1].segments], ['a', 'b'])
        self.assertEqual([s.offset for s in rows[1].segments], [4, 0])

    def test_pack_disabled(self):
        rows = pack_segments(self.segs, context_length=4, pack=False)
        self.assertEqual([r.length for r in rows], [4, 1, 3, 4])
        self.assertTrue(all(len(r.segments) == 1 for r in rows))

    def test_context_overrun_rejected(self):
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            pack_segments(self.segs, context_length=3)

    def test_empty_segments_rejected(self):
        with self.assertRaises(ValueError):
            pack_segments([], context_length=4)

    def test_pack_flag_strict(self):
        with self.assertRaises(ValueError):
            pack_segments(self.segs, context_length=4, pack=1)

    def test_split_mixing_rejected_even_if_rows_differ(self):
        a, = chunk('a', [1, 2], split='train')
        b, = chunk('b', [3, 4], split='val')
        for flag in (True, False):
            with self.assertRaisesRegex(ValueError, 'split'):
                pack_segments([a, b], context_length=3, pack=flag)

    def test_row_split_mixing_rejected(self):
        a, = chunk('a', [1], split='train')
        b, = chunk('b', [2], split='val')
        with self.assertRaisesRegex(ValueError, 'split'):
            PackedRow((a, b))

    def test_duplicate_row_segment_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            PackedRow((self.segs[0], self.segs[0]))

    def test_dataset_full_coverage(self):
        ds = PackedDataset(pack_segments(self.segs, context_length=4), V, 4, None)
        self.assertEqual(ds.target_count, 12)
        self.assertEqual(ds.segment_count, 4)
        self.assertEqual(ds[1].length, 4)

    def test_dataset_missing_first_segment(self):
        with self.assertRaisesRegex(ValueError, 'initial'):
            PackedDataset((PackedRow((self.segs[1],)),), V, 4, None)

    def test_dataset_missing_tail(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            PackedDataset((PackedRow((self.segs[0],)),), V, 4, None)

    def test_dataset_wrong_chunk_shift(self):
        s1, s2 = self.segs[:2]
        s2 = dataclasses.replace(s2, input_ids=(18,))
        with self.assertRaisesRegex(ValueError, 'boundary'):
            PackedDataset((PackedRow((s1,)), PackedRow((s2,))), V, 4, None)

    def test_dataset_gap(self):
        s1, s2 = chunk('a', [1, 2], 2)
        s1 = dataclasses.replace(s1, doc_target_count=4)
        s2 = dataclasses.replace(s2, offset=3, doc_target_count=4)
        with self.assertRaisesRegex(ValueError, 'gap'):
            PackedDataset((PackedRow((s1,)), PackedRow((s2,))), V, 2, None)

    def test_dataset_repeat_doc(self):
        s, = chunk('a', [1])
        with self.assertRaises(ValueError):
            PackedDataset((PackedRow((s,)), PackedRow((s,))), V, 4, None)

    def test_dataset_bad_chunk_length(self):
        with self.assertRaisesRegex(ValueError, 'chunk_length'):
            PackedDataset((PackedRow((self.segs[0],)),), V, 4, None, 5)


class CollateTests(unittest.TestCase):
    def setUp(self):
        a, = chunk('a', [1, 2], split='train')
        b, = chunk('b', [3], split='train')
        c, = chunk('c', [4], split='train')
        self.rows = (PackedRow((a,b)), PackedRow((c,)))
        self.batch = collate_packed_rows(self.rows, vocab_size=V, max_context=8)

    def test_exact_ids_labels_and_padding(self):
        b = self.batch
        self.assertEqual(b.input_ids.tolist(), [[BOS, 1, 2, BOS, 3], [BOS, 4, PAD, PAD, PAD]])
        self.assertEqual(b.labels.tolist(), [[1, 2, EOS, 3, EOS], [4, EOS, -100, -100, -100]])
        self.assertEqual(b.lengths.tolist(), [5, 2])
        self.assertEqual(b.valid_mask.tolist(), [[True]*5, [True,True,False,False,False]])
        self.assertEqual(b.target_count, 7)

    def test_exact_segment_and_position_ids(self):
        self.assertEqual(self.batch.segment_ids.tolist(), [[0, 0, 0, 1, 1], [0, 0, -1, -1, -1]])
        self.assertEqual(self.batch.position_ids.tolist(), [[0, 1, 2, 0, 1], [0, 1, -1, -1, -1]])

    def test_split_inferred(self):
        self.assertEqual(self.batch.split, 'train')
        self.assertEqual(self.batch.rows, self.rows)

    def test_collator_split_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'split'):
            collate_packed_rows(self.rows, vocab_size=V, max_context=8, split='test')

    def test_collator_mix_rows(self):
        s, = chunk('z', [5], split='val')
        with self.assertRaisesRegex(ValueError, 'split'):
            collate_packed_rows((*self.rows, PackedRow((s,))), vocab_size=V, max_context=8)

    def test_collator_duplicate_ranges(self):
        with self.assertRaisesRegex(ValueError, 'overlapping or duplicate'):
            collate_packed_rows((self.rows[0], self.rows[0]), vocab_size=V, max_context=8)

    def test_context_overrun(self):
        with self.assertRaises(ValueError):
            collate_packed_rows(self.rows, vocab_size=V, max_context=4)
        with self.assertRaises(ValueError):
            validate_packed_batch(self.batch, max_context=4)

    def test_mutated_labels(self):
        y = self.batch.labels.clone(); y[0, 1] = 99
        with self.assertRaisesRegex(ValueError, 'labels'):
            validate_packed_batch(dataclasses.replace(self.batch, labels=y))

    def test_mutated_input_padding(self):
        x = self.batch.input_ids.clone(); x[1, 2] = 7
        with self.assertRaisesRegex(ValueError, 'input_ids'):
            validate_packed_batch(dataclasses.replace(self.batch, input_ids=x))

    def test_mutated_padding_label(self):
        y = self.batch.labels.clone(); y[1, 3] = EOS
        with self.assertRaisesRegex(ValueError, 'labels'):
            validate_packed_batch(dataclasses.replace(self.batch, labels=y))

    def test_mutated_valid_mask(self):
        m = self.batch.valid_mask.clone(); m[1, 3] = True
        with self.assertRaisesRegex(ValueError, 'valid_mask'):
            validate_packed_batch(dataclasses.replace(self.batch, valid_mask=m))

    def test_mutated_segment_ids(self):
        s = self.batch.segment_ids.clone(); s[0, 3:] = 0
        with self.assertRaisesRegex(ValueError, 'segment_ids'):
            validate_packed_batch(dataclasses.replace(self.batch, segment_ids=s))

    def test_mutated_positions(self):
        p = self.batch.position_ids.clone(); p[0, 3] = 3
        with self.assertRaisesRegex(ValueError, 'position_ids'):
            validate_packed_batch(dataclasses.replace(self.batch, position_ids=p))

    def test_wrong_lengths(self):
        lengths = torch.tensor([5, 3]);
        with self.assertRaisesRegex(ValueError, 'lengths'):
            validate_packed_batch(dataclasses.replace(self.batch, lengths=lengths))

    def test_wrong_type(self):
        with self.assertRaises(TypeError):
            validate_packed_batch(dataclasses.replace(self.batch, labels=self.batch.labels.float()))

    def test_wrong_shape(self):
        with self.assertRaises(ValueError):
            validate_packed_batch(dataclasses.replace(self.batch, position_ids=torch.zeros((2,4), dtype=torch.long)))

    def test_device_transfer_cpu(self):
        b = self.batch.to('cpu')
        self.assertEqual(b.rows, self.rows)
        validate_packed_batch(b)
        self.assertTrue(torch.equal(b.input_ids, self.batch.input_ids))


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.ds = dataset([('a', [1,2,3,4,5,6]), ('b', [7]), ('c', [8,9]),
                           ('d', [10,11,12,13]), ('e', [14]), ('f',[15])], pack=False)

    def test_slot_budget_accounts_for_padding(self):
        # the first two rows have lengths 7 and 2: a sum of 9 <= 10, but B*T=14 > 10.
        s = SlotBatchSampler(self.ds, max_slots=10, max_batch_size=8, shuffle=False)
        self.assertEqual(s.schedule[0], (0,))
        self.assertEqual(s.schedule[1], (1, 2))
        for indices in s:
            self.assertLessEqual(len(indices)*max(self.ds[i].length for i in indices), 10)

    def test_no_drop_or_duplicate(self):
        for epoch in (0,1,2):
            s = SlotBatchSampler(self.ds, max_slots=10, max_batch_size=2, epoch=epoch)
            self.assertEqual(sorted(i for b in s for i in b), list(range(len(self.ds))))
            self.assertTrue(all(len(b) <= 2 for b in s))
            self.assertEqual(len(s), len(list(s)))

    def test_repeatable_epoch(self):
        a = SlotBatchSampler(self.ds, max_slots=20, max_batch_size=3, seed=12, epoch=1)
        b = SlotBatchSampler(self.ds, max_slots=20, max_batch_size=3, seed=12, epoch=1)
        self.assertEqual(a.schedule, b.schedule)
        c = SlotBatchSampler(self.ds, max_slots=20, max_batch_size=3, seed=12, epoch=2)
        self.assertNotEqual(a.schedule, c.schedule)

    def test_reject_budget_too_small(self):
        with self.assertRaisesRegex(ValueError, 'no row can be dropped'):
            SlotBatchSampler(self.ds, max_slots=6, max_batch_size=4)

    def test_bad_parameters(self):
        defaults = dict(max_slots=20, max_batch_size=2)
        for k, v in [('max_slots', True), ('max_batch_size', 0), ('seed', True),
                     ('epoch', -1), ('shuffle', 0)]:
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                SlotBatchSampler(self.ds, **(defaults | {k: v}))

    def test_global_rng_unchanged(self):
        py_state = random.getstate()
        torch_state = torch.random.get_rng_state().clone()
        loader = make_packed_loader(self.ds, max_slots=10, max_batch_size=2, seed=8)
        self.assertEqual(sum(b.target_count for b in loader), self.ds.target_count)
        self.assertEqual(random.getstate(), py_state)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_state))

    def test_loader_tail_not_dropped(self):
        loader = make_packed_loader(self.ds, max_slots=12, max_batch_size=2, shuffle=False)
        batches = list(loader)
        self.assertEqual(sum(b.target_count for b in batches), self.ds.target_count)
        self.assertEqual(len(batches), len(loader))
        self.assertEqual([r for b in batches for r in b.rows], list(self.ds.rows))
        for b in batches:
            self.assertLessEqual(b.input_ids.numel(), 12)

    def test_bad_worker_count(self):
        with self.assertRaises(ValueError):
            make_packed_loader(self.ds, max_slots=12, max_batch_size=2, num_workers=-1)


class FrozenDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_frozen_data()

    def test_actual_target_accounting_all_splits(self):
        # a structural coverage review only; no loss or training on test.
        for name, expected in [('train',11522),('val',1452),('test',1467)]:
            with self.subTest(name=name):
                ds = build_packed_dataset(self.data, name, context_length=128, chunk_length=48)
                self.assertEqual(ds.target_count, expected)
                originals = {d.id: self.data.tokenizer.encode(d.text) for d in self.data.splits[name]}
                observed = {doc: [] for doc in originals}
                for row in ds.rows:
                    self.assertEqual(row.split, name)
                    self.assertLessEqual(row.length, 128)
                    for seg in row.segments:
                        x = [BOS, *originals[seg.doc_id]]
                        y = [*originals[seg.doc_id], EOS]
                        o = seg.offset
                        self.assertEqual(list(seg.input_ids), x[o:o+seg.length])
                        self.assertEqual(list(seg.labels), y[o:o+seg.length])
                        observed[seg.doc_id].extend(seg.labels)
                self.assertEqual(observed, {doc: [*ids,EOS] for doc,ids in originals.items()})

    def test_actual_pack_preserves_segments(self):
        kwargs = dict(context_length=128, chunk_length=64)
        a = build_packed_dataset(self.data, 'train', pack=False, **kwargs)
        b = build_packed_dataset(self.data, 'train', pack=True, **kwargs)
        self.assertEqual([s for r in a.rows for s in r.segments], [s for r in b.rows for s in r.segments])
        self.assertEqual(len(a), 232)
        self.assertEqual(len(b), 116)
        self.assertEqual(a.target_count, b.target_count)

    def test_default_chunk_is_context(self):
        ds = build_packed_dataset(self.data, 'train', context_length=128)
        self.assertEqual(ds.chunk_length, 128)
        self.assertEqual(len(ds), 116)
        self.assertEqual(ds.segment_count, 116)

    def test_bad_split_name(self):
        with self.assertRaises(ValueError):
            build_packed_dataset(self.data, 'all', context_length=128)

    def test_chunk_longer_than_context(self):
        with self.assertRaises(ValueError):
            build_packed_dataset(self.data, 'train', context_length=64, chunk_length=128)

    def test_forged_cross_split_id_rejected(self):
        splits = dict(self.data.splits)
        splits['val'] += (splits['train'][0],)
        forged = FrozenData(splits, self.data.tokenizer, self.data.hashes)
        with self.assertRaisesRegex(ValueError, 'duplicate document ID'):
            build_packed_dataset(forged, 'train', context_length=128)

    def test_forged_cross_split_group_rejected(self):
        splits = dict(self.data.splits)
        doc = Document('unique-other-doc', 'unique-temporary-content', 'en', 'self', 'CC0',
                       splits['train'][0].group_id)
        splits['val'] += (doc,)
        forged = FrozenData(splits, self.data.tokenizer, self.data.hashes)
        with self.assertRaisesRegex(ValueError, 'group straddles'):
            build_packed_dataset(forged, 'val', context_length=128)


if __name__ == '__main__':
    unittest.main()
