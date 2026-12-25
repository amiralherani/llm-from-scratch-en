"""Contracts joining CH01 with the project's design and the split sample."""
import json
import random
from pathlib import Path
import unittest

from arabic_llm import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[1]


class IntegrationTests(unittest.TestCase):
    def test_sample_split_roundtrip_and_saved_artifact(self):
        splits = {
            n: [json.loads(line) for line in
                (ROOT / 'data' / 'sample' / f'{n}.jsonl').read_text(encoding='utf-8').splitlines()]
            for n in ('train', 'val', 'test')
        }
        ids = [r['id'] for records in splits.values() for r in records]
        docs = [r['text'] for records in splits.values() for r in records]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(docs), len(set(docs)))
        trained = ByteBPETokenizer().fit([r['text'] for r in splits['train']], 512)
        loaded = ByteBPETokenizer.load(ROOT / 'artifacts' / 'tokenizer_sample.json')
        self.assertEqual(trained.merges, loaded.merges)
        for doc in docs:
            encoded = loaded.encode(doc)
            self.assertTrue(all(0 <= i < loaded.vocab_size for i in encoded))
            self.assertEqual(loaded.decode(encoded), doc)

    def test_fixed_seed_unicode_roundtrips(self):
        rng = random.Random(2026)
        pool = ['\u0623', '\u0628', 'י', '\u0644', '\u064e', '\u0651', ' ', '\n', '\t', '\x00', 'é', '🍉', '你', '\u200d']
        corpus = [''.join(rng.choices(pool, k=100)) for _ in range(10)]
        tokenizer = ByteBPETokenizer().fit(corpus[:8], 330)
        for _ in range(30):
            doc = ''.join(rng.choices(pool, k=rng.randrange(80)))
            self.assertEqual(tokenizer.decode(tokenizer.encode(doc)), doc)

    def test_planned_parameter_count(self):
        for name in ('tiny', 'reference'):
            p = json.loads((ROOT / 'configs' / f'{name}.json').read_text())
            d, l, v = p['d_model'], p['n_layers'], p['target_vocab_size']
            hq, hkv, dh = p['n_q_heads'], p['n_kv_heads'], p['head_dim']
            f = p['ffn_hidden_dim']
            self.assertEqual(d, hq * dh)
            self.assertEqual(hq % hkv, 0)
            self.assertEqual(dh % 2, 0)
            self.assertTrue(p['tie_embeddings'])
            self.assertFalse(p['linear_bias'])
            params = v*d + l*(2*d*d + 2*d*hkv*dh + 3*d*f + 2*d) + d
            self.assertEqual(params, p['parameters_at_target_vocab'])

if __name__ == '__main__':
    unittest.main()
