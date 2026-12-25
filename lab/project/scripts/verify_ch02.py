"""An independent review of the CH02 contract, the data and the saved reports; trusted local files."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from arabic_llm import ByteBPETokenizer
from arabic_llm.corpus import read_corpus, near_duplicate_pairs

A = ROOT / 'artifacts'
D = ROOT / 'data/ch02'
P = D / 'prepared'
NAMES = ('train', 'val', 'test')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_metrics(tokenizer, docs, measured):
    # compute the totals without calling the metrics module.
    counts = [len(tokenizer.encode(d.text)) for d in docs]
    b = sum(len(d.text.encode('utf-8')) for d in docs)
    c = sum(len(d.text) for d in docs)
    t = sum(counts)
    assert measured['documents'] == len(docs)
    assert measured['utf8_bytes'] == b and measured['codepoints'] == c
    assert measured['content_tokens'] == t
    assert measured['bytes_per_token'] == (b/t if t else None)
    assert measured['tokens_per_codepoint'] == (t/c if c else None)
    assert measured['tokens_per_byte'] == (t/b if b else None)
    assert all(tokenizer.decode(tokenizer.encode(d.text)) == d.text for d in docs)
    assert measured['exact_roundtrips'] == len(docs)


def main():
    report = json.loads((A / 'ch02_report.json').read_text(encoding='utf-8'))
    manifest = json.loads((P / 'manifest.json').read_text(encoding='utf-8'))
    assert report['corpus']['source_sha256'] == sha(D / 'corpus.jsonl')
    assert report['corpus']['manifest_file_sha256'] == sha(P / 'manifest.json')
    assert report['protocol_config_sha256'] == sha(ROOT / 'configs/tokenizer/ch02.json')
    assert report['selected']['sha256'] == sha(A / 'tokenizer_ch02.json')
    assert report['metrics_csv_sha256'] == sha(A / 'ch02_metrics.csv')
    for name, digest in report['implementation_sha256'].items():
        p = ROOT / ('scripts' if name == 'run_ch02.py' else 'src/arabic_llm') / name
        assert sha(p) == digest
    splits = {name: read_corpus(P / f'{name}.jsonl') for name in NAMES}
    ids, texts, groups, id_split = set(), set(), {}, {}
    for name, docs in splits.items():
        assert report['corpus']['documents_by_split'][name] == len(docs)
        assert manifest['splits'][name]['sha256'] == sha(P / f'{name}.jsonl')
        assert report['corpus']['split_file_sha256'][name] == sha(P / f'{name}.jsonl')
        assert manifest['splits'][name]['language_counts'] == dict(Counter(d.language for d in docs))
        for d in docs:
            assert d.id not in ids and d.text.encode('utf-8') not in texts
            assert groups.get(d.group_id, name) == name
            ids.add(d.id)
            texts.add(d.text.encode('utf-8'))
            groups[d.group_id] = name
            id_split[d.id] = name
    assert len(ids) == manifest['unique_count']
    for name in ('val', 'test'):
        assert all(sum(doc.language == lang for doc in splits[name]) >= 5 for lang in ('ar', 'en'))
    canonical_splits = {}
    for entry in manifest['group_assignments']:
        representative = entry['canonical_group_id']
        assigned = entry['split']
        assert canonical_splits.get(representative, assigned) == assigned
        canonical_splits[representative] = assigned
        if entry['group_id'] in groups:
            assert groups[entry['group_id']] == assigned
    raw_docs = read_corpus(D / 'corpus.jsonl')
    assert manifest['input_count'] == len(raw_docs)
    assert manifest['unique_count'] + manifest['duplicate_count'] == len(raw_docs)

    candidates = report['validation_candidates']
    caps = (259, 320, 512, 768)
    assert tuple(row['vocab_cap'] for row in candidates) == caps
    # rebuild every candidate using the training texts only.
    rebuilt = {}
    keys = []
    for row in candidates:
        cap = row['vocab_cap']
        tok = ByteBPETokenizer()
        if cap != 259:
            tok.fit([doc.text for doc in splits['train']], cap, min_frequency=2)
        rebuilt[cap] = tok
        assert row['actual_vocab_size'] == tok.vocab_size
        check_metrics(tok, splits['val'], row['metrics']['overall'])
        for lang, metrics in row['metrics']['by_language'].items():
            check_metrics(tok, [d for d in splits['val'] if d.language == lang], metrics)
        m = row['metrics']['by_language']
        value = (Fraction(m['ar']['content_tokens'], m['ar']['utf8_bytes']) +
                 Fraction(m['en']['content_tokens'], m['en']['utf8_bytes'])) / 2
        f = row['macro_tokens_per_byte']
        assert value == Fraction(f['numerator'], f['denominator'])
        keys.append((value, tok.vocab_size, cap))
    selected_cap = min(keys)[2]
    selected = ByteBPETokenizer.load(A / 'tokenizer_ch02.json')
    assert selected_cap == report['selected']['vocab_cap']
    assert selected.merges == rebuilt[selected_cap].merges
    assert selected.vocab_size == report['selected']['actual_vocab_size']
    expected = [259] if selected_cap == 259 else [259, selected_cap]
    assert [row['vocab_cap'] for row in report['test_final']] == expected
    for row in report['test_final']:
        tok = rebuilt[row['vocab_cap']]
        check_metrics(tok, splits['test'], row['metrics']['overall'])
        for lang, metrics in row['metrics']['by_language'].items():
            check_metrics(tok, [d for d in splits['test'] if d.language == lang], metrics)

    diagnostic = near_duplicate_pairs([d for docs in splits.values() for d in docs],
                                      threshold=0.85, shingle_size=5)
    print(f'independent validation re-fit and final metrics: PASS; selected_cap={selected_cap}; V={selected.vocab_size}')
    print(f'exact duplicate and declared group leakage: PASS; unique_docs={len(ids)}')
    cross = [p for p in diagnostic if id_split[p['id_a']] != id_split[p['id_b']]]
    print(f'near-duplicate diagnostic threshold=0.85 char-shingles=5: {len(diagnostic)} pairs; {len(cross)} across splits; not an exhaustive semantic check')
    print('SHA-256 artifact, protocol, corpus, prepared splits, code and metrics: PASS')


if __name__ == '__main__':
    main()
