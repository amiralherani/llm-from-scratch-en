"""CH18: independent per-document shifted-coordinate ledger and scalar mask oracle."""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from arabic_llm.data_contract import load_frozen_data
from arabic_llm.packed_data import build_packed_dataset, make_packed_loader
from arabic_llm.packed_decoder import packed_causal_mask


def ledger_digest(counter: Counter) -> str:
    return sha256(json.dumps(sorted(counter.items()), ensure_ascii=False,
                             separators=(',', ':')).encode('utf-8')).hexdigest()


def audit_layout():
    # an independent integer reference: the whole second row is a different segment from the first in the batch.
    segment_ids = [[0,0,1,1,1,-1,-1],[0,1,1,2,2,2,-1]]
    valid = [[s >= 0 for s in row] for row in segment_ids]
    expected = [[[[valid[b][i] and valid[b][j] and
                    segment_ids[b][i] == segment_ids[b][j] and j <= i
                    for j in range(7)] for i in range(7)]] for b in range(2)]
    observed = packed_causal_mask(torch.tensor(segment_ids), torch.tensor(valid))
    assert observed.shape == (2,1,7,7)
    assert observed.tolist() == expected
    # counting by sizes is independent of the mask's own form.
    allowed = sum(n*(n+1)//2 for row in segment_ids for s,n in Counter(row).items() if s >= 0)
    assert observed.sum().item() == allowed
    return dict(shape=list(observed.shape), checked_connections=observed.numel(),
                allowed_connections=allowed, status='PASS')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=ROOT/'artifacts/ch18_independent_audit.json')
    args=ap.parse_args()
    torch.set_num_threads(1)
    data = load_frozen_data(ROOT)
    expected_by_split={}
    ledgers=[]
    for split in ('train','val','test'):
        # we do not use chunk_content_ids or pack_segments to build the reference.
        expected=Counter()
        for document in data.splits[split]:
            stream=[data.tokenizer.BOS_ID,*data.tokenizer.encode(document.text),data.tokenizer.EOS_ID]
            for j in range(len(stream)-1):
                expected[(document.id,j,stream[j],stream[j+1])]+=1
        assert all(n == 1 for n in expected.values())
        expected_by_split[split]=expected
        expected_ids={coord[0] for coord in expected}
        for context,chunk in ((64,64),(128,64),(128,32),(128,128),(256,256)):
            for pack in (False,True):
                ds=build_packed_dataset(data,split,context_length=context,chunk_length=chunk,pack=pack)
                observed=Counter()
                for row in ds.rows:
                    for seg in row.segments:
                        assert seg.split==split
                        for j,(x,y) in enumerate(zip(seg.input_ids,seg.labels)):
                            observed[(seg.doc_id,seg.offset+j,x,y)]+=1
                assert observed == expected, (split,context,chunk,pack)
                assert {coord[0] for coord in observed}==expected_ids
                loader=make_packed_loader(ds,max_slots=512,max_batch_size=4,seed=2026,epoch=2,shuffle=True)
                from_loader=Counter(); slots=0; steps=0
                for batch in loader:
                    assert batch.split==split
                    assert batch.input_ids.numel()<=512 and batch.input_ids.shape[0]<=4
                    slots+=batch.input_ids.numel(); steps+=1
                    for b,row in enumerate(batch.rows):
                        p=0
                        for segment in row.segments:
                            for j in range(segment.length):
                                assert bool(batch.valid_mask[b,p])
                                from_loader[(segment.doc_id,segment.offset+j,
                                             int(batch.input_ids[b,p]),int(batch.labels[b,p]))]+=1
                                p+=1
                        assert int(batch.valid_mask[b].sum())==p
                assert from_loader==expected, (split,context,chunk,pack,'loader')
                ledgers.append(dict(split=split,context=context,chunk=chunk,packed=pack,
                                    targets=sum(expected.values()),rows=len(ds),batches=steps,slots=slots,
                                    digest=ledger_digest(observed)))
    id_sets={s:{k[0] for k in c} for s,c in expected_by_split.items()}
    assert not (id_sets['train'] & id_sets['val'] or id_sets['train'] & id_sets['test'] or id_sets['val'] & id_sets['test'])
    report=dict(chapter=18,status='PASS',ledger_cases=len(ledgers),
                expected_counts={s:sum(c.values()) for s,c in expected_by_split.items()},
                masks=audit_layout(),ledgers=ledgers,
                scope='No model evaluation of test; test structural target provenance audit only.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
    print('PASS independent ledgers',report['ledger_cases'],report['expected_counts'],report['masks'])

if __name__=='__main__':
    main()
