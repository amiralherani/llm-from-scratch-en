"""CH20 independent math oracles: Decimal scaling/clip and weighted CE."""
from __future__ import annotations
import argparse
from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from arabic_llm.gradients import global_grad_norm, clip_grad_norm_
from arabic_llm.precision import LossScaler, PrecisionPolicy
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import chunk_content_ids, pack_segments, collate_packed_rows
from arabic_llm.packed_decoder import PackedDecoderLM
from arabic_llm.accumulation import AccumulationEngine

def assert_close(a,b,*,rel=1e-14,abs_tol=0.):
    assert math.isclose(a,b,rel_tol=rel,abs_tol=abs_tol),(a,b)

def clipping_oracle():
    records=[]
    for gs,limit in (([3.,4.,12.],6.5),([1e200,-2e200,3e199],1.7e200),
                     ([4e-200,-3e-200,2e-200],1e-200),([0.,0.,0.],1.),
                     ([.05,-.01,.03],1.0)):
        params=[torch.nn.Parameter(torch.zeros(2,dtype=torch.float64)),
                torch.nn.Parameter(torch.zeros(1,dtype=torch.float64))]
        params[0].grad=torch.tensor(gs[:2],dtype=torch.float64)
        params[1].grad=torch.tensor(gs[2:],dtype=torch.float64)
        with localcontext() as ctx:
            ctx.prec=80
            gd=[Decimal(str(g)) for g in gs]
            norm=sum(x*x for x in gd).sqrt()
            coefficient=min(Decimal(1),Decimal(str(limit))/norm) if norm else Decimal(1)
            expected=[float(x*coefficient) for x in gd]
        got=global_grad_norm(params)
        assert_close(got,float(norm))
        before=clip_grad_norm_(params,limit)
        assert_close(before,float(norm))
        actual=[v for p in params for v in p.grad.tolist()]
        for x,y in zip(actual,expected):
            assert_close(x,y)
        records.append(dict(input=gs,threshold=limit,norm=got,
                            norm_independent=float(norm),after=actual,
                            after_independent=expected,after_norm=global_grad_norm(params)))
    return records

def scaler_oracle():
    # a CPU simulation, not a run of a CUDA FP16 kernel.
    sc=LossScaler(init_scale=8.,growth_factor=2.,backoff_factor=.5,
                  growth_interval=2,min_scale=1.,max_scale=32.)
    p=torch.nn.Parameter(torch.tensor([3.,-5.],dtype=torch.float64))
    records=[]
    for event in (False,False,True,False,False,False,False,True,True,True,True,True,False):
        current=sc.scale
        if event:
            p.grad=torch.tensor([float('inf'),2.],dtype=torch.float64)
            assert not sc.unscale_([p]) and torch.isinf(p.grad[0]) and p.grad[1]==2
        else:
            p.grad=None
            sc.scale_loss((p.square().sum()/2)).backward()
            assert sc.unscale_([p])
            torch.testing.assert_close(p.grad,p.detach(),rtol=0,atol=0)
        sc.update(found_inf=event)
        records.append(dict(before=current,overflow=event,after=sc.scale,tracker=sc.growth_tracker))
    assert [r['after'] for r in records]==[8.,16.,8.,8.,16.,16.,32.,16.,8.,4.,2.,1.,1.]
    return records

def accumulation_oracle():
    cfg=load_model_config(ROOT/'configs/model/tiny_frozen.json',
                          tokenizer_path=ROOT/'artifacts/tokenizer_ch02.json')
    ids=((5,9,12),(6,11,17,8,15,23,5),(13,), (18,9,6,4,8))
    rows=[]
    for i,content in enumerate(ids):
        segments=chunk_content_ids(f'audit-{i}',content,vocab_size=768,chunk_length=5,split='train')
        rows.extend(pack_segments(segments,context_length=12))
    # 4 rows, groups 1, 1, 2; counts differ; split inside a row preserved.
    groups=(rows[:1],rows[1:2],rows[2:])
    assert all(groups)
    batches=[collate_packed_rows(g,vocab_size=768,max_context=12) for g in groups]
    full=collate_packed_rows(rows,vocab_size=768,max_context=12)
    a=PackedDecoderLM(cfg,backend='sdpa_math',seed=2026,dtype=torch.float64)
    b=PackedDecoderLM(cfg,backend='sdpa_math',seed=2026,dtype=torch.float64)
    # an independent CE reference: gather the target and logsumexp, without the project's NLL function.
    z=b.forward_batch(full)
    labels=full.labels[full.labels!=-100]
    logits=z[full.labels!=-100]
    l=(logits.logsumexp(-1)-logits.gather(-1,labels[:,None]).squeeze(-1)).mean()
    l.backward()
    g_ref=[p.grad.detach().clone() for p in b.parameters()]
    norm=math.hypot(*(float(v) for g in g_ref for v in g.flatten()))
    threshold=.2
    coeff=min(1.,threshold/norm)
    lr=.001
    opt=ReferenceAdamW(a.parameters(),lr=lr,weight_decay=.01)
    sched=WarmupCosineSchedule(total_steps=1,warmup_steps=0,peak_lr=lr,min_lr=lr)
    engine=AccumulationEngine(a,opt,sched,accumulation_steps=3,max_grad_norm=threshold,
                              precision=PrecisionPolicy('fp64'))
    result=engine.train_window(batches)
    assert engine.completed_updates==1
    assert len(set(q.target_count for q in batches))>=2
    max_weight=max_grad=0.
    for p,q,g in zip(a.parameters(),b.parameters(),g_ref):
        g=g*coeff
        expected=q.detach()*(1-lr*.01)-lr*g/(g.abs()+1e-8)
        max_weight=max(max_weight,float((expected-p.detach()).abs().max()))
        max_grad=max(max_grad,float((g-p.grad).abs().max()))
    assert max_weight<1e-11 and max_grad<1e-12
    return dict(counts=[x.target_count for x in batches],total=full.target_count,
                initial_mean_nll=float(l.detach()),norm=norm,clipping=coeff,threshold=threshold,
                max_abs_weight_error=max_weight,max_abs_gradient_error=max_grad)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/ch20_independent_audit.json')
    args=parser.parse_args()
    torch.set_num_threads(1)
    r=dict(chapter=20,status='PASS',precision_scalar='Decimal 80 digits',
           clipping=clipping_oracle(),scale_events=scaler_oracle(),
           independent_accumulation=accumulation_oracle())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n'
    args.output.write_text(raw)
    print('PASS norm cases',len(r['clipping']),'scaler events',len(r['scale_events']),
          'gradient',r['independent_accumulation']['max_abs_gradient_error'])
    print('SHA-256',hashlib.sha256(raw.encode()).hexdigest())

if __name__=='__main__':
    main()
