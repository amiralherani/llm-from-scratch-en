"""CH19 independent 70-digit scalar AdamW oracle and finite differences."""
from __future__ import annotations
import argparse
from decimal import Decimal, localcontext
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from arabic_llm.adamw import ReferenceAdamW
from arabic_llm.lr_schedule import WarmupCosineSchedule
from arabic_llm.model_config import load_model_config
from arabic_llm.packed_data import chunk_content_ids, pack_segments, collate_packed_rows
from arabic_llm.packed_decoder import PackedDecoderLM, packed_batch_nll


def check_schedule():
    results=[]
    for total,warm in ((1,0),(2,0),(2,1),(9,0),(9,3),(9,8),(32,4)):
        peak,min_lr=.002,.0002
        s=WarmupCosineSchedule(total_steps=total,warmup_steps=warm,peak_lr=peak,min_lr=min_lr)
        errs=[]
        for k in range(1,total+1):
            if warm and k<=warm:
                expected=peak*k/warm
            elif total==1:
                expected=peak
            else:
                start=max(1,warm)
                phase=(k-start)/(total-start)
                expected=min_lr+(peak-min_lr)*(math.cos(math.pi*phase/2)**2)
            errs.append(abs(s.lr_at(k)-expected))
        assert max(errs)<1e-16
        results.append(dict(total_steps=total,warmup_steps=warm,lr_max_abs_error=max(errs)))
    return results


def check_adamw():
    # an independent Decimal reference: we use no torch update operations in the reference.
    initial=[.2,-1.4,2.0,-.03,.6,-.8]
    grad_rows=[[.25,-.4,.03,.8,-.09,0.],[-.1,.05,.0,-.2,.7,-.1],[0.]*6,
               [.001,-.002,.003,.004,-.005,.006],[-.6,.8,.04,.02,-.04,.06],[.01,.02,.03,.04,.05,.06]]
    p=torch.nn.Parameter(torch.tensor(initial,dtype=torch.float64))
    opt=ReferenceAdamW([p],lr=.002,betas=(.85,.97),eps=1e-7,weight_decay=.03)
    s=WarmupCosineSchedule(total_steps=6,warmup_steps=2,peak_lr=.002,min_lr=.0002)
    with localcontext() as ctx:
        ctx.prec=70
        D=lambda x: Decimal(str(x))
        beta1,beta2,eps,wd=map(D,(.85,.97,1e-7,.03))
        theta=list(map(D,initial)); m=[D(0)]*len(theta); v=[D(0)]*len(theta)
        rows=[]
        for t,gs in enumerate(grad_rows,1):
            lr=s.lr_at(t); rate=D(lr)
            opt.param_groups[0]['lr']=lr
            p.grad=torch.tensor(gs,dtype=torch.float64)
            opt.step()
            for j,g in enumerate(map(D,gs)):
                m[j]=beta1*m[j]+(1-beta1)*g
                v[j]=beta2*v[j]+(1-beta2)*g*g
                theta[j]=(1-rate*wd)*theta[j]-rate*(m[j]/(1-beta1**t))/((v[j]/(1-beta2**t)).sqrt()+eps)
            state=opt.state[p]
            w_err=max(abs(a-float(b)) for a,b in zip(p.detach().tolist(),theta))
            m_err=max(abs(a-float(b)) for a,b in zip(state['exp_avg'].tolist(),m))
            v_err=max(abs(a-float(b)) for a,b in zip(state['exp_avg_sq'].tolist(),v))
            assert w_err<1e-14 and m_err<1e-14 and v_err<1e-14
            assert int(state['step'])==t
            rows.append(dict(update=t,lr=lr,weight_max_abs_error=w_err,first_moment_max_abs_error=m_err,second_moment_max_abs_error=v_err))
    return rows


def finite_difference_model():
    # we pick real coordinates from the tied language head, attention, FFN and RMSNorm.
    cfg=load_model_config(ROOT/'configs/model/tiny_frozen.json',tokenizer_path=ROOT/'artifacts/tokenizer_ch02.json')
    model=PackedDecoderLM(cfg,backend='sdpa_math',seed=2026,dtype=torch.float64)
    segments=chunk_content_ids('audit', [5,10,8,27,5],vocab_size=768,chunk_length=3)
    batch=collate_packed_rows(pack_segments(segments,context_length=8),vocab_size=768,max_context=8)
    total,count=packed_batch_nll(model,batch)
    (total/count).backward()
    records=[]; h=1e-6
    for name,p in model.named_parameters():
        idx=p.numel()//3
        exact=float(p.grad.reshape(-1)[idx]); flat=p.view(-1)
        old=float(flat[idx].detach())
        with torch.no_grad():
            flat[idx]=old+h
            yp,cp=packed_batch_nll(model,batch)
            flat[idx]=old-h
            ym,cm=packed_batch_nll(model,batch)
            flat[idx]=old
        assert cp==cm==count
        fd=(float(yp)-float(ym))/(2*h*count)
        err=abs(exact-fd)
        assert err<3e-8,(name,exact,fd,err)
        records.append(dict(name=name,index=idx,autograd=exact,finite_difference=fd,max_abs_error=err))
    return dict(checked_coordinates=len(records),target_count=count,epsilon=h,records=records,max_abs_error=max(r['max_abs_error'] for r in records))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/ch19_independent_audit.json')
    args=parser.parse_args()
    torch.set_num_threads(1)
    report=dict(chapter=19,status='PASS',dtype='float64',scalar_precision_decimal_digits=70,
                schedule=check_schedule(),adamw=check_adamw(),packed_model_gradient=finite_difference_model())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('PASS schedule',len(report['schedule']),'cases; scalar AdamW',len(report['adamw']),'steps; packed-model gradient',report['packed_model_gradient']['max_abs_error'])
    print('SHA-256',sha256(args.output.read_bytes()).hexdigest())

if __name__=='__main__':
    main()
