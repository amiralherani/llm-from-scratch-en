"""Optional isolated CPU inference RSS profile; not GPU or tensor-allocator peak."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ('reference','sdpa_math','sdpa_auto','online')


def worker(backend: str, length: int) -> None:
    import resource
    import torch
    sys.path.insert(0,str(ROOT/'src'))
    from arabic_llm.efficient_attention import efficient_grouped_causal_attention
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    generator = torch.Generator().manual_seed(2026)
    q = torch.randn((2,6,length,64),generator=generator)
    k = torch.randn((2,2,length,64),generator=generator)
    v = torch.randn((2,2,length,64),generator=generator)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with torch.inference_mode():
        out = efficient_grouped_causal_attention(q,k,v,backend=backend,block_size=64)
        assert torch.isfinite(out).all()
        assert out.shape == q.shape
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux returns ru_maxrss in KiB; this is the peak of the whole process since it started.
    print(json.dumps(dict(backend=backend,length=length,before_kib=before,after_kib=after,
                          high_water_increment_kib=after-before)))


def main():
    if platform.system() != 'Linux':
        raise RuntimeError('This optional RSS profile is defined only for Linux ru_maxrss units.')
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/ch17_rss_profile.json')
    parser.add_argument('--worker',choices=BACKENDS)
    parser.add_argument('--length',type=int,default=1024)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if args.worker:
        worker(args.worker,args.length)
        return
    if args.repeats < 1:
        parser.error('repeats must be positive')
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    jobs=[(backend,length) for _ in range(args.repeats) for length in (512,1024) for backend in BACKENDS]
    random.Random(2026).shuffle(jobs)
    rows=[]
    for backend,length in jobs:
        p=subprocess.run([sys.executable,__file__,'--worker',backend,'--length',str(length)],
                         capture_output=True,text=True,check=True,env=env,cwd=ROOT)
        row=json.loads(p.stdout.strip().splitlines()[-1])
        rows.append(row)
        print(row,flush=True)
    summary=[]
    for length in (512,1024):
        for backend in BACKENDS:
            subset=[r['high_water_increment_kib']/1024 for r in rows if r['length']==length and r['backend']==backend]
            summary.append(dict(length=length,backend=backend,median_increment_mib=statistics.median(subset),
                                min_increment_mib=min(subset),max_increment_mib=max(subset)))
    report=dict(platform=platform.platform(),method='fresh process, Linux ru_maxrss high-water increase, CPU inference only',
                shape={'B':2,'Hq':6,'Hkv':2,'Dh':64},block_size=64,dtype='float32',repeats=args.repeats,
                limitation='Process-wide resident high-water mark since startup; subtraction is not an exact tensor peak. OS, allocator, prior peaks and concurrent activity affect values. Not a GPU or training measurement.',
                rows=rows,summary=summary)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
