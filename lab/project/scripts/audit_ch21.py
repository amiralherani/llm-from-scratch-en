"""Independent raw checkpoint audit using Python standard library only."""
import argparse, hashlib, json, math, struct, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DTYPES={'float32':('f',4),'float64':('d',8),'uint8':('B',1),'int64':('q',8)}
def digest(raw): return hashlib.sha256(raw).hexdigest()

def unique(pairs):
    result={}
    for k,v in pairs:
        if k in result: raise ValueError('duplicate JSON key')
        result[k]=v
    return result

def parse(raw):
    def reject(v): raise ValueError(f"nonfinite JSON constant: {v}")
    return json.loads(raw,object_pairs_hook=unique,parse_constant=reject)

def audit(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names=z.namelist()
        assert len(names)==len(set(names))
        assert all(x.compress_type==zipfile.ZIP_STORED for x in z.infolist())
        man=parse(z.read('manifest.json'))
        raw=z.read('metadata.json')
        meta=parse(raw)
        assert man['format']=='arabic_llm.training_checkpoint'
        assert man['version']==1 and man['byte_order']=='little'
        assert len(raw)==man['metadata']['nbytes'] and digest(raw)==man['metadata']['sha256']
        recs={}
        members={'manifest.json','metadata.json'}
        for i,s in enumerate(man['tensors']):
            name=s['name']; member=s['member']
            assert member==f'tensor-{i:06d}.bin' and member not in members
            members.add(member)
            assert name not in recs
            dtype,num_bytes=DTYPES[s['dtype']]
            n=math.prod(s['shape'])
            payload=z.read(member)
            assert len(payload)==s['nbytes']==n*num_bytes and digest(payload)==s['sha256']
            minimum=maximum=None
            if dtype in ('f','d'):
                for (v,) in struct.iter_unpack('<'+dtype,payload):
                    assert math.isfinite(v)
                    minimum=v if minimum is None else min(minimum,v)
                    maximum=v if maximum is None else max(maximum,v)
            recs[name]=dict(shape=s['shape'],dtype=s['dtype'],nbytes=s['nbytes'],
                            elements=n,sha256=s['sha256'],min=minimum,max=maximum)
        assert set(names)==members and list(recs)==sorted(recs)
    assert meta['format']=='arabic_llm.training_checkpoint.ch21.v1'
    w={k[6:]:v for k,v in recs.items() if k.startswith('model/')}
    m1={k[8:]:v for k,v in recs.items() if k.startswith('moment1/')}
    m2={k[8:]:v for k,v in recs.items() if k.startswith('moment2/')}
    assert len(w)==20 and sum(r['elements'] for r in w.values())==147776
    assert len(m1)==len(m2)==len(w) and set(w)==set(m1)==set(m2)
    assert w['token_embedding.weight']['shape']==[768,64]
    assert all(k!='lm_head_weight' for k in w)
    for k,wr in w.items():
        for moment in (m1[k],m2[k]):
            assert moment['shape']==wr['shape'] and moment['dtype']==wr['dtype']
        assert m2[k]['min']>=0
    rng=recs['rng/torch_cpu']
    assert rng['dtype']=='uint8' and rng['elements']>0
    state=meta['engine']; opt=meta['optimizer']; cursor=meta['cursor']
    counts=meta['binding']['windows_per_epoch']
    consumed=sum(counts[:cursor['epoch']])+cursor['next_window']
    assert consumed==state['attempted_windows']
    assert 0<state['completed_updates']<=consumed
    steps=opt['steps']
    assert set(steps)==set(w) and all(x==state['completed_updates'] for x in steps.values())
    return dict(status='PASS',chapter=21,reader='Python standard library only',
                artifact=path.name,archive_sha256=digest(path.read_bytes()),archive_bytes=path.stat().st_size,
                zip_members=len(names),tensor_count=len(recs),tensor_payload_bytes=sum(r['nbytes'] for r in recs.values()),
                model_tensors=len(w),model_parameters=sum(r['elements'] for r in w.values()),
                moment1_tensors=len(m1),moment2_tensors=len(m2),rng_bytes=rng['nbytes'],
                metadata_sha256=digest(raw),epoch=cursor['epoch'],next_window=cursor['next_window'],
                attempted_windows=state['attempted_windows'],completed_updates=state['completed_updates'],
                descriptors=recs)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',type=Path,default=ROOT/'artifacts/ch21_resume.ckpt')
    ap.add_argument('--output',type=Path,default=ROOT/'artifacts/ch21_independent_audit.json')
    args=ap.parse_args()
    result=audit(args.checkpoint)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print('PASS independent ZIP/raw audit',result['tensor_count'],'tensors',result['model_parameters'],'parameters',
          'cursor',result['epoch'],result['next_window'])
    print('SHA-256',digest(args.output.read_bytes()))
