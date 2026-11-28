# Appended to the historical runner (with its main guards removed).
# Historical Track, Lab, data loader and CPU parameters are deliberately unchanged.
import os, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

def group_layout(W,keys):
    # Lexicographic sort with input row as tie-breaker; no integer-key overflow.
    a=[W[k] for k in keys]; n=len(a[0]); idx=np.arange(n,dtype=np.int64)
    order=np.lexsort(tuple([idx]+a[::-1])); start=np.ones(n,dtype=bool)
    if n>1:
        start[1:]=False
        for v in a: start[1:] |= v[order[1:]]!=v[order[:-1]]
    first=np.maximum.accumulate(np.where(start,idx,0))
    return order,first,idx-first

def new_compute(s,W):
    op=s['op']
    if op=='ratio':return (new_compute(s['num'],W)/(new_compute(s['den'],W)+1.0)).astype(np.float32)
    order,first,prior=group_layout(W,s['keys']); n=len(order); i=np.arange(n,dtype=np.int64)
    if op=='cumcount': a=prior
    elif op=='nunique':
        # Mark the earliest chronological occurrence of each (group,target).
        v=W[s['target']][order]; pair_order=np.lexsort((i,v,first)); g=first[pair_order]; z=v[pair_order]
        mark=np.ones(n,dtype=bool); mark[1:]=(g[1:]!=g[:-1])|(z[1:]!=z[:-1]); flags=np.zeros(n,dtype=np.int64);flags[pair_order[mark]]=1
        cs=np.r_[0,np.cumsum(flags)]; a=cs[i]-cs[first]
    elif op=='lag':
        v=W[s['target']][order]; k=s['n']; j=i+(-k if s['mode']=='prev' else k); jj=np.clip(j,0,n-1)
        ok=(j>=0)&(j<n)&(first[jj]==first);a=np.full(n,np.nan,dtype=np.float32);a[ok]=v[jj[ok]]
    elif op=='roll':
        v=W[s['target']][order].astype(np.float64); w=s['n']; mode=s['mode']; lo=np.maximum(first,i-w); ct=i-lo; ok=ct>0
        a=np.full(n,np.nan,dtype=np.float64)
        if mode in ('sum','mean','std'):
            cs=np.r_[0.,np.cumsum(v,dtype=np.float64)]; sums=cs[i]-cs[lo]
            if mode=='sum': a[ok]=sums[ok]
            else:
                mean=sums[ok]/ct[ok]
                if mode=='mean':a[ok]=mean
                else:
                    # Stable centered local sums for numeric identifier values.
                    # Explicit offsets avoid subtracting large squared prefix sums.
                    ss=np.zeros(n,dtype=np.float64); mean_all=np.zeros(n);mean_all[ok]=mean
                    for k in range(1,min(w,n-1)+1):
                        ix=np.flatnonzero(prior>=k); ss[ix]+=(v[ix-k]-mean_all[ix])**2
                    a[ok]=np.sqrt(ss[ok]/ct[ok])
        else:
            best=np.full(n,np.inf if mode=='min' else -np.inf)
            fn=np.minimum if mode=='min' else np.maximum
            for k in range(1,min(w,n-1)+1):
                ix=np.flatnonzero(prior>=k);best[ix]=fn(best[ix],v[ix-k])
            a[ok]=best[ok]
    else:raise ValueError(op)
    out=np.empty(n,dtype=np.float32);out[order]=a;return out

def unit_tests():
    W={'c0':np.array([1,2,1,1,2,1]),'c1':np.array([3,5,3,7,6,8])}
    def check(s,expected): np.testing.assert_allclose(new_compute(s,W),expected,equal_nan=True)
    b=dict(keys=['c0']);check(dict(b,op='cumcount'),[0,0,1,2,1,3]);check(dict(b,op='nunique',target='c1'),[0,0,1,1,1,2]);check(dict(b,op='lag',target='c1',n=1,mode='next'),[3,6,7,8,np.nan,np.nan]);check(dict(b,op='lag',target='c1',n=1,mode='prev'),[np.nan,np.nan,3,3,5,7]);check(dict(b,op='roll',target='c1',n=2,mode='mean'),[np.nan,np.nan,3,3,5,5]);check(dict(b,op='roll',target='c1',n=2,mode='std'),[np.nan,np.nan,0,0,0,2]);check(dict(b,op='roll',target='c1',n=2,mode='max'),[np.nan,np.nan,3,3,5,7]);check(dict(b,op='roll',target='c1',n=2,mode='min'),[np.nan,np.nan,3,3,5,3]);check(dict(b,op='roll',target='c1',n=2,mode='sum'),[np.nan,np.nan,3,6,5,10]);print('UNIT_TESTS_OK',flush=True)

def run_worker():
    unit_tests()
    if os.environ.get('BLIND_SMOKE')=='1':return
    assert WINDOW_DAY=='2017-11-09' and not TEST, 'DEV only; AF_TEST must be unset'
    work=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
    path=work/'scores.jsonl'; done={}
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if r.get('manifest_hash')!=MANIFEST_HASH:raise RuntimeError('stale checkpoint')
            if 'd_proxy' in r:done[r['id']]=r
    W=get_window(Path('/tmp/blind_cache')); lab=Lab(W);lab.reset()
    base=float(lab.prox.fit([],0)['auc']);print('BASE_PROXY',base,flush=True)
    # Verify actual evaluator equivalence before mixing historical cache and fresh scores.
    for ref in CHECKS:
        s=ref['spec'];a=new_compute(s,lab.Wp);old=compute(s,lab.Wp);np.testing.assert_array_equal(a,old);del old
        d=float(lab.prox.fit([lab.prox.col(a)],0)['auc']-base)
        if abs(d-ref['d_proxy'])>1e-6:raise RuntimeError(f'cache parity failed {s}: {d} vs {ref["d_proxy"]}')
    del W;print('CACHE_PARITY_OK',flush=True)
    started=time.monotonic()
    with path.open('a',buffering=1) as f:
        for n,j in enumerate(JOBS,1):
            if j['id'] in done:continue
            if (time.monotonic()-started)/3600>9:print('TIME_GUARD_PARTIAL',flush=True);break
            t=time.monotonic();r=dict(id=j['id'],manifest_hash=MANIFEST_HASH,source='fresh_seed0')
            try:
                a=new_compute(j['spec'],lab.Wp);r['finite_frac']=float(np.isfinite(a).mean());r['d_proxy']=float(lab.prox.fit([lab.prox.col(a)],0)['auc']-base);del a
            except Exception as e:r['error']=repr(e);traceback.print_exc()
            r['secs']=time.monotonic()-t;f.write(json.dumps(r)+'\n');f.flush();os.fsync(f.fileno());print(f'{n}/{len(JOBS)} {r}',flush=True)
    print('WORKER_DONE',flush=True)

