# Shared, frozen selection and output functions. No label use in correlation calculation.
import itertools, json, os, time, math
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

START=time.monotonic()

def guard():
    if time.monotonic()-START>8*3600:
        print('TIME_GUARD: partial results; no silent subset inference',flush=True)
        raise SystemExit(0)

def canon(s): return json.dumps(s,sort_keys=True,separators=(',',':'))

def rankvec(a):
    a=np.asarray(a,dtype=float); ok=np.isfinite(a)
    if not ok.any(): return np.zeros(len(a),dtype=np.float32)
    # Missingness-aware rank representation: median imputation, separate missingness vector below.
    a=np.where(ok,a,np.median(a[ok])); z=rankdata(a).astype(np.float32); z-=z.mean()
    norm=np.linalg.norm(z); return z/norm if norm else np.zeros_like(z)

def corrmat(vectors,ids):
    R=np.column_stack([rankvec(vectors[i]) for i in ids]); M=np.column_stack([rankvec(~np.isfinite(vectors[i])) for i in ids]);
    C=np.maximum(np.abs(R.T@R),np.abs(M.T@M)); np.clip(C,0,1,out=C); np.fill_diagonal(C,1)
    return C,{i:j for j,i in enumerate(ids)}

def select(pool,scores,C,index,k,penalty=.5):
    # Both selection rules use the same scored candidate pool. MMR uses no extra labels/fits.
    p=sorted(set(pool),key=lambda i:(-scores[i],i)); assert len(p)>=k
    a,b=scores[p[0]],scores[p[-1]]; z={i:(scores[i]-b)/(a-b) if a>b else 0. for i in p}
    selected=[]
    while len(selected)<k:
        def key(i):
            redundancy=max((float(C[index[i],index[j]]) for j in selected),default=0.)
            return (-(z[i]-penalty*redundancy),-scores[i],i)
        selected.append(min((i for i in p if i not in selected),key=key))
    return selected

def diagnostics(ids,scores,C,index):
    p=[float(C[index[a],index[b]]) for a,b in itertools.combinations(ids,2)]
    return dict(mean_abs_rank_or_missing_corr=float(np.mean(p)) if p else 0., mean_single=float(np.mean([scores[i] for i in ids])))

def block_auc(y,p,b):
    ans={}
    for x in np.unique(b):
        ix=b==x; yy=y[ix]
        if len(yy) and yy.min()!=yy.max(): ans[str(int(x))]=float(roc_auc_score(yy,p[ix]))
    return ans

class Journal:
    def __init__(self,name,phash):
        self.path=Path('/kaggle/working')/'night_results.jsonl'; self.path.parent.mkdir(parents=True,exist_ok=True); self.hash=phash; self.name=name; self.done={}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r=json.loads(line); assert r['plan_hash']==phash and r['job']==name
                self.done[r['kind'],r['id']]=r
    def put(self,kind,id,**fields):
        r=dict(plan_hash=self.hash,job=self.name,kind=kind,id=id,**fields)
        if (kind,id) in self.done:
            if self.done[kind,id]!=r: raise RuntimeError('conflicting duplicate '+kind+':'+id)
            return
        with self.path.open('a') as f:
            f.write(json.dumps(r,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
        self.done[kind,id]=r; print(json.dumps(r,allow_nan=False),flush=True)


