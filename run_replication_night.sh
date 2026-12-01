#!/usr/bin/env bash
set -euo pipefail
# Launch four frozen Kaggle jobs. Local work limited to building scripts and CLI calls.
SELF=$(realpath "$0")
if [[ ${NIGHT_LIMITED:-0} != 1 ]]; then
  export NIGHT_LIMITED=1
  exec timeout --kill-after=10s 110m bash "$SELF" "$@"
fi
cd "$(git rev-parse --show-toplevel)"
base=benchmarks/night-replication-v1
out=results/night-replication-v1
[[ -f data/confirmation_plan.json && -f legacy/census_runner.py ]] || { echo 'Run in the existing blind-feature-discovery repository.' >&2; exit 1; }
setup() {
  if [[ -f "$base/integrity.json" ]]; then verify; echo 'Already frozen; reusing unchanged plan.'; return; fi
  [[ ! -e "$base" ]] || { echo "Incomplete setup in $base; inspect before retrying." >&2; return 1; }
  git diff --cached --quiet || { echo 'Unstage unrelated staged files before setup.' >&2; return 1; }
  for f in results/confirmation/report.json results/census-mapping-v2/report.json legacy/kernel-metadata.json scripts/worker.py; do
    [[ -f "$f" ]] || { echo "Missing $f; collect earlier experiments first." >&2; return 1; }
  done
  mkdir -p "$base" "$out"
  cat > "$base/common.py" <<'NIGHT_EMBED_common_py'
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


NIGHT_EMBED_common_py
  cat > "$base/td.py" <<'NIGHT_EMBED_td_py'
# This module is appended to the unchanged legacy runner and expanded-grammar worker.
import gc
def td_main():
    global WINDOW_DAY, DAY_START_ROW
    unit_tests(); assert not TEST, 'Unset AF_TEST'
    WINDOW_DAY=CFG['day']; assert WINDOW_DAY in ('2017-11-09','2017-11-07')
    if WINDOW_DAY=='2017-11-07': DAY_START_ROW=0
    journal=Journal(CFG['job'],CFG['plan_hash'])
    W=get_window(Path('/tmp/redundancy_windows')); guard()
    full=Track(W,F['neg_train'],F['neg_eval']); ids=sorted(CFG['specs']); scores=CFG['scores']
    # Rank-correlation estimation on unlabeled proxy events strictly before the training/ES boundary.
    # The rule is day-adaptive; DEV labels supply the same fixed score vector on both days.
    tr_end=int(np.searchsorted(W['t'],3600*F['hours_train'],'left')); tr_end-=int(F['es_frac']*tr_end)
    mask=(W['c0'][:tr_end]%F['proxy_mod']==0)
    P={k:v[:tr_end][mask] for k,v in W.items() if k!='y'}
    assert len(P['t'])>1000
    rng=np.random.default_rng(14021); ix=np.sort(rng.choice(len(P['t']),min(20000,len(P['t'])),replace=False)); vec={}
    for i in ids:
        guard(); a=new_compute(CFG['specs'][i],P); vec[i]=a[ix].copy(); del a
    C,index=corrmat(vec,ids); del vec,P; gc.collect()
    # All choices are made before evaluating new stack labels, including the already-seen Nov7.
    selections={}
    for arm in CFG['arms']:
        pool=arm['pool']; top=arm['top']; mmr=select(pool,scores,C,index,10)
        assert top==sorted(pool,key=lambda i:(-scores[i],i))[:10]
        selections[arm['id']]={'top':top,'mmr':mmr}
        journal.put('selection',arm['id'],top=top,mmr=mmr,top_diag=diagnostics(top,scores,C,index),mmr_diag=diagnostics(mmr,scores,C,index),replaced=10-len(set(top)&set(mmr)))
    # Full-track paired refits, not mixed historical/current fits. Disk cache bounded by used features.
    cache=Path('/tmp')/('night_cols_'+CFG['plan_hash'][:10]); cache.mkdir(exist_ok=True)
    def col(i):
        p=cache/(i+'.npz')
        if not p.exists():
            guard(); a=new_compute(CFG['specs'][i],W); c=full.col(a); del a
            tmp=p.with_suffix('.tmp.npz'); np.savez(tmp,*c); os.replace(tmp,p); del c
        with np.load(p) as z: return tuple(z[f'arr_{j}'] for j in range(3))
    yy=full.yev; bb=np.minimum(11,np.arange(len(yy))*12//len(yy)); fitted={}
    def fit(ids):
        # Identical selected sets use identical canonical column order.
        key=tuple(sorted(ids))
        if key not in fitted:
            guard(); x=[col(i) for i in key]; r=full.fit(x,0); del x
            fitted[key]=dict(auc=float(r['auc']),blocks=block_auc(yy,r['pred'],bb),iters=int(r['iters'])); del r; gc.collect()
        return fitted[key]
    b=fit([]); journal.put('baseline','base',**b,eval_n=len(yy),eval_pos=int(yy.sum()))
    # Evaluate H1 before H2, interleave top/MMR and matched controls.
    for arm in CFG['arms']:
        for rule,sel in selections[arm['id']].items():
            key=('stack',arm['id']+'/'+rule)
            if key in journal.done: continue
            r=fit(sel); journal.put(*key,**r,delta=r['auc']-b['auc'])
    journal.put('complete','done',n_arms=len(CFG['arms']))

NIGHT_EMBED_td_py
  cat > "$base/transfer.py" <<'NIGHT_EMBED_transfer_py'
# Self-contained real-world transfer worker; fixed source proposal pools, no LLM call or raw competition data uploaded.
import gc
import pandas as pd
import lightgbm as lgb

def input_file(names):
    root=Path('/kaggle/input'); hits=[]
    for n in names: hits.extend(root.rglob(n))
    if not hits: raise FileNotFoundError(f'Missing {names}: attach the competition and accept access terms')
    return sorted(hits,key=lambda p:(len(p.parts),str(p)))[0]

def load_real(dataset):
    if dataset=='avazu':
        roles=['device_ip','app_id','device_id','device_model','site_id']; cols=roles+['hour','click']
        f=input_file(['train.gz','train.csv.gz','train.csv']); chunks=[]; rng=np.random.default_rng(745012)
        for ch in pd.read_csv(f,usecols=cols,dtype={**{k:'string' for k in roles},'hour':'int32','click':'uint8'},chunksize=500000):
            guard(); day=ch.hour.to_numpy()//100; keep=(day>=141021)&(day<=141026)&(rng.random(len(ch))<.025)
            if keep.any():chunks.append(ch.loc[keep].copy())
            if day[-1]>=141027: break
        d=pd.concat(chunks,ignore_index=True); del chunks
        d['day']=d.hour//100; d['h']=d.hour%100; d['t']=d.hour; d['y']=d.click
        assert set(d.day.unique())==set(range(141021,141027)), 'Expected Avazu days 2014-10-21 through 26'
        split=[list(range(141021,141024)),[141024],[141025,141026]]
    elif dataset=='ieee':
        roles=['card1','ProductCD','DeviceType','DeviceInfo','addr1']
        d=pd.read_csv(input_file(['train_transaction.csv']),usecols=['TransactionID','TransactionDT','isFraud','card1','ProductCD','addr1'])
        z=pd.read_csv(input_file(['train_identity.csv']),usecols=['TransactionID','DeviceType','DeviceInfo'])
        d=d.merge(z,on='TransactionID',how='left',validate='one_to_one'); del z
        d['day']=d.TransactionDT//86400; d['h']=(d.TransactionDT//3600)%24; d['t']=d.TransactionDT; d['y']=d.isFraud
        days=sorted(map(int,d.day.unique())); a=int(.6*len(days)); b=int(.8*len(days)); split=[days[:a],days[a:b],days[b:]]
    else: raise ValueError(dataset)
    d=d.sort_values('t',kind='stable').reset_index(drop=True)
    for k,src in zip(('c0','c1','c2','c3','c4'),roles):
        # Encode only categories, missing as its own explicit category. No use of numeric identifier values.
        d[k]=pd.factorize(d[src].astype('string').fillna('__MISSING__'),sort=True)[0].astype('int32')
    d=d[['c0','c1','c2','c3','c4','h','day','t','y']].copy(); d['y']=d.y.astype('uint8'); d['h']=d.h.astype('int32');
    return d,split,roles

def agg(d,s):
    # Entire unlabeled sampled day, same operation semantics as the census (no future labels).
    keys=['day']+s['keys']; g=d.groupby(keys,sort=False,observed=True,dropna=False)
    if s['op']=='count': return g['t'].transform('size').to_numpy(dtype=np.float32)  # size never uses label values
    if s['op']=='nunique': return g[s['target']].transform('nunique').to_numpy(dtype=np.float32)
    raise ValueError(s)

def transfer_main():
    journal=Journal(CFG['job'],CFG['plan_hash']); d,days,roles=load_real(CFG['dataset']);
    transfer_eval(d,days,roles,journal)

def transfer_eval(d,days,roles,journal,rounds=120):
    idx=[np.flatnonzero(d.day.isin(a).to_numpy()) for a in days]
    assert all(len(i)>100 and d.y.iloc[i].nunique()==2 for i in idx)
    assert all(d.t.iloc[idx[j]].max()<d.t.iloc[idx[j+1]].min() for j in (0,1))
    y=d.y.to_numpy(); yy=[y[i] for i in idx]; day=d.day.to_numpy(); base=d[['c1','c2','c3','c4','h']].to_numpy(dtype=np.float32)
    journal.put('data','split',roles=roles,n=[len(i) for i in idx],positives=[int(v.sum()) for v in yy],days=days,rounds=rounds)
    specs=CFG['specs']; ids=sorted(specs); cache=Path('/tmp')/('transfer_cols_'+CFG['plan_hash'][:10]+'_'+CFG['job']); cache.mkdir(exist_ok=True)
    def col(i):
        p=cache/(i+'.npy')
        if not p.exists():
            guard(); v=agg(d,specs[i]); tmp=p.with_suffix('.tmp.npy'); np.save(tmp,v); os.replace(tmp,p); del v
        return np.load(p,mmap_mode='r')
    def fit(sel,fold):
        guard(); tr,ev=idx[0],idx[fold]
        def mat(ii): return np.ascontiguousarray(np.column_stack([base[ii]]+[col(i)[ii] for i in sel]),dtype=np.float32)
        X=mat(tr); ds=lgb.Dataset(X,label=yy[0],categorical_feature=list(range(5)),free_raw_data=True)
        params=dict(objective='binary',metric='auc',learning_rate=.08,num_leaves=31,min_data_in_leaf=100,max_bin=63,feature_fraction=1.,bagging_fraction=1.,lambda_l2=5.,verbosity=-1,num_threads=min(4,os.cpu_count() or 2),seed=8451,deterministic=True,force_col_wise=True)
        m=lgb.train(params,ds,num_boost_round=rounds); p=m.predict(mat(ev),num_iteration=rounds); del ds,m,X
        return dict(auc=float(roc_auc_score(yy[fold],p)),blocks=block_auc(yy[fold],p,day[ev]))
    b=fit([],1); journal.put('dev_base','base',**b); scores={}
    # Compute DEV-only single-feature gains; holdout labels are not passed to training or selection.
    for i in ids:
        old=journal.done.get(('single',i))
        if old: scores[i]=old['delta']; continue
        r=fit([i],1); scores[i]=r['auc']-b['auc']; journal.put('single',i,auc=r['auc'],delta=scores[i]); gc.collect()
    rng=np.random.default_rng(15421); sample=np.sort(rng.choice(idx[0],min(20000,len(idx[0])),replace=False)); vec={i:np.asarray(col(i)[sample]).copy() for i in ids}; C,ix=corrmat(vec,ids); del vec
    selections={}
    # Equal unique candidate budgets and K within each matched group; freeze every selection before holdout fitting.
    for arm in CFG['arms']:
        pool=arm['pool']; k=CFG['k']; top=sorted(pool,key=lambda i:(-scores[i],i))[:k]; mmr=select(pool,scores,C,ix,k)
        selections[arm['id']]={'top':top,'mmr':mmr}
        journal.put('selection',arm['id'],top=top,mmr=mmr,top_diag=diagnostics(top,scores,C,ix),mmr_diag=diagnostics(mmr,scores,C,ix),replaced=k-len(set(top)&set(mmr)))
    btest=fit([],2); journal.put('holdout_base','base',**btest); fitted={}
    for arm in CFG['arms']:
        for rule,sel in selections[arm['id']].items():
            key=('stack',arm['id']+'/'+rule)
            if key in journal.done:continue
            # Same model seed and rounds, same raw baseline across all arms.
            keyfit=tuple(sorted(sel))
            if keyfit not in fitted: fitted[keyfit]=fit(keyfit,2)
            r=fitted[keyfit]; journal.put(*key,**r,delta=r['auc']-btest['auc']); gc.collect()
    journal.put('complete','done',n_arms=len(CFG['arms']))

NIGHT_EMBED_transfer_py
  cat > "$base/prepare.py" <<'NIGHT_EMBED_prepare_py'
import ast, hashlib, itertools, json, math, os, random, sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; BASE=Path(__file__).resolve().parent
K=('c0','c1','c2','c3','c4','h'); MODELS=('gpt-6.2-astra','claude-sonnet-5-5-default')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(s):return json.dumps(s,sort_keys=True,separators=(',',':'))
def fid(s):return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def dump(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def read(p):return json.loads(p.read_text())
def normalize(s):
    op=s['op']; assert op in ('count','nunique') and set(s)==({'op','keys','target'} if op=='nunique' else {'op','keys'})
    ks=s['keys']; assert 1<=len(ks)<=4 and len(set(ks))==len(ks) and set(ks)<=set(K)
    if op=='nunique':assert s['target'] in K and s['target'] not in ks
    return {**s,'keys':sorted(ks)}
def universe():
    for n in range(1,5):
        for keys in itertools.combinations(K,n):
            b={'keys':list(keys)}; yield normalize({**b,'op':'count'})
            for t in K:
                if t not in keys:yield normalize({**b,'op':'nunique','target':t})
def shape(s):return (s['op'],len(s['keys']),'h' in s['keys'],s.get('target')=='h')
def heuristic(s):
    ks=set(s['keys']); return {1:1,2:3,3:2,4:0}[len(ks)]+2-int('h' in ks)+3*('c0' in ks)+int('c1' in ks)+int('c4' in ks)+2*(s['op']=='nunique' and 'c0' in ks and s['target'] in ('c1','c4'))
def transfer_design(report):
    assert report['status']=='complete'; U={fid(s):s for s in universe()}; assert len(U)==236
    byshape=defaultdict(list)
    for i,s in sorted(U.items()):byshape[shape(s)].append(i)
    rng=random.Random(39124); arms=[]; groups=[]; selected_runs=[r for r in report['runs'] if r['arm']=='renamed_blind' and r['model'] in MODELS]
    assert len(selected_runs)==20 and {(r['model'],r['rep']) for r in selected_runs}==set(itertools.product(MODELS,range(10)))
    for j,r in enumerate(sorted(selected_runs,key=lambda x:(x['model'],x['rep']))):
        assert not r['errors'] and not r['missing_slots'] and r['unique']==30
        pool=sorted({fid(normalize(s)) for s in r['specs'] if s['op'] in ('count','nunique')}); assert len(pool)>=6 and set(pool)<=set(U)
        n=len(pool); counts=Counter(shape(U[i]) for i in pool); group=f'T{j+1:02d}'; a=[]
        def add(kind,ids):
            assert len(set(ids))==n; id=group+'-'+kind; a.append(id);arms.append(dict(id=id,group=group,kind=kind,pool=sorted(ids),model=r['model'],rep=r['rep']))
        add('llm',pool)
        for k in range(2):
            ids=[]
            for sh,c in sorted(counts.items()):ids.extend(rng.sample(byshape[sh],c))
            assert Counter(shape(U[i]) for i in ids)==counts;add(f'null{k}',ids)
        # Fixed semantic heuristic from the previous mapping protocol; no label-derived rankings.
        ids=sorted(U,key=lambda i:(-heuristic(U[i]),rng.random(),i))[:n];add('heuristic',ids)
        groups.append(dict(id=group,arms=a,budget=n))
    ids={i for a in arms for i in a['pool']}; return dict(arms=arms,groups=groups,specs={i:U[i] for i in sorted(ids)},k=6,universe=len(U))
def td_design(plan):
    by={a['id']:a for a in plan['arms']}; scores=plan['dev_scores']; specs=plan['specs']; arms=[]; groups=[]
    assert plan['stack_size']==10 and plan['train_seeds']==[0]
    for g in plan['groups']:
        if g['id'].startswith('H1-'):
            # Use first originally generated control, regardless of previous outcome. Pair re-evaluation.
            ids=[i for i in g['arms'] if i.endswith('-llm') or i.endswith('-null0')]; assert len(ids)==2
        elif g['id'].startswith('H2-'):ids=g['arms']
        else:raise ValueError(g['id'])
        groups.append(dict(id=g['id'],arms=ids))
        # For H1 use the same shortlisted count on both sides, preserving the original equal budgets.
        n=min(20,min(len(by[i]['candidates']) for i in ids)); assert n>=10
        for i in ids:
            a=by[i]; pool=sorted(a['candidates'],key=lambda i:(-scores[i],i))[:n]
            assert pool[:10]==a['selected'] and len(set(pool))==n
            arms.append(dict(id=i,group=g['id'],kind=a['kind'],pool=pool,top=a['selected']))
    assert len(arms)==32
    ids={i for a in arms for i in a['pool']}; assert all(not(specs[i]['op']=='lag' and specs[i]['mode']=='next') for i in ids)
    return dict(arms=arms,groups=groups,specs={i:specs[i] for i in sorted(ids)},scores={i:float(scores[i]) for i in sorted(ids)})
def strip_main(src):
    lines=src.splitlines(keepends=True)
    for n in reversed(ast.parse(src).body):
        if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test) and '__main__' in ast.unparse(n.test):del lines[n.lineno-1:n.end_lineno]
    return ''.join(lines)
def main():
    sources=['data/confirmation_plan.json','results/confirmation/report.json','results/census-mapping-v2/report.json','legacy/census_runner.py','legacy/kernel-metadata.json','scripts/worker.py']
    for name in sources:assert (ROOT/name).is_file(),f'Missing {name}; collect completed experiments first'
    t=read(ROOT/sources[0]); cr=read(ROOT/sources[1]); assert cr['plan_hash']==sha(ROOT/sources[0]) and cr['status']['full_done']==cr['status']['full_expected']==114
    td=td_design(t); tr=transfer_design(read(ROOT/sources[2])); hosts=int(os.environ.get('GPU_HOSTS','2'));assert hosts in (0,2)
    configs=[dict(job='td-dev',day='2017-11-09',**td),dict(job='td-nov7',day='2017-11-07',**td),dict(job='avazu',dataset='avazu',**tr),dict(job='ieee',dataset='ieee',**tr)]
    plan=dict(version=1,source_hashes={s:sha(ROOT/s) for s in sources},configs=configs,selection=dict(penalty=.5,td_shortlist=20,td_k=10,transfer_k=6,correlation_rows=20000),notes='TD both days seen, exploratory paired refits. Avazu/IEEE independent chronological validation and holdout; frozen transferred renamed-blind pools restricted to count/nunique; no new LLM calls. Full-day unlabeled sampled-batch aggregation, not online.',gpu_hosts=hosts)
    pp=BASE/'plan.json';dump(pp,plan); ph=sha(pp); meta=read(ROOT/sources[4]); user=os.environ.get('KUSER') or meta['id'].split('/')[0]; assert user
    src=strip_main((ROOT/sources[3]).read_text()); worker=strip_main((ROOT/sources[5]).read_text()); common=(BASE/'common.py').read_text();
    ks=[]; competitions={'td-dev':'talkingdata-adtracking-fraud-detection','td-nov7':'talkingdata-adtracking-fraud-detection','avazu':'avazu-ctr-prediction','ieee':'ieee-fraud-detection'}
    for j,c in enumerate(configs):
        job=c['job']; slug=f'blind-night-{ph[:8]}-{job}'; rel=f'kaggle/{slug}'; dest=ROOT/rel;dest.mkdir(parents=True,exist_ok=True)
        md={**meta,'id':f'{user}/{slug}','title':slug,'code_file':'run.py','language':'python','kernel_type':'script','is_private':True,'enable_gpu':bool(hosts and j>=2),'enable_tpu':False,'enable_internet':False,'competition_sources':[competitions[job]],'dataset_sources':[],'kernel_sources':[]}
        dump(dest/'kernel-metadata.json',md)
        text=(src+'\n'+worker+'\n' if job.startswith('td-') else '')+common+'\n'+(BASE/('td.py' if job.startswith('td-') else 'transfer.py')).read_text()+'\nCFG='+repr({**c,'plan_hash':ph})+'\nif __name__=="__main__": '+('td_main()' if job.startswith('td-') else 'transfer_main()')+'\n'
        compile(text,str(dest/'run.py'),'exec');(dest/'run.py').write_text(text)
        ks.append(dict(job=job,slug=slug,id=md['id'],path=rel,gpu=md['enable_gpu'],competition=competitions[job])); print(job,'features',len(c['specs']),'arms',len(c['arms']),'GPU host / CPU training' if md['enable_gpu'] else 'CPU host')
    dump(BASE/'kernels.json',ks)
    files=[BASE/n for n in ('prepare.py','common.py','td.py','transfer.py','analyze.py','PROTOCOL.md','plan.json','kernels.json')]+[ROOT/k['path']/n for k in ks for n in ('run.py','kernel-metadata.json')]
    dump(BASE/'integrity.json',{str(p.relative_to(ROOT)):sha(p) for p in files})
    print('Frozen plan',ph)
if __name__=='__main__':main()

NIGHT_EMBED_prepare_py
  cat > "$base/analyze.py" <<'NIGHT_EMBED_analyze_py'
import json, statistics as st, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; BASE=Path(__file__).resolve().parent; OUT=ROOT/'results/night-replication-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(xs):return st.mean(xs)
def desc(xs):return dict(n=len(xs),mean=mean(xs),median=st.median(xs),min=min(xs),max=max(xs),wins=sum(x>0 for x in xs)) if xs else None

def main():
    plan=json.loads((BASE/'plan.json').read_text()); ph=sha(BASE/'plan.json'); kernels=json.loads((BASE/'kernels.json').read_text()); report=dict(plan_hash=ph,status='complete',jobs={},notes=['All effects descriptive. TD Nov7 and Nov9 have both been inspected before this follow-up; not fresh confirmation. New temporal test folds are fresh only if not previously explored.','Transfer is of fixed renamed-blind count/nunique proposals, not dataset-specific prompting; daily full-batch unlabeled statistics, not online.','Equal candidate budgets within each group; same scoring and training per arm. Proposal groups, datasets and time blocks are not independent model replicates. No significance claims.','Rank/missingness correlation is a proxy for redundancy, not conditional predictive dependence. MMR penalty fixed at 0.5. No leaderboard submissions.'])
    for c,k in zip(plan['configs'],kernels):
        job=c['job']; assert job==k['job']; p=OUT/'workers'/k['slug']/'night_results.jsonl'; rows={}; errors=[]
        if p.exists():
            for line in p.read_text().splitlines():
                r=json.loads(line);assert r['plan_hash']==ph and r['job']==job
                key=(r['kind'],r['id']);assert key not in rows or rows[key]==r;rows[key]=r
        by={a['id']:a for a in c['arms']}; expected={('stack',i+'/'+rule) for i in by for rule in ('top','mmr')}|{('selection',i) for i in by}
        basekind='baseline' if job.startswith('td-') else 'holdout_base'; expected.add((basekind,'base'));expected.add(('complete','done'))
        if not job.startswith('td-'):expected|={('single',i) for i in c['specs']}|{('dev_base','base'),('data','split')}
        missing=sorted(expected-set(rows)); entry=dict(status='partial' if missing else 'complete',done=len(expected)-len(missing),expected=len(expected),missing=missing)
        report['jobs'][job]=entry
        if missing:report['status']='partial';continue
        base=rows[basekind,'base']; entry['baseline']=base; pairs=[]
        def auc(i,rule):return rows['stack',i+'/'+rule]['auc']
        def gain(i):return auc(i,'mmr')-auc(i,'top')
        def di(i,rule):return rows['selection',i][rule+'_diag']['mean_abs_rank_or_missing_corr']
        def block(i,rule,b):return rows['stack',i+'/'+rule]['blocks'].get(b)
        for g in c['groups']:
            ids=g['arms']; llm=[i for i in ids if i.endswith('-llm')]
            if not llm:continue
            l=llm[0]; nulls=[i for i in ids if '-null' in i]; assert nulls
            top=auc(l,'top')-mean([auc(i,'top') for i in nulls]); mmr=auc(l,'mmr')-mean([auc(i,'mmr') for i in nulls]);
            pair=dict(group=g['id'],model=by[l].get('model'),top_advantage=top,mmr_advantage=mmr,difference_in_differences=mmr-top,llm_mmr_gain=gain(l),random_mmr_gain=mean([gain(i) for i in nulls]),llm_redundancy_change=di(l,'mmr')-di(l,'top'),random_redundancy_change=mean([di(i,'mmr')-di(i,'top') for i in nulls]),llm_top_gain=auc(l,'top')-base['auc'],llm_stack_gain=auc(l,'mmr')-base['auc'])
            heur=[i for i in ids if i.endswith('-heuristic')]
            if heur:
                h=heur[0];pair['top_vs_heuristic']=auc(l,'top')-auc(h,'top');pair['mmr_vs_heuristic']=auc(l,'mmr')-auc(h,'mmr')
            blocks={}
            for b in base['blocks']:
                vals=[block(i,rule,b) for i in [l]+nulls for rule in ('top','mmr')]
                if any(x is None for x in vals):continue
                blocks[b]=(block(l,'mmr',b)-block(l,'top',b))-mean([block(i,'mmr',b)-block(i,'top',b) for i in nulls])
            pair['block_did']=blocks;pairs.append(pair)
        keys=('top_advantage','mmr_advantage','difference_in_differences','llm_mmr_gain','random_mmr_gain','llm_redundancy_change','random_redundancy_change','llm_top_gain','llm_stack_gain','top_vs_heuristic','mmr_vs_heuristic')
        entry['contrasts']={f:desc([p[f] for p in pairs if f in p]) for f in keys if any(f in p for p in pairs)};entry['pairs']=pairs
        entry['block_mean_did']={b:mean([p['block_did'][b] for p in pairs if b in p['block_did']]) for b in sorted({b for p in pairs for b in p['block_did']},key=int)}
        if job.startswith('td-'):
            w=[i for i in by if i.startswith('H2-within')];m=[i for i in by if i.startswith('H2-mixed')]
            entry['H2_mixed_minus_within']={r:mean([auc(i,r) for i in m])-mean([auc(i,r) for i in w]) for r in ('top','mmr')}
        else:
            entry['data']=rows['data','split']; entry['dev_base']=rows['dev_base','base']; ds={i:rows['single',i]['delta'] for i in c['specs']}
            # Discovery efficiency on development scores; separate from held-out stacks.
            contrasts=[]
            for g in c['groups']:
                l,*rest=g['arms'];ns=[i for i in rest if '-null' in i]
                def top5(i):return mean(sorted((ds[j] for j in by[i]['pool']),reverse=True)[:5])
                contrasts.append(top5(l)-mean([top5(i) for i in ns]))
            entry['dev_top5_single_advantage']=desc(contrasts)
        entry['selections']={i:rows['selection',i] for i in by};entry['stacks']={i+'/'+r:rows['stack',i+'/'+r] for i in by for r in ('top','mmr')}
        print(job,json.dumps({f:round(v['mean'],7) for f,v in entry['contrasts'].items()},indent=2))
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{'status':v['status'],'done':v['done'],'expected':v['expected']} for k,v in report['jobs'].items()},indent=2))
if __name__=='__main__':main()

NIGHT_EMBED_analyze_py
  cat > "$base/PROTOCOL.md" <<'NIGHT_EMBED_PROTOCOL_md'
# Redundancy and real-world transfer (overnight replication v1)

Four remote workers. No new LLM inference. No tuning after seeing new test results. Freeze this plan, exact proposal pools, code, input checksums and notebook metadata before launch. Existing experiments remain unchanged.

**TalkingData**: two separate day-specific full-track LightGBM refits, identical original loader, expanded feature semantics, negative sampling, training and evaluation. Nov 7 and Nov 9 have both been examined previously: exploratory mechanism follow-up, not a fresh test. Within each of 12 original paired groups use the LLM arm and preassigned first matched control (null0); add eight original H2 arms as secondary. Within each arm retain top 20 (or available matched budget) candidate features by frozen DEV proxy gain, compare top 10 against ten selected by maximal marginal relevance (MMR): min-max normalized single-feature score minus 0.5 times maximum absolute rank or missing-indicator correlation with selected features. Correlations use 20,000 unlabeled proxy training rows from that day's pre-ES portion; day-adaptive unsupervised selection is not fixed-feature cross-day transfer. No next lags, but numeric ID roll remains from original protocol. Refit both stacks with sorted feature columns and same seed. Primary mechanistic contrast: change in LLM-minus-null0 stack AUC under MMR relative to top selection; also show absolute gains, correlation changes and descriptive temporal-block contrasts. A positive MMR change alone does not establish redundancy causality.

**Avazu and IEEE-CIS**: two independent new tasks, restricted schema. Transfer fixed 20 renamed-blind proposal batches from completed census mapping (2 models x 10 blocks), count and nunique only. No new model prompting and no original DEV scores used for transfer rankings. Map c0..c4 to device_ip/app_id/device_id/device_model/site_id for Avazu; card1/ProductCD/DeviceType/DeviceInfo/addr1 for IEEE. h is hour of day (relative hour for IEEE). Raw baseline c1..c4 and h categorical; c0 used in engineered features, not raw. Counts and distinct counts operate on full unlabeled sampled day, not online. Avazu 2.5% seeded row sample of Oct 21-26 2014; train Oct21-23, DEV Oct24, test Oct25-26. IEEE transaction and identity left join, day groups relative to TransactionDT, first 60% days training, next 20% DEV, last 20% test. All rows retained for IEEE. Fixed LightGBM 120 rounds; no target encodings or tuning. Candidate pool is retained count/nunique subset of each prior 30-feature batch (14-19 candidates), two independently sampled exact structure-matched random pools preserving op/key width/h roles, one semantic heuristic pool (same size; fixed formula from mapping study). All single gains on DEV; select top 6 and MMR 6 for each pool. Use earlier training period for correlation estimates; freeze all selections before test predictions. Primary transfer contrast: LLM top-six versus average two matched-control top-six test AUC; secondary MMR contrast, difference-in-differences, heuristic comparison and DEV discovery efficiency. Each task's result stands separately, not a pooled generalization claim. These are limited-schema comparisons, not leaderboard models.

No independent replicate p-values; show exact effects and temporal-block diagnostics. Shared features and repeated prompts are dependent. Missing workloads reported, not silently dropped. MMR correlation does not capture all predictive redundancy. Dataset access requires user acceptance of Kaggle competition rules. GPU hosts run CPU LightGBM only; GPU availability may queue. Four workers have 8h soft guards; a single long operation may exceed the guard. No local model training, and submission CLI capped at 110 minutes. No GitHub push or Kaggle competition submission. Retry only a failed/deleted frozen worker after verifying status.

NIGHT_EMBED_PROTOCOL_md
  python3 "$base/prepare.py"
  mapfile -t frozen < <(python3 - "$base/integrity.json" <<'PY'
import json,sys
print('\n'.join(json.load(open(sys.argv[1]))))
PY
)
  git add -- "$base/integrity.json" "${frozen[@]}"
  git commit --only -m 'Freeze redundancy-aware selection and Avazu/IEEE transfer experiment' -- "$base/integrity.json" "${frozen[@]}"
  echo 'Frozen. No model fitting has run locally.'
}
verify() {
  python3 - "$base/integrity.json" <<'PY'
import json,hashlib,sys
from pathlib import Path
for p,h in json.load(open(sys.argv[1])).items():
    if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h: raise SystemExit('Frozen file changed: '+p)
PY
}
list_jobs() {
  python3 - "$base/kernels.json" <<'PY'
import json,sys
for k in json.load(open(sys.argv[1])):print(k['job'],k['id'],k['path'],k['slug'],sep='\t')
PY
}
push() {
  verify; mkdir -p "$out/launch"
  local failed=0
  while IFS=$'\t' read -r job id path slug; do
    if [[ -f "$out/launch/$job.attempted" ]]; then echo "Already attempted $job; use status, not repeated push."; continue; fi
    # A fresh hash-based name and launch marker avoid accidental overwriting/restarting remote jobs.
    date -Is > "$out/launch/$job.attempted"
    echo "Submitting $job: $id"
    if timeout 15m kaggle kernels push -p "$path" 2>&1 | tee "$out/launch/$job.log"; then
      date -Is > "$out/launch/$job.submitted"
    else
      echo "Push failed for $job; inspect log (competition access or CLI error). Other jobs will still submit." >&2
      failed=1
    fi
  done < <(list_jobs)
  echo 'Submission finished. You can shut down the laptop; remote jobs continue. No local polling.'
  return "$failed"
}
status() {
  verify
  while IFS=$'\t' read -r job id path slug; do
    echo "=== $job ==="; timeout 90s kaggle kernels status "$id" || true
  done < <(list_jobs)
}
collect() {
  verify
  while IFS=$'\t' read -r job id path slug; do
    mkdir -p "$out/workers/$slug"
    timeout 10m kaggle kernels output "$id" -p "$out/workers/$slug" || echo "Output unavailable: $job (will show as partial)" >&2
  done < <(list_jobs)
  python3 "$base/analyze.py"
}
retry() (
  verify; wanted=${1:?Specify job: td-dev, td-nov7, avazu, ieee}
  while IFS=$'\t' read -r job id path slug; do
    [[ $job == "$wanted" ]] || continue
    stat=$(timeout 90s kaggle kernels status "$id" 2>&1) || true
    echo "$stat"
    # Do not restart a running, queued, or completed job. Deleted jobs return permission/not-found errors.
    if grep -Eiq 'KernelWorkerStatus\.(COMPLETE|RUNNING|QUEUED|SCHEDULED|CANCEL_REQUESTED|PENDING)' <<<"$stat"; then echo 'Worker active/completed; refusing retry.'; exit 1; fi
    if ! grep -Eiq 'KernelWorkerStatus\.(ERROR|CANCEL_ACKNOWLEDGED|FAILED|CANCELLED)|not found|Cannot access kernel' <<<"$stat"; then echo 'Cannot verify failed/deleted state; inspect manually.'; exit 1; fi
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
    cp "$path/run.py" "$path/kernel-metadata.json" "$tmp/"
    if [[ ${RETRY_CPU:-0} == 1 ]]; then
      python3 - "$tmp/kernel-metadata.json" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);m=json.loads(p.read_text());m['enable_gpu']=False;m['enable_tpu']=False;p.write_text(json.dumps(m,indent=2)+'\n')
PY
    fi
    mkdir -p "$out/launch"
    date -Is > "$out/launch/$job.retry-attempted"
    timeout 15m kaggle kernels push -p "$tmp" 2>&1 | tee "$out/launch/$job.retry.log"
    exit 0
  done < <(list_jobs)
  echo "Unknown job: $wanted" >&2; exit 2
)
case "${1:-night}" in
  setup) setup;;
  push) push;;
  night) setup; push;;
  status) status;;
  collect) collect;;
  retry) retry "${2:-}";;
  *) echo 'Usage: bash run_replication_night.sh {night|setup|push|status|collect|retry JOB}'; exit 2;;
esac
