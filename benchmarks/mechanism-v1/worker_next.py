# Embedded into each frozen Kaggle worker. No local model fitting.
import gc, hashlib, itertools, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

START=time.monotonic()
KEYS=['c0','c1','c2','c3','c4','h']
SEEDS=[8451,8452]
CAPS=[180000,90000,150000]

def guard():
    if time.monotonic()-START>7.5*3600:
        raise RuntimeError('7.5 hour soft guard reached; incomplete journal retained')
def canon(s): return json.dumps(s,sort_keys=True,separators=(',',':'))
def fid(s): return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def base_specs(td):
    op='cumcount' if td else 'count'
    return [dict(op=op,keys=k) for k in [['c0'],['c0','c1'],['c0','c4'],['c1','c4'],['c0','h']]]+[dict(op='nunique',keys=['c0'],target='c1')]
def input_file(names):
    for n in names:
        p=sorted(Path('/kaggle/input').rglob(n))
        if p:return p[0]
    raise FileNotFoundError(str(names))
def encode(s):
    return pd.factorize(s.astype('string').fillna('__MISSING__'),sort=True)[0].astype(np.float32)
def choose(y, ix, cap, seed):
    # Fixed case-control sampling, shared across arms; all positives unless > cap/2.
    rng=np.random.default_rng(seed); p=ix[y[ix]==1]; n=ix[y[ix]==0]
    if len(ix)<=cap:return ix
    if len(p)>cap//2:p=rng.choice(p,cap//2,replace=False)
    n=rng.choice(n,min(len(n),cap-len(p)),replace=False)
    return np.sort(np.r_[p,n])
def agg(d,s):
    g=d.groupby(['day']+s['keys'],sort=False,observed=True,dropna=False)
    if s['op']=='count':return g['t'].transform('size').to_numpy(dtype=np.float32)
    if s['op']=='nunique':return g[s['target']].transform('nunique').to_numpy(dtype=np.float32)
    raise ValueError(s)

def load_td():
    global WINDOW_DAY,DAY_START_ROW
    unit_tests(); WINDOW_DAY=CFG['day']
    if WINDOW_DAY=='2017-11-07':DAY_START_ROW=0
    W=get_window(Path('/tmp/mechanism_windows')); y=W['y']; t=W['t'];
    # 08-12 train, 12-13 selection, 13-15 test; same event context across all arms.
    raw_idx=[np.flatnonzero((t>=a*3600)&(t<b*3600)) for a,b in [(0,4),(4,5),(5,7)]]
    idx=[choose(y,i,c,2000+j) for j,(i,c) in enumerate(zip(raw_idx,CAPS))]
    ii=np.concatenate(idx); weak=np.column_stack([W[k][ii] for k in ['c1','c2','c3','c4','h']]).astype(np.float32)
    rich=np.column_stack([W[k][ii] for k in KEYS]).astype(np.float32)
    rich=np.column_stack([rich,(t[ii]%3600)/60]).astype(np.float32)
    return y[ii],t[ii]//600,idx,weak,rich,list(range(5)),list(range(6)),lambda s:new_compute(s,W)[ii],dict(raw_columns=['c0','c1','c2','c3','c4','h','minute_in_hour'],folds=['08-12','12-13','13-15'],full_context_n=len(y),raw_fold_n=list(map(len,raw_idx)))

def load_real(dataset):
    if dataset=='avazu':
        roles=['device_ip','app_id','device_id','device_model','site_id']; rng=np.random.default_rng(745012); chunks=[]
        f=input_file(['train.gz','train.csv.gz','train.csv'])
        # Keep all raw predictors except row ID; sample by row before any label use.
        for ch in pd.read_csv(f,dtype='string',chunksize=500000):
            guard(); h=ch.hour.astype('int32'); day=h//100
            keep=(day>=141021)&(day<=141030)&(rng.random(len(ch))<.025)
            if keep.any():chunks.append(ch.loc[keep].copy())
        d=pd.concat(chunks,ignore_index=True); del chunks
        d['t']=d.hour.astype('int32'); d['day']=d.t//100; d['h']=d.t%100; d['y']=d.click.astype('uint8')
        assert set(d.day.unique())==set(range(141021,141031))
        days=[list(range(141021,141026)),[141026,141027],[141028,141029,141030]]
        raw=[c for c in d if c not in {'id','click','hour','t','day','h','y'}]
        categorical=set(raw)
    else:
        roles=['card1','ProductCD','DeviceType','DeviceInfo','addr1']
        d=pd.read_csv(input_file(['train_transaction.csv']),low_memory=False); z=pd.read_csv(input_file(['train_identity.csv']),low_memory=False)
        d=d.merge(z,on='TransactionID',how='left',validate='one_to_one'); del z
        d['t']=d.TransactionDT.astype('int64');d['day']=d.t//86400;d['h']=(d.t//3600)%24;d['y']=d.isFraud.astype('uint8')
        days0=sorted(map(int,d.day.unique()));a=int(.6*len(days0));b=int(.8*len(days0));days=[days0[:a],days0[a:b],days0[b:]]
        raw=[c for c in d if c not in {'TransactionID','TransactionDT','isFraud','t','day','h','y'}]
        categorical={c for c in raw if not pd.api.types.is_numeric_dtype(d[c]) or c.startswith(('card','addr','id_')) and c not in {'id_01','id_02','id_05','id_06','id_09','id_10','id_11'}}
    d=d.sort_values('t',kind='stable').reset_index(drop=True)
    for k,c in zip(KEYS,roles):d[k]=encode(d[c]).astype('int32')
    y=d.y.to_numpy(); ri=[np.flatnonzero(d.day.isin(a).to_numpy()) for a in days]
    idx=[choose(y,i,c,2000+j) for j,(i,c) in enumerate(zip(ri,CAPS))];ii=np.concatenate(idx)
    weak=d[['c1','c2','c3','c4','h']].iloc[ii].to_numpy(dtype=np.float32)
    # Full raw baseline, no identifiers specific to individual rows or target encoding.
    # Factorize categoricals on all unlabeled rows; numeric columns retain missingness.
    rv=[]; cats=[]
    for c in raw:
        if c in categorical:
            cats.append(len(rv));rv.append(encode(d[c])[ii])
        else:rv.append(pd.to_numeric(d[c].iloc[ii],errors='coerce').to_numpy(dtype=np.float32))
    cats.append(len(rv));rv.append(d.h.to_numpy(dtype=np.float32)[ii]);rich=np.column_stack(rv);del rv
    rich[~np.isfinite(rich)]=np.nan
    small=d[KEYS+['day','t']].copy(); blocks=d.day.to_numpy()[ii] if dataset=='avazu' else d.day.to_numpy()[ii]//7
    meta=dict(raw_columns=raw+['h'],folds=days,full_context_n=len(d),raw_fold_n=list(map(len,ri)))
    del d;gc.collect()
    return y[ii],blocks,idx,weak,rich,list(range(5)),cats,lambda s:agg(small,s)[ii],meta

class Journal:
    def __init__(self):
        self.path=Path('/kaggle/working/mechanism.jsonl');self.path.parent.mkdir(parents=True,exist_ok=True);self.rows={}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r=json.loads(line);assert r['hash']==CFG['hash'] and r['job']==CFG['job'];self.rows[r['kind'],r['id']]=r
    def put(self,kind,id,**x):
        r=dict(hash=CFG['hash'],job=CFG['job'],kind=kind,id=id,**x); key=(kind,id)
        if key in self.rows:
            if self.rows[key]!=r:raise RuntimeError('Conflicting journal: '+str(key))
            return
        with self.path.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
        self.rows[key]=r;print(kind,id,{k:v for k,v in x.items() if k in ('auc','delta','n','seconds')},flush=True)

def selections(pool,weak,rich,conditional,k=4,shortlist=8):
    w=sorted(pool,key=lambda i:(-weak[i],i));r=sorted(pool,key=lambda i:(-rich[i],i));anchor=r[0]; rest=r[1:shortlist]
    assert len(rest)>=k-1
    c=[anchor]+sorted(rest,key=lambda i:(-conditional[i],i))[:k-1]
    return w[:k],r[:k],c,anchor,rest

def evaluate(data,j):
    y,block,idx,weak,rich,wcat,rcat,compute,meta=data
    ns=list(map(len,idx));a,b=ns[0],sum(ns[:2]); folds=[slice(0,a),slice(a,b),slice(b,sum(ns))]
    assert all(np.unique(y[s]).size==2 for s in folds)
    td=CFG['job'].startswith('td-'); specs=CFG['specs']; bs=base_specs(td); baseids={fid(s) for s in bs}
    cols={}; allspec={**specs,**{fid(s):s for s in bs}}
    for i,s in sorted(allspec.items()):
        guard();v=np.asarray(compute(s),dtype=np.float32);assert len(v)==len(y);v[~np.isfinite(v)]=np.nan;cols[i]=v;gc.collect()
    rich=np.ascontiguousarray(np.column_stack([rich]+[cols[fid(s)] for s in bs]),dtype=np.float32)
    base={'weak':weak,'rich':rich};cats={'weak':wcat,'rich':rcat}
    j.put('data','split',**meta,n=ns,positives=[int(y[s].sum()) for s in folds],weak_width=weak.shape[1],rich_width=rich.shape[1],baseline_specs=bs,overlap=len(baseids&set(specs)),candidate_n=len(specs),rounds=CFG['rounds'])
    # Persist fit scores for auditable, deterministic reuse. No test rows used in selection.
    def fit(mode,ids,fold,seed):
        effective=tuple(sorted(set(ids)-(baseids if mode=='rich' else set())))
        k=canon([mode,effective,fold,seed]);ident=hashlib.sha256(k.encode()).hexdigest()[:24];old=j.rows.get(('fit',ident))
        if old:return old
        guard();start=time.monotonic()
        def mat(sl):return np.ascontiguousarray(np.column_stack([base[mode][sl]]+[cols[i][sl] for i in effective]),dtype=np.float32) if effective else np.ascontiguousarray(base[mode][sl])
        tr=mat(folds[0]); ds=lgb.Dataset(tr,label=y[folds[0]],categorical_feature=cats[mode],free_raw_data=True)
        params=dict(objective='binary',metric='auc',learning_rate=.08,num_leaves=31,min_data_in_leaf=80,max_bin=63,feature_fraction=1.,bagging_fraction=1.,lambda_l2=5.,verbosity=-1,num_threads=min(4,os.cpu_count() or 2),seed=seed,deterministic=True,force_col_wise=True)
        m=lgb.train(params,ds,num_boost_round=CFG['rounds']);p=m.predict(mat(folds[fold]),num_threads=params['num_threads']); yy=y[folds[fold]];bb=block[folds[fold]]
        auc=float(roc_auc_score(yy,p));blocks={str(int(z)):float(roc_auc_score(yy[bb==z],p[bb==z])) for z in np.unique(bb) if np.unique(yy[bb==z]).size==2}
        j.put('fit',ident,mode=mode,ids=list(effective),fold=fold,seed=seed,auc=auc,blocks=blocks,seconds=round(time.monotonic()-start,3));del m,ds,tr;gc.collect();return j.rows['fit',ident]
    seed=SEEDS[0]; wb=fit('weak',[],1,seed)['auc']; rb=fit('rich',[],1,seed)['auc'];ws={};rs={}
    for i in sorted(specs):
        ws[i]=fit('weak',[i],1,seed)['auc']-wb;rs[i]=fit('rich',[i],1,seed)['auc']-rb
        j.put('single',i,weak=ws[i],rich=rs[i])
    chosen={}
    for arm in CFG['arms']:
        pool=arm['pool'];r=sorted(pool,key=lambda i:(-rs[i],i));anchor=r[0];rest=r[1:8]
        anchor_auc=fit('rich',[anchor],1,seed)['auc'];conditional={i:fit('rich',[anchor,i],1,seed)['auc']-anchor_auc for i in rest}
        w,r,c,anchor,rest=selections(pool,ws,rs,conditional)
        chosen[arm['id']]=dict(weak_top=w,rich_weak_top=w,rich_top=r,rich_conditional=c,rich_anchor=[anchor])
        j.put('selection',arm['id'],chosen=chosen[arm['id']],anchor=anchor,shortlist=[anchor]+rest,conditional=conditional,single_weak={i:ws[i] for i in pool},single_rich={i:rs[i] for i in pool},logical_single_fits=2*len(pool),logical_conditional_fits=len(rest),conditional_minus_single=float(np.mean([conditional[i]-rs[i] for i in rest])))
    # No test prediction until ALL arms have been selected and journaled.
    j.put('sealed','all',digest=hashlib.sha256(canon(chosen).encode()).hexdigest(),n=len(chosen))
    for seed in SEEDS:
        for mode in base:
            z=fit(mode,[],2,seed);j.put('baseline',f'{mode}/{seed}',auc=z['auc'],blocks=z['blocks'])
        for arm in CFG['arms']:
            for rule,ids in chosen[arm['id']].items():
                mode='weak' if rule=='weak_top' else 'rich';z=fit(mode,ids,2,seed)
                j.put('stack',f'{arm["id"]}/{rule}/{seed}',auc=z['auc'],blocks=z['blocks'],effective=z['ids'])
    j.put('complete','done',n=len(chosen))

def main_next():
    j=Journal();data=load_td() if CFG['job'].startswith('td-') else load_real(CFG['job']);evaluate(data,j)
