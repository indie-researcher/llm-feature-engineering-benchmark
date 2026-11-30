import os, time, gc, json, hashlib, gzip, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
START=time.monotonic()
KEYS=['c0','c1','c2','c3','c4']; SEEDS=[9317,9329]; LEVELS=['L0','L1','L2','L3']; K=3
CAPS=[100000,50000,90000]
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def fid(s):return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def guard():
    if time.monotonic()-START>7.5*3600:raise RuntimeError('7.5h soft guard; partial journal retained')
def find(names):
    for name in names:
        p=sorted(Path('/kaggle/input').rglob(name))
        if p:return p[0]
    raise FileNotFoundError(f'No input matching {names}; attach competition data')
def code(s):return pd.factorize(s.astype('string').fillna('__MISSING__'),sort=False)[0].astype('int32')
def prior(d,s):
    # d sorted by time, ties excluded. No target labels consulted.
    keys=s['keys'];g=d.groupby(keys,sort=False,observed=True,dropna=False)
    if s['op']=='count':x=g.cumcount()
    elif s['op']=='nunique':
        first=(~d.duplicated(keys+[s['target']])).astype('int32')
        x=first.groupby([d[k] for k in keys],sort=False,dropna=False).cumsum()-first
    else:raise ValueError(s)
    return x.groupby([d[k] for k in keys]+[d['time']],sort=False,dropna=False).transform('first').to_numpy(dtype='float32')
def gap(d,keys):
    a=d[keys+['time']].drop_duplicates(); p=a.groupby(keys,sort=False,dropna=False)['time'].diff()
    a=a.assign(gap=p);return d[keys+['time']].merge(a,on=keys+['time'],how='left',sort=False,validate='many_to_one').gap.to_numpy(dtype='float32')
def tests():
    d=pd.DataFrame({'c0':[1,1,1,1,2,1],'c1':[3,4,3,5,4,6],'time':[0,0,1,2,2,4]})
    for s,expected in [(dict(op='count',keys=['c0']),[0,0,2,3,0,4]),(dict(op='nunique',keys=['c0'],target='c1'),[0,0,2,2,0,3])]:
        np.testing.assert_array_equal(prior(d,s),expected)
        for n in (2,4,5):np.testing.assert_array_equal(prior(d.iloc[:n],s),prior(d,s)[:n])
    np.testing.assert_allclose(gap(d,['c0']),[np.nan,np.nan,1,1,np.nan,2],equal_nan=True)
    # Weighted pair-count matrix reconstructs exact pooled AUC, including ties.
    y=np.array([0,1,0,1,0,1]);p=np.array([.1,.4,.4,.6,.7,.7]);b=np.array([0,0,1,1,2,2]);u,pp,nn=auc_parts(y,p,b,[0,1,2]);np.testing.assert_allclose(np.sum(u)/(sum(pp)*sum(nn)),roc_auc_score(y,p))
    print('CAUSAL_AND_AUC_TESTS_OK',flush=True)
def sample_read(f,kwargs,rate,seed,filter_fn=None):
    rng=np.random.default_rng(seed);parts=[];n=0
    for ch in pd.read_csv(f,chunksize=250000,**kwargs):
        guard(); ordinal=np.arange(n,n+len(ch),dtype=np.int64); n+=len(ch)
        keep=rng.random(len(ch))<rate
        if filter_fn is not None:keep &= np.asarray(filter_fn(ch))
        if keep.any():
            v=ch.loc[keep].copy();v['_row']=ordinal[keep];parts.append(v)
        if filter_fn is not None and CFG['job']=='td' and ch.click_time.iloc[-1]>='2017-11-09 00:00:00':break
    if not parts:raise ValueError('Empty sample')
    return pd.concat(parts,ignore_index=True),n

def load():
    j=CFG['job'];
    if j=='td':
        roles=['ip','app','device','os','channel']; f=find(['train.csv']); d,n=sample_read(f,dict(usecols=roles+['click_time','is_attributed'],dtype={'ip':'uint32','app':'uint16','device':'uint16','os':'uint16','channel':'uint16','is_attributed':'uint8'}),.06,9301,lambda ch:(ch.click_time>='2017-11-08 08:00:00')&(ch.click_time<'2017-11-08 16:00:00'))
        d['time']=pd.to_datetime(d.pop('click_time')).to_numpy(dtype='datetime64[s]').astype('int64');d['hour']=(d.time//3600)%24;d['y']=d.pop('is_attributed');d['period']=d.hour; raw=roles+['hour'];cat=set(raw);splits=[list(range(8,12)),[12,13],[14,15]]; d['block']=(d.time//600).astype('int64'); desc='Nov8 08-12 / 12-14 / 14-16; previously inspected day'
    elif j=='avazu':
        roles=['device_ip','app_id','device_id','device_model','site_id']; f=find(['train.gz','train.csv.gz','train.csv']); d,n=sample_read(f,dict(dtype='string'),.025,9302)
        h=d.pop('hour').astype('int32'); day=h//100;d['hour']=h%100;d['time']=(day-141021)*24+d.hour;d['period']=day;d['block']=day;d['y']=d.pop('click').astype('uint8');raw=[c for c in d if c not in {'id','_row','time','period','block','y'}];cat=set(raw);splits=[list(range(141021,141026)),[141026,141027],[141028,141029,141030]];desc='Oct21-25 / 26-27 / 28-30; previously inspected'
    elif j=='ieee':
        roles=['card1','ProductCD','DeviceType','DeviceInfo','addr1'];d=pd.read_csv(find(['train_transaction.csv']),low_memory=False);z=pd.read_csv(find(['train_identity.csv']),low_memory=False);d=d.merge(z,on='TransactionID',how='left',validate='one_to_one');del z;n=len(d);d['_row']=np.arange(n);d['time']=d.pop('TransactionDT').astype('int64');d['hour']=(d.time//3600)%24;d['period']=d.time//86400;d['block']=d.period//7;d['y']=d.pop('isFraud').astype('uint8');raw=[c for c in d if c not in {'TransactionID','_row','time','period','block','y'}];cat={c for c in raw if not pd.api.types.is_numeric_dtype(d[c]) or c.startswith(('card','addr')) or c=='hour'};days=sorted(map(int,d.period.unique()));a=int(.6*len(days));b=int(.8*len(days));splits=[days[:a],days[a:b],days[b:]];desc='chronological 60/20/20 days; previously inspected'
    elif j=='criteo':
        f=find(['train.txt','train.csv','train.txt.gz','train.csv.gz']);op=gzip.open if f.suffix=='.gz' else open
        with op(f,'rt',encoding='utf-8-sig') as h: line=h.readline().strip('\n\r')
        sep='\t' if line.count('\t')==39 else ',' if line.count(',')==39 else None
        if sep is None:raise ValueError('Unrecognized Criteo 40-column format')
        header=None if line.split(sep)[0].strip('"') in ('0','1') else 0
        raw=[f'I{i}' for i in range(1,14)]+[f'C{i}' for i in range(1,27)];roles=[f'C{i}' for i in range(1,6)];cat={f'C{i}' for i in range(1,27)}
        d,n=sample_read(f,dict(sep=sep,header=header,names=['y']+raw,dtype={c:'string' for c in raw}),.025,9303)
        d['y']=d.y.astype('uint8');d['time']=d['_row'];d['period']=np.minimum(4,d.time*5//n);d['block']=np.minimum(49,d.time*50//n);splits=[[0,1,2],[3],[4]];desc='chronological row order 60/20/20; no timestamps, 10 equal ordinal test blocks; new to this project if not previously inspected'
    else:raise ValueError(j)
    d=d.sort_values(['time','_row'],kind='stable').reset_index(drop=True); assert set(d.y.unique())=={0,1}; assert all(c in raw for c in roles)
    for c,r in zip(KEYS,roles):d[c]=code(d[r]);
    idx=[];rng=np.random.default_rng(9304)
    for s,cap in zip(splits,CAPS):
        ix=np.flatnonzero(d.period.isin(s));idx.append(np.sort(rng.choice(ix,min(cap,len(ix)),replace=False)))
    # Label-blind uniform subsampling; no case-control distortion in log loss.
    ii=np.concatenate(idx); assert all(len(i)>100 and d.y.iloc[i].nunique()==2 for i in idx); assert all(d.time.iloc[idx[i][-1]]<d.time.iloc[idx[i+1][0]] for i in (0,1))
    y=d.y.to_numpy(dtype='uint8')[ii];blocks=d.block.to_numpy()[ii];small=d[KEYS+['time']].copy()
    weakcols=KEYS[1:]+(['hour'] if 'hour' in raw else []);weak=d[weakcols].iloc[ii].to_numpy(dtype='float32'); wc=list(range(len(weakcols)))
    rr=[];rc=[]; extra=[]
    for c in raw:
        if c in cat:
            rc.append(len(rr));v=code(d[c]);rr.append(v[ii]);
            if c not in roles and c!='hour' and len(extra)<8:
                x=pd.DataFrame({'x':v,'time':d.time});extra.append(prior(x,dict(op='count',keys=['x']))[ii])
        else:rr.append(pd.to_numeric(d[c].iloc[ii],errors='coerce').to_numpy(dtype='float32'))
    rich=np.column_stack(rr).astype('float32');rich[~np.isfinite(rich)]=np.nan;del rr
    meta=dict(job=j,roles=roles,raw_columns=raw,split_description=desc,fold_values=splits,source_rows_read=n,context_rows=len(d),fold_n=list(map(len,idx)),positives=[int(d.y.iloc[i].sum()) for i in idx],train_max_time=int(d.time.iloc[idx[0][-1]]),valid_min_time=int(d.time.iloc[idx[1][0]]),valid_max_time=int(d.time.iloc[idx[1][-1]]),test_min_time=int(d.time.iloc[idx[2][0]]),extra_raw_counts=len(extra))
    del d;gc.collect();return y,blocks,idx,small,ii,weak,wc,rich,rc,extra,meta

def auc_parts(y,p,b,levels):
    # U[i,j] = wins + half ties for positives in block i vs negatives in block j.
    pos=[p[(b==z)&(y==1)] for z in levels];neg=[np.sort(p[(b==z)&(y==0)]) for z in levels];u=np.zeros((len(levels),len(levels)))
    for i,pp in enumerate(pos):
        for j,nn in enumerate(neg):u[i,j]=.5*np.sum(np.searchsorted(nn,pp,'left')+np.searchsorted(nn,pp,'right'))
    return u,[len(x) for x in pos],[len(x) for x in neg]
class Journal:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.rows={}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r=json.loads(line);assert r['hash']==CFG['hash'] and r['job']==CFG['job'];k=(r['kind'],r['id']);assert k not in self.rows;self.rows[k]=r
    def put(self,kind,id,**v):
        k=(kind,id);identity=dict(hash=CFG['hash'],job=CFG['job'],kind=kind,id=id)
        for field,value in identity.items():
            if field in v and v[field]!=value:raise ValueError('Journal metadata conflict: '+field)
        r={**v,**identity}
        if k in self.rows:assert self.rows[k]==r;return self.rows[k]
        with self.path.open('a') as f:f.write(canon(r)+'\n');f.flush();os.fsync(f.fileno())
        self.rows[k]=r;return r

def evaluate(data,j,rounds=80):
    y,b,idx,small,ii,weak,wc,rich,rc,extra,meta=data;ns=list(map(len,idx));a=ns[0];z=a+ns[1];sl=[slice(0,a),slice(a,z),slice(z,sum(ns))];levels=sorted(map(int,np.unique(b[sl[2]])))
    # Baseline ladder: only add columns; no exact candidate duplication.
    common=[prior(small,s)[ii] for s in CFG['base_specs']];more=[gap(small,k)[ii] for k in [[x] for x in KEYS]+[['c0','c1'],['c0','c4'],['c1','c4']]]+extra
    base={'L0':weak,'L1':rich,'L2':np.column_stack([rich]+common),'L3':np.column_stack([rich]+common+more)};cats={'L0':wc,**{l:rc for l in LEVELS[1:]}}
    cols={}
    for i,s in sorted(CFG['specs'].items()):guard();cols[i]=prior(small,s)[ii]
    assert not set(CFG['specs'])&{fid(s) for s in CFG['base_specs']};del small;gc.collect()
    j.put('data','split',**meta,baseline_width={l:base[l].shape[1] for l in LEVELS},test_blocks=levels,baseline_specs=CFG['base_specs'],candidate_n=len(cols),rounds=rounds,software=dict(lightgbm=lgb.__version__,numpy=np.__version__,pandas=pd.__version__))
    def fit(l,ids,fold,seed):
        ids=sorted(set(ids));ident=fid([l,ids,fold,seed]);old=j.rows.get(('fit',ident))
        if old:return old
        guard();start=time.monotonic();
        def mat(s):return np.ascontiguousarray(np.column_stack([base[l][s]]+[cols[i][s] for i in ids]) if ids else base[l][s],dtype='float32')
        ds=lgb.Dataset(mat(sl[0]),label=y[sl[0]],categorical_feature=cats[l],free_raw_data=True)
        params=dict(objective='binary',metric='auc',learning_rate=.08,num_leaves=31,min_data_in_leaf=80,max_bin=63,lambda_l2=5.,verbosity=-1,num_threads=min(4,os.cpu_count() or 2),seed=seed,bagging_seed=seed,feature_fraction_seed=seed,data_random_seed=seed,bagging_fraction=.85,bagging_freq=1,feature_fraction=.85,deterministic=True,force_col_wise=True)
        m=lgb.train(params,ds,num_boost_round=rounds);p=m.predict(mat(sl[fold]),num_threads=params['num_threads']);yy=y[sl[fold]];bb=b[sl[fold]]
        x=dict(level=l,ids=ids,fold=fold,seed=seed,auc=float(roc_auc_score(yy,p)),logloss=float(log_loss(yy,p,labels=[0,1])),seconds=round(time.monotonic()-start,4),prediction_sha=hashlib.sha256(p.tobytes()).hexdigest())
        if fold==2:
            u,pp,nn=auc_parts(yy,p,bb,levels);assert abs(u.sum()/(sum(pp)*sum(nn))-x['auc'])<1e-10;x.update(u=u.tolist(),pos=pp,neg=nn)
        r=j.put('fit',ident,**x);del m,ds;return r
    # Selection across every arm/level, sealed before any test fit.
    selected={};valcost={};seed=SEEDS[0]
    for l in LEVELS:
        v0=fit(l,[],1,seed);scores={i:fit(l,[i],1,seed) for i in sorted(cols)}
        for arm in CFG['arms']:
            aid=arm['id'];pool=arm['pool'];rank=sorted(pool,key=lambda i:(-scores[i]['auc'],i));selected.setdefault(aid,{})[l]=rank[:K]
            valcost.setdefault(aid,{})[l]=dict(n_fits=len(pool),fit_seconds=sum(scores[i]['seconds'] for i in pool),mean_top3_val_gain=float(np.mean([scores[i]['auc']-v0['auc'] for i in rank[:K]])))
        print('selection',l,'baseline',v0['auc'],flush=True)
    j.put('sealed','all',selected=selected,validation_cost=valcost,digest=fid(selected))
    for l in LEVELS:
        for seed in SEEDS:
            f=fit(l,[],2,seed);j.put('baseline',f'{l}/{seed}',ref=f['id'])
        for arm in CFG['arms']:
            aid=arm['id'];fixed=selected[aid]['L0'];reranked=selected[aid][l];
            for seed in SEEDS:
                for rule,ids in [('fixed',fixed),('reranked',reranked)]:
                    f=fit(l,ids,2,seed);j.put('stack',f'{aid}/{l}/{rule}/{seed}',ref=f['id'])
            # Primary individual metric is out-of-sample, same L0-selected candidates at each level.
            for i in fixed:
                f=fit(l,[i],2,SEEDS[0]);j.put('single',f'{aid}/{l}/{i}',ref=f['id'])
        print('test complete',l,flush=True)
    j.put('complete','done',n_arms=len(CFG['arms']))

def main():
    print('SATURATION_JOURNAL_FIX_V2',CFG['job'],CFG['hash'],flush=True)
    tests();j=Journal('/kaggle/working/saturation.jsonl');evaluate(load(),j,CFG['rounds'])
