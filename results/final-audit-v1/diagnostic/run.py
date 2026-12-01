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

CRITEO_URL='https://www.kaggle.com/datasets/mrkmakr/criteo-dataset'
def criteo_source():
    paths=sorted(Path('/kaggle/input').rglob('train.txt'))
    if len(paths)!=1:raise FileNotFoundError(f'Expected exactly one mounted train.txt, found {paths}')
    f=paths[0]; digest=hashlib.sha256()
    print('CRITEO_MIRROR_V4',CRITEO_URL,f,f.stat().st_size,flush=True)
    with f.open('rb') as h:
        while True:
            chunk=h.read(8*1024*1024)
            if not chunk:break
            guard();digest.update(chunk)
    print('CRITEO_TRAIN_SHA256',digest.hexdigest(),flush=True)
    return f,digest.hexdigest()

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
        f,source_sha=criteo_source();op=open
        with op(f,'rt',encoding='utf-8-sig') as h: line=h.readline().strip('\n\r')
        sep='\t' if line.count('\t')==39 else ',' if line.count(',')==39 else None
        if sep is None:raise ValueError('Unrecognized Criteo 40-column format')
        header=None if line.split(sep)[0].strip('"') in ('0','1') else 0
        raw=[f'I{i}' for i in range(1,14)]+[f'C{i}' for i in range(1,27)];roles=[f'C{i}' for i in range(1,6)];cat={f'C{i}' for i in range(1,27)}
        assert sep=='\t' and header is None, 'Expected original 40-column headerless TSV'
        d,n=sample_read(f,dict(sep=sep,header=header,names=['y']+raw,dtype={c:'string' for c in raw}),.025,9303)
        assert n==45840617, f'Unexpected Criteo training row count: {n}'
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
    if j=='criteo':meta.update(source_url=CRITEO_URL,source_train_sha256=source_sha)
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

CFG={'base_specs': [{'op': 'count', 'keys': ['c0']}, {'op': 'count', 'keys': ['c0', 'c1']}, {'op': 'count', 'keys': ['c0', 'c4']}, {'op': 'count', 'keys': ['c1', 'c4']}, {'op': 'nunique', 'keys': ['c0'], 'target': 'c1'}], 'specs': {'0096748ec17a46e59b506f60': {'op': 'count', 'keys': ['c0', 'c1', 'c2', 'c3']}, '01d0f7c99d9c1c5811bd8b58': {'op': 'nunique', 'keys': ['c4'], 'target': 'c2'}, '02eef80d29113b6b3271f6fe': {'op': 'count', 'keys': ['c2']}, '0843bd894f108b6a39ff9f98': {'op': 'count', 'keys': ['c0', 'c1', 'c2', 'c4']}, '08b13c6717157c147d5e61e0': {'op': 'nunique', 'keys': ['c1', 'c3', 'c4'], 'target': 'c2'}, '0922eb8670c52a8055edaefb': {'op': 'count', 'keys': ['c0', 'c2', 'c3']}, '0a9515999d94b050cf34df76': {'op': 'nunique', 'keys': ['c1', 'c4'], 'target': 'c3'}, '1473221fc6d5d38061675ede': {'op': 'nunique', 'keys': ['c2'], 'target': 'c4'}, '16a0fbd6409846ab6bb05a73': {'op': 'nunique', 'keys': ['c0', 'c3', 'c4'], 'target': 'c2'}, '1992fb687ca079aaaab48753': {'op': 'count', 'keys': ['c0', 'c3', 'c4']}, '19f251b738c4772be27f85c9': {'op': 'count', 'keys': ['c4']}, '1c38594fca27b5ed78e532b8': {'op': 'nunique', 'keys': ['c0'], 'target': 'c4'}, '218d96988f1e442fbf5bb343': {'op': 'nunique', 'keys': ['c3', 'c4'], 'target': 'c0'}, '271e13b94ce6ac58d165f698': {'op': 'nunique', 'keys': ['c1', 'c2'], 'target': 'c4'}, '2d8ef0e77cfd214f5731cae8': {'op': 'nunique', 'keys': ['c2'], 'target': 'c3'}, '2f26b80e7a4b1dc2248ab4a9': {'op': 'nunique', 'keys': ['c1'], 'target': 'c4'}, '2f91b0760992064ec76ab164': {'op': 'nunique', 'keys': ['c2', 'c3'], 'target': 'c0'}, '30623568959af366a8f350e2': {'op': 'nunique', 'keys': ['c0', 'c4'], 'target': 'c1'}, '31692646f79da82f329e3364': {'op': 'count', 'keys': ['c1', 'c2', 'c3', 'c4']}, '35a75c95ddaddc81b5f0abff': {'op': 'nunique', 'keys': ['c0', 'c1'], 'target': 'c4'}, '35dbbb2663bd74d9662f9fbf': {'op': 'nunique', 'keys': ['c0', 'c3', 'c4'], 'target': 'c1'}, '3b3a8faba88d940fdaae6359': {'op': 'nunique', 'keys': ['c0', 'c1', 'c2'], 'target': 'c4'}, '457e328dbc7a3c7e37556cf1': {'op': 'nunique', 'keys': ['c4'], 'target': 'c3'}, '4695181f35cf071e88c6326a': {'op': 'nunique', 'keys': ['c3'], 'target': 'c2'}, '4b1f478184a984d656af46e2': {'op': 'nunique', 'keys': ['c0', 'c1', 'c3'], 'target': 'c4'}, '5138c310ae20b3c0355d74be': {'op': 'count', 'keys': ['c1', 'c2']}, '54987d45c95dc9da674eb7ce': {'op': 'nunique', 'keys': ['c3'], 'target': 'c0'}, '553552b658bee9c09c7a77a3': {'op': 'count', 'keys': ['c0', 'c1', 'c4']}, '612d2ca2b2de7602185d0985': {'op': 'count', 'keys': ['c1', 'c2', 'c4']}, '63511e2954064a6b7b2f972d': {'op': 'nunique', 'keys': ['c1'], 'target': 'c3'}, '67d213609995f0c1a49d7eb4': {'op': 'count', 'keys': ['c0', 'c3']}, '6ac7e7d723972b552c90a2e9': {'op': 'count', 'keys': ['c0', 'c2', 'c3', 'c4']}, '78940aa545b5e09b71765d4c': {'op': 'count', 'keys': ['c0', 'c1', 'c3', 'c4']}, '79175d5166fcda37620a6002': {'op': 'nunique', 'keys': ['c2', 'c3', 'c4'], 'target': 'c0'}, '7c0cb5c910cc0d78c98da171': {'op': 'nunique', 'keys': ['c2'], 'target': 'c0'}, '7caf511fbe621633393a4d19': {'op': 'nunique', 'keys': ['c1'], 'target': 'c0'}, '7f0d73e8f0faa6c1eca302e7': {'op': 'nunique', 'keys': ['c3'], 'target': 'c4'}, '83ee459eaf0c9f155e4ba192': {'op': 'count', 'keys': ['c3', 'c4']}, '88c3d17dd233704a58518320': {'op': 'nunique', 'keys': ['c1', 'c2', 'c4'], 'target': 'c0'}, '8a9e561947255bbec5605d4f': {'op': 'nunique', 'keys': ['c2', 'c3'], 'target': 'c4'}, '996ed73ad6260ba805e17443': {'op': 'count', 'keys': ['c2', 'c4']}, '9b3d436c1b54ec9656ddbe57': {'op': 'nunique', 'keys': ['c3'], 'target': 'c1'}, '9fdf794494446735a882d848': {'op': 'nunique', 'keys': ['c2', 'c4'], 'target': 'c3'}, 'a17788c0c12697534730c44e': {'op': 'nunique', 'keys': ['c0', 'c4'], 'target': 'c2'}, 'a46d74ab6df0c283abeddce6': {'op': 'nunique', 'keys': ['c4'], 'target': 'c0'}, 'a8b2a0822ba9487c525594ed': {'op': 'count', 'keys': ['c0', 'c2']}, 'a8d041c55edf48c638abe32f': {'op': 'nunique', 'keys': ['c1', 'c4'], 'target': 'c0'}, 'be525ae07e7f85581f13d352': {'op': 'nunique', 'keys': ['c0', 'c1', 'c4'], 'target': 'c2'}, 'c19c09ec08e0b1ca5797571e': {'op': 'nunique', 'keys': ['c0'], 'target': 'c2'}, 'c71fa7a10c5939741a5d76e6': {'op': 'count', 'keys': ['c3']}, 'ca91c2a19c1bf909a88836b3': {'op': 'nunique', 'keys': ['c2', 'c3'], 'target': 'c1'}, 'cd6bfcbc653ac9540beb5c80': {'op': 'count', 'keys': ['c1']}, 'd055b7f015656d6b87226d22': {'op': 'count', 'keys': ['c0', 'c1', 'c3']}, 'd2b2490864d34768d4a04575': {'op': 'nunique', 'keys': ['c3', 'c4'], 'target': 'c2'}, 'd3cf2505fe3aa1a10f911ea6': {'op': 'nunique', 'keys': ['c0'], 'target': 'c3'}, 'd5ec7aecc110fb9634485bf8': {'op': 'nunique', 'keys': ['c0', 'c1'], 'target': 'c3'}, 'db3d3cf0e1cccf1c4e8dcb4b': {'op': 'nunique', 'keys': ['c4'], 'target': 'c1'}, 'e17abf1f928ae574de63b7fe': {'op': 'nunique', 'keys': ['c2'], 'target': 'c1'}, 'e522babae0b6c54150065f2d': {'op': 'count', 'keys': ['c0', 'c2', 'c4']}, 'e8944ecc21ea48180354cb1d': {'op': 'nunique', 'keys': ['c0', 'c4'], 'target': 'c3'}, 'e974cc41e0c5786f64682e75': {'op': 'nunique', 'keys': ['c1'], 'target': 'c2'}, 'ee3c29bf985776a181bb9973': {'op': 'nunique', 'keys': ['c0', 'c2', 'c3'], 'target': 'c1'}, 'f337072602a491d906b395d1': {'op': 'count', 'keys': ['c2', 'c3']}, 'f6bdd2a02905552e639e3301': {'op': 'count', 'keys': ['c1', 'c3']}}, 'groups': [{'id': 'G01', 'arms': ['G01-llm', 'G01-null0', 'G01-null1', 'G01-heuristic'], 'shape': {"('nunique', 1)": 3, "('count', 4)": 1, "('nunique', 2)": 1, "('nunique', 3)": 1, "('count', 2)": 1, "('count', 1)": 2, "('count', 3)": 1}, 'model': 'claude-sonnet-5-5-default', 'rep': 0}, {'id': 'G02', 'arms': ['G02-llm', 'G02-null0', 'G02-null1', 'G02-heuristic'], 'shape': {"('nunique', 1)": 3, "('count', 4)": 1, "('nunique', 2)": 1, "('nunique', 3)": 1, "('count', 2)": 1, "('count', 1)": 2, "('count', 3)": 1}, 'model': 'claude-sonnet-5-5-default', 'rep': 3}, {'id': 'G03', 'arms': ['G03-llm', 'G03-null0', 'G03-null1', 'G03-heuristic'], 'shape': {"('count', 4)": 1, "('count', 1)": 4, "('nunique', 1)": 5}, 'model': 'claude-sonnet-5-5-default', 'rep': 6}, {'id': 'G04', 'arms': ['G04-llm', 'G04-null0', 'G04-null1', 'G04-heuristic'], 'shape': {"('count', 4)": 5, "('nunique', 1)": 4, "('count', 1)": 1}, 'model': 'claude-sonnet-5-5-default', 'rep': 9}, {'id': 'G05', 'arms': ['G05-llm', 'G05-null0', 'G05-null1', 'G05-heuristic'], 'shape': {"('nunique', 1)": 3, "('count', 3)": 1, "('nunique', 3)": 1, "('count', 2)": 2, "('nunique', 2)": 2, "('count', 4)": 1}, 'model': 'gpt-6.2-astra', 'rep': 0}, {'id': 'G06', 'arms': ['G06-llm', 'G06-null0', 'G06-null1', 'G06-heuristic'], 'shape': {"('nunique', 1)": 3, "('count', 3)": 1, "('nunique', 3)": 1, "('count', 2)": 2, "('nunique', 2)": 2, "('count', 4)": 1}, 'model': 'gpt-6.2-astra', 'rep': 3}, {'id': 'G07', 'arms': ['G07-llm', 'G07-null0', 'G07-null1', 'G07-heuristic'], 'shape': {"('count', 2)": 4, "('nunique', 1)": 3, "('count', 1)": 3}, 'model': 'gpt-6.2-astra', 'rep': 6}, {'id': 'G08', 'arms': ['G08-llm', 'G08-null0', 'G08-null1', 'G08-heuristic'], 'shape': {"('count', 2)": 3, "('nunique', 1)": 4, "('count', 1)": 3}, 'model': 'gpt-6.2-astra', 'rep': 9}], 'arms': [{'id': 'G01-llm', 'group': 'G01', 'kind': 'llm', 'pool': ['1c38594fca27b5ed78e532b8', '0096748ec17a46e59b506f60', '35a75c95ddaddc81b5f0abff', 'ee3c29bf985776a181bb9973', '67d213609995f0c1a49d7eb4', 'cd6bfcbc653ac9540beb5c80', '19f251b738c4772be27f85c9', '2f26b80e7a4b1dc2248ab4a9', 'a46d74ab6df0c283abeddce6', '553552b658bee9c09c7a77a3'], 'model': 'claude-sonnet-5-5-default', 'rep': 0}, {'id': 'G01-null0', 'group': 'G01', 'kind': 'null0', 'pool': ['19f251b738c4772be27f85c9', 'c71fa7a10c5939741a5d76e6', '996ed73ad6260ba805e17443', '553552b658bee9c09c7a77a3', '6ac7e7d723972b552c90a2e9', 'a46d74ab6df0c283abeddce6', '54987d45c95dc9da674eb7ce', '1473221fc6d5d38061675ede', 'a17788c0c12697534730c44e', 'be525ae07e7f85581f13d352'], 'model': 'claude-sonnet-5-5-default', 'rep': 0}, {'id': 'G01-null1', 'group': 'G01', 'kind': 'null1', 'pool': ['c71fa7a10c5939741a5d76e6', '02eef80d29113b6b3271f6fe', 'f6bdd2a02905552e639e3301', '1992fb687ca079aaaab48753', '31692646f79da82f329e3364', 'c19c09ec08e0b1ca5797571e', '1c38594fca27b5ed78e532b8', '4695181f35cf071e88c6326a', '218d96988f1e442fbf5bb343', '16a0fbd6409846ab6bb05a73'], 'model': 'claude-sonnet-5-5-default', 'rep': 0}, {'id': 'G01-heuristic', 'group': 'G01', 'kind': 'heuristic', 'pool': ['cd6bfcbc653ac9540beb5c80', '19f251b738c4772be27f85c9', '67d213609995f0c1a49d7eb4', '553552b658bee9c09c7a77a3', '0843bd894f108b6a39ff9f98', '1c38594fca27b5ed78e532b8', '2f26b80e7a4b1dc2248ab4a9', 'c19c09ec08e0b1ca5797571e', '35a75c95ddaddc81b5f0abff', '3b3a8faba88d940fdaae6359'], 'model': 'claude-sonnet-5-5-default', 'rep': 0}, {'id': 'G02-llm', 'group': 'G02', 'kind': 'llm', 'pool': ['1c38594fca27b5ed78e532b8', '0096748ec17a46e59b506f60', '35a75c95ddaddc81b5f0abff', 'ee3c29bf985776a181bb9973', '67d213609995f0c1a49d7eb4', 'cd6bfcbc653ac9540beb5c80', '19f251b738c4772be27f85c9', '2f26b80e7a4b1dc2248ab4a9', 'a46d74ab6df0c283abeddce6', '553552b658bee9c09c7a77a3'], 'model': 'claude-sonnet-5-5-default', 'rep': 3}, {'id': 'G02-null0', 'group': 'G02', 'kind': 'null0', 'pool': ['c71fa7a10c5939741a5d76e6', '02eef80d29113b6b3271f6fe', 'f6bdd2a02905552e639e3301', '0922eb8670c52a8055edaefb', '0096748ec17a46e59b506f60', '7f0d73e8f0faa6c1eca302e7', '457e328dbc7a3c7e37556cf1', '9b3d436c1b54ec9656ddbe57', '218d96988f1e442fbf5bb343', '79175d5166fcda37620a6002'], 'model': 'claude-sonnet-5-5-default', 'rep': 3}, {'id': 'G02-null1', 'group': 'G02', 'kind': 'null1', 'pool': ['cd6bfcbc653ac9540beb5c80', '02eef80d29113b6b3271f6fe', '996ed73ad6260ba805e17443', '1992fb687ca079aaaab48753', '31692646f79da82f329e3364', '7f0d73e8f0faa6c1eca302e7', '2f26b80e7a4b1dc2248ab4a9', '2d8ef0e77cfd214f5731cae8', 'a17788c0c12697534730c44e', '35dbbb2663bd74d9662f9fbf'], 'model': 'claude-sonnet-5-5-default', 'rep': 3}, {'id': 'G02-heuristic', 'group': 'G02', 'kind': 'heuristic', 'pool': ['cd6bfcbc653ac9540beb5c80', '19f251b738c4772be27f85c9', '67d213609995f0c1a49d7eb4', '553552b658bee9c09c7a77a3', '0843bd894f108b6a39ff9f98', '1c38594fca27b5ed78e532b8', '2f26b80e7a4b1dc2248ab4a9', 'c19c09ec08e0b1ca5797571e', '35a75c95ddaddc81b5f0abff', '3b3a8faba88d940fdaae6359'], 'model': 'claude-sonnet-5-5-default', 'rep': 3}, {'id': 'G03-llm', 'group': 'G03', 'kind': 'llm', 'pool': ['78940aa545b5e09b71765d4c', 'c71fa7a10c5939741a5d76e6', 'cd6bfcbc653ac9540beb5c80', '19f251b738c4772be27f85c9', '02eef80d29113b6b3271f6fe', '9b3d436c1b54ec9656ddbe57', '4695181f35cf071e88c6326a', '63511e2954064a6b7b2f972d', '457e328dbc7a3c7e37556cf1', 'd3cf2505fe3aa1a10f911ea6'], 'model': 'claude-sonnet-5-5-default', 'rep': 6}, {'id': 'G03-null0', 'group': 'G03', 'kind': 'null0', 'pool': ['02eef80d29113b6b3271f6fe', 'c71fa7a10c5939741a5d76e6', '19f251b738c4772be27f85c9', 'cd6bfcbc653ac9540beb5c80', '0096748ec17a46e59b506f60', '63511e2954064a6b7b2f972d', '7f0d73e8f0faa6c1eca302e7', 'e17abf1f928ae574de63b7fe', 'd3cf2505fe3aa1a10f911ea6', '1473221fc6d5d38061675ede'], 'model': 'claude-sonnet-5-5-default', 'rep': 6}, {'id': 'G03-null1', 'group': 'G03', 'kind': 'null1', 'pool': ['19f251b738c4772be27f85c9', 'cd6bfcbc653ac9540beb5c80', '02eef80d29113b6b3271f6fe', 'c71fa7a10c5939741a5d76e6', '6ac7e7d723972b552c90a2e9', '457e328dbc7a3c7e37556cf1', '7c0cb5c910cc0d78c98da171', 'db3d3cf0e1cccf1c4e8dcb4b', '2f26b80e7a4b1dc2248ab4a9', '1c38594fca27b5ed78e532b8'], 'model': 'claude-sonnet-5-5-default', 'rep': 6}, {'id': 'G03-heuristic', 'group': 'G03', 'kind': 'heuristic', 'pool': ['cd6bfcbc653ac9540beb5c80', '19f251b738c4772be27f85c9', '02eef80d29113b6b3271f6fe', 'c71fa7a10c5939741a5d76e6', '0843bd894f108b6a39ff9f98', '1c38594fca27b5ed78e532b8', '2f26b80e7a4b1dc2248ab4a9', 'c19c09ec08e0b1ca5797571e', 'd3cf2505fe3aa1a10f911ea6', 'db3d3cf0e1cccf1c4e8dcb4b'], 'model': 'claude-sonnet-5-5-default', 'rep': 6}, {'id': 'G04-llm', 'group': 'G04', 'kind': 'llm', 'pool': ['0843bd894f108b6a39ff9f98', '31692646f79da82f329e3364', '0096748ec17a46e59b506f60', '6ac7e7d723972b552c90a2e9', '78940aa545b5e09b71765d4c', '2d8ef0e77cfd214f5731cae8', '7c0cb5c910cc0d78c98da171', '63511e2954064a6b7b2f972d', 'c19c09ec08e0b1ca5797571e', '02eef80d29113b6b3271f6fe'], 'model': 'claude-sonnet-5-5-default', 'rep': 9}, {'id': 'G04-null0', 'group': 'G04', 'kind': 'null0', 'pool': ['c71fa7a10c5939741a5d76e6', '0843bd894f108b6a39ff9f98', '6ac7e7d723972b552c90a2e9', '0096748ec17a46e59b506f60', '31692646f79da82f329e3364', '78940aa545b5e09b71765d4c', '457e328dbc7a3c7e37556cf1', 'a46d74ab6df0c283abeddce6', '7caf511fbe621633393a4d19', '1c38594fca27b5ed78e532b8'], 'model': 'claude-sonnet-5-5-default', 'rep': 9}, {'id': 'G04-null1', 'group': 'G04', 'kind': 'null1', 'pool': ['c71fa7a10c5939741a5d76e6', '0843bd894f108b6a39ff9f98', '6ac7e7d723972b552c90a2e9', '78940aa545b5e09b71765d4c', '0096748ec17a46e59b506f60', '31692646f79da82f329e3364', '2d8ef0e77cfd214f5731cae8', '457e328dbc7a3c7e37556cf1', 'c19c09ec08e0b1ca5797571e', '63511e2954064a6b7b2f972d'], 'model': 'claude-sonnet-5-5-default', 'rep': 9}, {'id': 'G04-heuristic', 'group': 'G04', 'kind': 'heuristic', 'pool': ['cd6bfcbc653ac9540beb5c80', '0843bd894f108b6a39ff9f98', '78940aa545b5e09b71765d4c', '0096748ec17a46e59b506f60', '6ac7e7d723972b552c90a2e9', '31692646f79da82f329e3364', '1c38594fca27b5ed78e532b8', '2f26b80e7a4b1dc2248ab4a9', 'c19c09ec08e0b1ca5797571e', 'd3cf2505fe3aa1a10f911ea6'], 'model': 'claude-sonnet-5-5-default', 'rep': 9}, {'id': 'G05-llm', 'group': 'G05', 'kind': 'llm', 'pool': ['1c38594fca27b5ed78e532b8', 'd055b7f015656d6b87226d22', 'ee3c29bf985776a181bb9973', 'f337072602a491d906b395d1', 'd5ec7aecc110fb9634485bf8', '2f26b80e7a4b1dc2248ab4a9', '31692646f79da82f329e3364', 'db3d3cf0e1cccf1c4e8dcb4b', 'f6bdd2a02905552e639e3301', '2f91b0760992064ec76ab164'], 'model': 'gpt-6.2-astra', 'rep': 0}, {'id': 'G05-null0', 'group': 'G05', 'kind': 'null0', 'pool': ['67d213609995f0c1a49d7eb4', '996ed73ad6260ba805e17443', 'd055b7f015656d6b87226d22', '0096748ec17a46e59b506f60', '2d8ef0e77cfd214f5731cae8', 'c19c09ec08e0b1ca5797571e', '1473221fc6d5d38061675ede', '271e13b94ce6ac58d165f698', 'd2b2490864d34768d4a04575', '88c3d17dd233704a58518320'], 'model': 'gpt-6.2-astra', 'rep': 0}, {'id': 'G05-null1', 'group': 'G05', 'kind': 'null1', 'pool': ['f337072602a491d906b395d1', 'f6bdd2a02905552e639e3301', 'e522babae0b6c54150065f2d', '31692646f79da82f329e3364', 'd3cf2505fe3aa1a10f911ea6', '7caf511fbe621633393a4d19', '63511e2954064a6b7b2f972d', 'e8944ecc21ea48180354cb1d', '8a9e561947255bbec5605d4f', '08b13c6717157c147d5e61e0'], 'model': 'gpt-6.2-astra', 'rep': 0}, {'id': 'G05-heuristic', 'group': 'G05', 'kind': 'heuristic', 'pool': ['67d213609995f0c1a49d7eb4', 'a8b2a0822ba9487c525594ed', '553552b658bee9c09c7a77a3', '0843bd894f108b6a39ff9f98', '1c38594fca27b5ed78e532b8', '2f26b80e7a4b1dc2248ab4a9', 'c19c09ec08e0b1ca5797571e', '35a75c95ddaddc81b5f0abff', '30623568959af366a8f350e2', '3b3a8faba88d940fdaae6359'], 'model': 'gpt-6.2-astra', 'rep': 0}, {'id': 'G06-llm', 'group': 'G06', 'kind': 'llm', 'pool': ['1c38594fca27b5ed78e532b8', 'd055b7f015656d6b87226d22', 'ee3c29bf985776a181bb9973', 'f337072602a491d906b395d1', 'd5ec7aecc110fb9634485bf8', '2f26b80e7a4b1dc2248ab4a9', '31692646f79da82f329e3364', 'db3d3cf0e1cccf1c4e8dcb4b', 'f6bdd2a02905552e639e3301', '2f91b0760992064ec76ab164'], 'model': 'gpt-6.2-astra', 'rep': 3}, {'id': 'G06-null0', 'group': 'G06', 'kind': 'null0', 'pool': ['67d213609995f0c1a49d7eb4', '83ee459eaf0c9f155e4ba192', '612d2ca2b2de7602185d0985', '6ac7e7d723972b552c90a2e9', 'c19c09ec08e0b1ca5797571e', 'e17abf1f928ae574de63b7fe', 'd3cf2505fe3aa1a10f911ea6', '0a9515999d94b050cf34df76', 'ca91c2a19c1bf909a88836b3', '4b1f478184a984d656af46e2'], 'model': 'gpt-6.2-astra', 'rep': 3}, {'id': 'G06-null1', 'group': 'G06', 'kind': 'null1', 'pool': ['5138c310ae20b3c0355d74be', '996ed73ad6260ba805e17443', 'd055b7f015656d6b87226d22', '6ac7e7d723972b552c90a2e9', 'e17abf1f928ae574de63b7fe', '1473221fc6d5d38061675ede', '01d0f7c99d9c1c5811bd8b58', '9fdf794494446735a882d848', 'a8d041c55edf48c638abe32f', '3b3a8faba88d940fdaae6359'], 'model': 'gpt-6.2-astra', 'rep': 3}, {'id': 'G06-heuristic', 'group': 'G06', 'kind': 'heuristic', 'pool': ['67d213609995f0c1a49d7eb4', 'a8b2a0822ba9487c525594ed', '553552b658bee9c09c7a77a3', '0843bd894f108b6a39ff9f98', '1c38594fca27b5ed78e532b8', '2f26b80e7a4b1dc2248ab4a9', 'c19c09ec08e0b1ca5797571e', '35a75c95ddaddc81b5f0abff', '30623568959af366a8f350e2', '3b3a8faba88d940fdaae6359'], 'model': 'gpt-6.2-astra', 'rep': 3}, {'id': 'G07-llm', 'group': 'G07', 'kind': 'llm', 'pool': ['f6bdd2a02905552e639e3301', 'a8b2a0822ba9487c525594ed', '83ee459eaf0c9f155e4ba192', '996ed73ad6260ba805e17443', '4695181f35cf071e88c6326a', 'c71fa7a10c5939741a5d76e6', '2f26b80e7a4b1dc2248ab4a9', 'cd6bfcbc653ac9540beb5c80', 'a46d74ab6df0c283abeddce6', '19f251b738c4772be27f85c9'], 'model': 'gpt-6.2-astra', 'rep': 6}, {'id': 'G07-null0', 'group': 'G07', 'kind': 'null0', 'pool': ['c71fa7a10c5939741a5d76e6', '02eef80d29113b6b3271f6fe', 'cd6bfcbc653ac9540beb5c80', '996ed73ad6260ba805e17443', 'a8b2a0822ba9487c525594ed', '67d213609995f0c1a49d7eb4', '5138c310ae20b3c0355d74be', '7caf511fbe621633393a4d19', '4695181f35cf071e88c6326a', '7f0d73e8f0faa6c1eca302e7'], 'model': 'gpt-6.2-astra', 'rep': 6}, {'id': 'G07-null1', 'group': 'G07', 'kind': 'null1', 'pool': ['cd6bfcbc653ac9540beb5c80', '19f251b738c4772be27f85c9', 'c71fa7a10c5939741a5d76e6', '67d213609995f0c1a49d7eb4', 'a8b2a0822ba9487c525594ed', 'f6bdd2a02905552e639e3301', '5138c310ae20b3c0355d74be', '1473221fc6d5d38061675ede', '9b3d436c1b54ec9656ddbe57', 'a46d74ab6df0c283abeddce6'], 'model': 'gpt-6.2-astra', 'rep': 6}, {'id': 'G07-heuristic', 'group': 'G07', 'kind': 'heuristic', 'pool': ['cd6bfcbc653ac9540beb5c80', '19f251b738c4772be27f85c9', '02eef80d29113b6b3271f6fe', '67d213609995f0c1a49d7eb4', 'a8b2a0822ba9487c525594ed', '5138c310ae20b3c0355d74be', 'f6bdd2a02905552e639e3301', '1c38594fca27b5ed78e532b8', '2f26b80e7a4b1dc2248ab4a9', 'c19c09ec08e0b1ca5797571e'], 'model': 'gpt-6.2-astra', 'rep': 6}, {'id': 'G08-llm', 'group': 'G08', 'kind': 'llm', 'pool': ['5138c310ae20b3c0355d74be', '67d213609995f0c1a49d7eb4', 'f337072602a491d906b395d1', '7c0cb5c910cc0d78c98da171', '02eef80d29113b6b3271f6fe', '63511e2954064a6b7b2f972d', 'cd6bfcbc653ac9540beb5c80', '01d0f7c99d9c1c5811bd8b58', '19f251b738c4772be27f85c9', '7f0d73e8f0faa6c1eca302e7'], 'model': 'gpt-6.2-astra', 'rep': 9}, {'id': 'G08-null0', 'group': 'G08', 'kind': 'null0', 'pool': ['c71fa7a10c5939741a5d76e6', 'cd6bfcbc653ac9540beb5c80', '02eef80d29113b6b3271f6fe', '83ee459eaf0c9f155e4ba192', '996ed73ad6260ba805e17443', 'a8b2a0822ba9487c525594ed', '63511e2954064a6b7b2f972d', 'e974cc41e0c5786f64682e75', '7f0d73e8f0faa6c1eca302e7', '4695181f35cf071e88c6326a'], 'model': 'gpt-6.2-astra', 'rep': 9}, {'id': 'G08-null1', 'group': 'G08', 'kind': 'null1', 'pool': ['19f251b738c4772be27f85c9', 'cd6bfcbc653ac9540beb5c80', 'c71fa7a10c5939741a5d76e6', '83ee459eaf0c9f155e4ba192', '67d213609995f0c1a49d7eb4', 'a8b2a0822ba9487c525594ed', '457e328dbc7a3c7e37556cf1', '2f26b80e7a4b1dc2248ab4a9', 'd3cf2505fe3aa1a10f911ea6', '7f0d73e8f0faa6c1eca302e7'], 'model': 'gpt-6.2-astra', 'rep': 9}, {'id': 'G08-heuristic', 'group': 'G08', 'kind': 'heuristic', 'pool': ['cd6bfcbc653ac9540beb5c80', '19f251b738c4772be27f85c9', '02eef80d29113b6b3271f6fe', '67d213609995f0c1a49d7eb4', 'a8b2a0822ba9487c525594ed', '5138c310ae20b3c0355d74be', '1c38594fca27b5ed78e532b8', '2f26b80e7a4b1dc2248ab4a9', 'c19c09ec08e0b1ca5797571e', 'd3cf2505fe3aa1a10f911ea6'], 'model': 'gpt-6.2-astra', 'rep': 9}], 'universe': 100, 'budget': 10, 'k': 3, 'job': 'criteo', 'hash': '48fa1c64258e4ec35946ddc5740b6e39d37ccbdd886500879b2644f66c417525', 'rounds': 80}

AUDIT_IDS=['02eef80d29113b6b3271f6fe', '2d8ef0e77cfd214f5731cae8', '2f26b80e7a4b1dc2248ab4a9']
EXPECTED_SOURCE='f09ccdc7e76403030cd56455b8c16fde6a2ab73a9e3736a1563ffb0cd02d68fb'

def diagnostic():
    tests();y,b,idx,small,ii,weak,wc,rich,rc,extra,meta=load();assert meta['source_train_sha256']==EXPECTED_SOURCE
    a=len(idx[0]);z=a+len(idx[1]);tr=slice(0,a);va=slice(a,z)
    common=[prior(small,s)[ii] for s in CFG['base_specs']];more=[gap(small,k)[ii] for k in [[x] for x in KEYS]+[['c0','c1'],['c0','c4'],['c1','c4']]]+extra
    base={'L1':rich,'L2':np.column_stack([rich]+common),'L3':np.column_stack([rich]+common+more)}
    cols={}; stats={}
    for i,sp in sorted(CFG['specs'].items()):
        x=prior(small,sp)[ii];cols[i]=x;v=x[tr];stats[i]=dict(spec=sp,train_unique=int(np.unique(v).size),zero_fraction=float(np.mean(v==0)),column_sha=hashlib.sha256(v.tobytes()).hexdigest())
    del small;gc.collect()
    r=dict(status='running',plan_hash=CFG['hash'],source_train_sha256=meta['source_train_sha256'],chosen=AUDIT_IDS,features=stats,fits=[],scope='Exploratory validation-only; fixed pre-existing pools, no new test metrics; feature_fraction sensitivity, not causal proof')
    out=Path('/kaggle/working/criteo_utilization.json');out.write_text(json.dumps(r,indent=2))
    for l,x in base.items():
        for frac in (.85,1.):
            for ids in [[],*[[i] for i in AUDIT_IDS],AUDIT_IDS]:
                guard();mat=np.ascontiguousarray(np.column_stack([x]+[cols[i] for i in ids]) if ids else x,dtype='float32');seed=9317
                params=dict(objective='binary',metric='auc',learning_rate=.08,num_leaves=31,min_data_in_leaf=80,max_bin=63,lambda_l2=5.,verbosity=-1,num_threads=min(4,os.cpu_count() or 2),seed=seed,bagging_seed=seed,feature_fraction_seed=seed,data_random_seed=seed,bagging_fraction=.85,bagging_freq=1,feature_fraction=frac,deterministic=True,force_col_wise=True)
                ds=lgb.Dataset(mat[tr],label=y[tr],categorical_feature=rc,free_raw_data=True);m=lgb.train(params,ds,num_boost_round=CFG['rounds']);p=m.predict(mat[va],num_threads=params['num_threads']);spl=m.feature_importance('split');gain=m.feature_importance('gain')
                r['fits'].append(dict(level=l,feature_fraction=frac,ids=ids,auc=float(roc_auc_score(y[va],p)),prediction_sha=hashlib.sha256(p.tobytes()).hexdigest(),candidate_splits={i:int(spl[x.shape[1]+j]) for j,i in enumerate(ids)},candidate_gain={i:float(gain[x.shape[1]+j]) for j,i in enumerate(ids)}));del mat,m,ds;gc.collect()
                out.write_text(json.dumps(r,indent=2));print('DIAGNOSTIC',l,frac,ids,r['fits'][-1]['candidate_splits'],flush=True)
    r['status']='complete';out.write_text(json.dumps(r,indent=2));print('DIAGNOSTIC_COMPLETE',flush=True)
if __name__=='__main__':diagnostic()
