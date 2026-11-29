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

