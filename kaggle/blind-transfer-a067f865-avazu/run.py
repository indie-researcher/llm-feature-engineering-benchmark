import os, json, time, gc, hashlib, gzip, re
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
START=time.monotonic()
AV=['C1','banner_pos','site_id','site_domain','site_category','app_id','app_domain','app_category','device_id','device_ip','device_model','device_type','device_conn_type']+[f'C{i}' for i in range(14,22)]
CR=[f'I{i}' for i in range(1,14)]+[f'C{i}' for i in range(1,27)]
INPUT=Path('/kaggle/input'); OUT=Path('/kaggle/working')
COUNTS={'avazu':40428967,'criteo':45840617,'ieee':590540}; TEST={'avazu':4577464,'criteo':6042135,'ieee':506691}
def log(*x):print(*x,flush=True)
def guard():
    if time.monotonic()-START>7.5*3600:raise RuntimeError('Soft runtime limit; see partial report')
def dump(p,x):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');q.replace(p)
def find(names,required=True):
    for name in names:
        f=sorted(INPUT.rglob(name))
        if len(f)>1:raise ValueError(f'Ambiguous input {name}: {f}')
        if f:return f[0]
    if required:raise FileNotFoundError(f'No mounted file among {names}; inputs: {list(INPUT.iterdir())}')
def digest(f,algo='sha256',decompress=False):
    h=hashlib.new(algo);op=gzip.open if decompress and f.suffix=='.gz' else open
    with op(f,'rb') as z:
        while True:
            x=z.read(8*1024*1024)
            if not x:break
            guard();h.update(x)
    return h.hexdigest()
def file_for(job,train):
    p='train' if train else 'test'
    if job=='avazu':return find([p+'.gz',p+'.csv.gz',p+'.csv',p])
    if job=='criteo':
        names=[p+'.txt',p+'.txt.gz']; candidates=[q for name in names for q in sorted(INPUT.rglob(name))]
        if train and len(candidates)>1:
            preferred=[q for q in candidates if 'criteo-dataset' in q.parts]
            if len(preferred)==1:return preferred[0]
        if not train and len(candidates)>1:
            # Select by published exact released-test checksum; do not guess by filename.
            verified=[q for q in candidates if digest(q,'md5',True)=='94ccf2787a67fd3d6e78a62129af0ed9']
            if verified:return verified[0]
            log('No checksum-matching Criteo test among multiple mounts');return None
        return find(names,train)
    return find([p+'_transaction.csv'])
def chunks(job,train,source):
    if job=='avazu':
        for d in pd.read_csv(source,dtype='string',chunksize=200000,compression='gzip' if source.suffix=='.gz' else None):yield d
    elif job=='criteo':
        names=(['click'] if train else [])+CR
        with (gzip.open if source.suffix=='.gz' else open)(source,'rt') as f:
            if len(f.readline().rstrip('\r\n').split('\t'))!=len(names):raise ValueError('Wrong Criteo TSV schema')
        for d in pd.read_csv(source,sep='\t',header=None,names=names,dtype='string',chunksize=200000):yield d
    else:
        p='train' if train else 'test'; identity=pd.read_csv(find([p+'_identity.csv']),low_memory=False)
        identity.rename(columns={c:c.replace('id-','id_') for c in identity if c.startswith('id-')},inplace=True)
        assert identity.TransactionID.is_unique
        for d in pd.read_csv(source,chunksize=60000,low_memory=False):yield d.merge(identity,on='TransactionID',how='left',sort=False,validate='one_to_one')
def hashcat(s):
    # Normalizes float-valued identifiers consistently across chunks. Hash collision risk remains.
    if pd.api.types.is_numeric_dtype(s):
        a=pd.to_numeric(s,errors='coerce').to_numpy(dtype='float64');return pd.util.hash_array(a).astype('uint64')
    return pd.util.hash_pandas_object(s.astype('string').fillna('__MISSING__'),index=False).to_numpy(dtype='uint64')
def catcols(job,cols):
    if job=='avazu':return AV+['hour_of_day']
    if job=='criteo':return CR[13:]
    return [c for c in cols if c.startswith(('card','addr','M','id_')) and (not c.startswith('id_') or c in ['id_12','id_15','id_16','id_23','id_27','id_28','id_29','id_30','id_31','id_33','id_34','id_35','id_36','id_37','id_38']) or c in ['ProductCD','P_emaildomain','R_emaildomain','DeviceType','DeviceInfo','hour_of_day','weekday']]
def encode(job,d,raw=None,cats=None):
    d=d.copy(deep=False);n=len(d)
    if job=='avazu':
        h=d['hour'].astype('int32');d['hour_of_day']=h%100;d['weekday']=((h//100-141021)+1)%7
        cols=AV+['hour_of_day','weekday']
    elif job=='criteo':cols=CR
    else:
        t=pd.to_numeric(d['TransactionDT']);d['hour_of_day']=(t//3600)%24;d['weekday']=(t//86400)%7
        d['amount_log']=np.log1p(pd.to_numeric(d['TransactionAmt'],errors='coerce').clip(lower=0));d['amount_fraction']=pd.to_numeric(d['TransactionAmt'],errors='coerce')%1
        cols=[c for c in d if c not in ['TransactionID','TransactionDT','isFraud']]
    if raw is not None:cols=raw
    if cats is None:cats=[c for c in catcols(job,cols) if c in cols]
    # For IEEE numeric IDs parse as float uniformly, regardless of CSV chunk dtype.
    if job=='ieee':
        for c in cats:
            if c.startswith(('card','addr')) and c not in ['card4','card6'] and c in d:d[c]=pd.to_numeric(d[c],errors='coerce').astype('float64')
    x=np.empty((n,len(cols)),dtype='float32'); keys={}
    for i,c in enumerate(cols):
        s=d[c] if c in d else pd.Series(np.nan,index=d.index)
        if c in cats:
            # Always normalize string-valued fields even in all-missing chunks.
            if not(job=='ieee' and c.startswith(('card','addr')) and c not in ['card4','card6']):s=s.astype('string')
            v=hashcat(s);keys[c]=v;x[:,i]=(v%np.uint64(262144)).astype('float32')
        else:x[:,i]=pd.to_numeric(s,errors='coerce').to_numpy(dtype='float32',na_value=np.nan)
    x[~np.isfinite(x)]=np.nan
    return x,keys,cols,cats
def join_key(keys,cols):
    v=keys[cols[0]].copy()
    for c in cols[1:]:v ^= keys[c]+np.uint64(0x9e3779b97f4a7c15)+(v<<np.uint64(6))+(v>>np.uint64(2))
    return v
def fit_map(keys,y,s):
    k=join_key(keys,s['keys']);op=s['op'];u,inv,c=np.unique(k,return_inverse=True,return_counts=True)
    if op=='count':v=np.log1p(c).astype('float32')
    elif op=='rate':v=((np.bincount(inv,weights=y)+30*float(y.mean()))/(c+30)).astype('float32')
    elif op=='nunique':
        pair=np.rec.fromarrays([k,keys[s['target']]]);p=np.unique(pair);u2,c2=np.unique(p['f0'],return_counts=True);assert np.array_equal(u,u2);v=np.log1p(c2).astype('float32')
    else:raise ValueError(s)
    return u,v,float(y.mean()) if op=='rate' else 0.
def apply_map(keys,s,m):
    u,v,missing=m;k=join_key(keys,s['keys']);i=np.searchsorted(u,k);z=np.full(len(k),missing,dtype='float32');ok=i<len(u);ok[ok]=u[i[ok]]==k[ok];z[ok]=v[i[ok]];return z
def spec_id(s):return hashlib.sha256(json.dumps(s,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:20]
def baseline(job,cats,roles):
    # Full raw schema + single-field historical frequency and smoothed label rate.
    # No current/future block labels. Conventional cross rates and frequency.
    use=cats if job!='ieee' else [c for c in cats if c in roles or c.startswith(('card','addr')) or c in ['P_emaildomain','R_emaildomain','DeviceInfo','DeviceType','ProductCD']]
    specs=[]
    for c in use:
        for op in ('count','rate'):specs.append(dict(op=op,keys=[c]))
    pairs=[(roles[0],roles[1]),(roles[0],roles[4]),(roles[1],roles[4])]
    if job=='avazu':pairs += [('site_id','site_domain'),('app_id','app_domain'),('device_id','device_ip'),('app_id','C14'),('site_id','C14')]
    if job=='ieee':pairs += [('card1','card2'),('card1','addr1'),('card1','P_emaildomain')]
    for a,b in pairs:
        if {a,b}<=set(cats):
            for op in ('count','rate'):specs.append(dict(op=op,keys=sorted([a,b])))
    s=dict(op='nunique',keys=[roles[0]],target=roles[1]);specs.append(s)
    return {spec_id(s):s for s in specs}
def read_train(job,src,cfg):
    rng=np.random.default_rng(20261201);xs=[];ks={};ys=[];ts=[];n=0;raw=cats=None
    rate=min(1.,cfg['train_cap']/COUNTS[job]);target='isFraud' if job=='ieee' else 'click'
    for d in chunks(job,True,src):
        guard();t=np.arange(n,n+len(d),dtype='int64');n+=len(d)
        if job=='avazu':t=d.hour.astype('int64').to_numpy()
        if job=='ieee':t=d.TransactionDT.to_numpy(dtype='int64')
        keep=rng.random(len(d))<rate;d=d.loc[keep].reset_index(drop=True);t=t[keep]
        if not len(d):continue
        y=d.pop(target).astype('uint8').to_numpy();assert np.isin(y,[0,1]).all()
        x,k,raw,cats=encode(job,d,raw,cats);xs.append(x);ys.append(y);ts.append(t)
        for c,v in k.items():ks.setdefault(c,[]).append(v)
        if n%2000000==0:log('TRAIN_ROWS_SCANNED',n)
    if n!=COUNTS[job]:raise ValueError(f'Expected {COUNTS[job]} rows, got {n}')
    x=np.concatenate(xs);y=np.concatenate(ys);t=np.concatenate(ts);keys={c:np.concatenate(v) for c,v in ks.items()};del xs,ys,ts,ks;gc.collect()
    order=np.argsort(t,kind='stable');return x[order],{c:v[order] for c,v in keys.items()},y[order],t[order],raw,cats,n

def indices(t,job):
    if job=='avazu':
        day=t//100;return [np.flatnonzero(day<=141022),np.flatnonzero((day>=141023)&(day<=141028)),np.flatnonzero(day==141029),np.flatnonzero(day==141030)]
    if job=='criteo':v=t/COUNTS[job]
    else:v=(t-t[0])/max(1,t[-1]-t[0])
    return [np.flatnonzero(v<.2),np.flatnonzero((v>=.2)&(v<.8)),np.flatnonzero((v>=.8)&(v<.9)),np.flatnonzero(v>=.9)]
def metric(y,p):return dict(auc=float(roc_auc_score(y,p)),logloss=float(log_loss(y,p,labels=[0,1])))
def score(m,job):return m['auc'] if job=='ieee' else -m['logloss']
def fit(x,y,cols,cats,rounds,threads,valid=None):
    guard(); cat=[i for i,c in enumerate(cols) if c in cats]; params=dict(objective='binary',metric='auc' if CFG['job']=='ieee' else 'binary_logloss',learning_rate=.05,num_leaves=63,min_data_in_leaf=50,feature_fraction=.85,bagging_fraction=.85,bagging_freq=1,lambda_l2=3.,verbosity=-1,num_threads=threads,seed=20261201,force_col_wise=True,max_bin=127,cat_smooth=20,cat_l2=10,max_cat_threshold=32)
    d=lgb.Dataset(x,label=y,categorical_feature=cat);kw={}
    if valid is not None:kw=dict(valid_sets=[lgb.Dataset(valid[0],label=valid[1],reference=d)],callbacks=[lgb.early_stopping(35,verbose=False)])
    return lgb.train(params,d,num_boost_round=rounds,**kw)
def preflight(job):
    tr=file_for(job,True);te=file_for(job,False);info={'train_path':str(tr),'test_path':str(te) if te else None,'test_verified':False}
    if job=='criteo':
        h=digest(tr,'sha256',True);info['train_sha256']=h
        if h!=CFG['criteo_train_sha']:raise ValueError('Training bytes differ from saturation mirror; stop')
        if te:
            md=digest(te,'md5',True);info['test_md5']=md;info['test_verified']=md=='94ccf2787a67fd3d6e78a62129af0ed9'
            if not info['test_verified']:log('CRITEO_TEST_CHECKSUM_MISMATCH: validation only')
        else:log('CRITEO_TEST_MISSING: validation only')
    else:info['test_verified']=True
    return tr,te,info

def workflow(cfg,train,test,info,out):
    job=cfg['job'];out.mkdir(parents=True,exist_ok=True);rp=out/'submission_report.json';r=dict(status='running',job=job,plan_hash=cfg['plan_hash'],source=info,results={},notes=cfg['notes']);dump(rp,r)
    x,keys,y,t,raw,cats,n=read_train(job,train,cfg);fold=indices(t,job);assert all(len(z)>100 and len(np.unique(y[z]))==2 for z in fold);assert all(t[a[-1]]<t[b[0]] for a,b in zip(fold,fold[1:]));r.update(raw=raw,cats=cats,source_rows=n,fold_n=[len(z) for z in fold],fold_ranges=[[int(t[z[0]]),int(t[z[-1]])] for z in fold]);dump(rp,r)
    base=baseline(job,cats,cfg['roles']);candidate={i:s for i,s in cfg['specs'].items() if i not in base};allsp={**base,**candidate};maps={}; ref=fold[0];refkeys={c:v[ref] for c,v in keys.items()}
    for i,s in allsp.items():
        guard();maps[i]=fit_map(refkeys,y[ref],s)
    del refkeys;gc.collect()
    # Fixed history reference for all folds and test. No label updates after reference.
    ix=np.concatenate(fold[1:]);xx=np.empty((len(ix),len(raw)+len(allsp)),dtype='float32');xx[:,:len(raw)]=x[ix];del x
    qkeys={c:v[ix] for c,v in keys.items()};del keys;gc.collect()
    columns=raw+list(allsp);pos={i:k for k,i in enumerate(columns)}
    for i,s in allsp.items():xx[:,pos[i]]=apply_map(qkeys,s,maps[i])
    del qkeys;yy=y[ix];del y;gc.collect()
    a,b,c=map(len,fold[1:]);rng=np.random.default_rng(203);tr=np.sort(rng.choice(a,min(a,cfg['search_cap']),replace=False));va=a+np.sort(rng.choice(b,min(b,cfg['valid_cap']),replace=False));ho=np.arange(a+b,a+b+c)
    baseline_cols=raw+list(base);groups={name:sorted(set(ids)&candidate.keys()) for name,ids in cfg['groups'].items()};groups={k:v for k,v in groups.items() if v};groups['union']=sorted(set(i for v in groups.values() for i in v));groups={k:v for k,v in groups.items() if v}
    r['baseline_engineered']=base;r['candidate_specs']=candidate;r['groups']=groups
    cache={}
    def evaluate(name,ids):
        ids=tuple(sorted(set(ids)));cols=baseline_cols+list(ids);p=[pos[i] for i in cols]
        if ids in cache:m,it=cache[ids]
        else:
            model=fit(xx[np.ix_(tr,p)],yy[tr],cols,cats,cfg['rounds'],cfg['threads'],(xx[np.ix_(va,p)],yy[va]));it=int(model.best_iteration or cfg['rounds']);m=metric(yy[va],model.predict(xx[np.ix_(va,p)],num_iteration=it));cache[ids]=(m,it);del model;gc.collect()
        r['results'][name]=dict(ids=list(ids),validation=m,rounds=it);dump(rp,r);log('VALID',name,m,it);return score(m,job)
    bscore=evaluate('baseline',[])
    for name,ids in groups.items():evaluate(name,ids)
    # Bounded forward combination of the two best groups (not holdout-tuned).
    ranked=sorted((k for k in r['results'] if k!='baseline'),key=lambda k:(-score(r['results'][k]['validation'],job),k))
    if len(ranked)>=2:evaluate('best_two_union',r['results'][ranked[0]]['ids']+r['results'][ranked[1]]['ids'])
    best=max(r['results'],key=lambda k:score(r['results'][k]['validation'],job));winner=best if score(r['results'][best]['validation'],job)-bscore>cfg['threshold'] else 'baseline';r['selected']=winner;r['selection_sealed']=True;dump(rp,r)
    # Holdout only after selection; refit on search subset + full validation? use same search train to estimate validation-selected models.
    for name in dict.fromkeys(['baseline',winner]):
        rec=r['results'][name];cols=baseline_cols+rec['ids'];p=[pos[i] for i in cols];m=fit(xx[np.ix_(tr,p)],yy[tr],cols,cats,rec['rounds'],cfg['threads']);rec['holdout']=metric(yy[ho],m.predict(xx[np.ix_(ho,p)]));del m;gc.collect()
    r['status']='validation_complete';dump(rp,r)
    if not info['test_verified']:r['status']='validation_only';dump(rp,r);return r
    models={};selections={'baseline':'baseline','selected':winner}
    for arm,name in selections.items():
        if name in models:continue
        rec=r['results'][name];cols=baseline_cols+rec['ids'];p=[pos[i] for i in cols];m=fit(xx[:,p],yy,cols,cats,rec['rounds'],cfg['threads']);models[name]=(m,cols)
    del xx,yy;gc.collect()
    handles={a:out/f'submission_{a}.csv.tmp' for a in selections};n=0;seen=[];header_id={'avazu':'id','ieee':'TransactionID','criteo':'Id'}[job];header_pred={'avazu':'click','ieee':'isFraud','criteo':'Predicted'}[job]
    for d in chunks(job,False,test):
        guard();length=len(d);ids=(np.arange(60000000+n,60000000+n+length) if job=='criteo' else d[header_id].to_numpy());n+=length;seen.append(pd.Index(ids));x,k,_,_=encode(job,d,raw,cats);pred={}
        for name,(m,cols) in models.items():
            f=np.column_stack([x]+[apply_map(k,allsp[i],maps[i]) for i in cols[len(raw):]]).astype('float32',copy=False);v=m.predict(f);assert np.isfinite(v).all();pred[name]=np.clip(v,1e-7,1-1e-7);del f
        for arm,name in selections.items():pd.DataFrame({header_id:ids,header_pred:pred[name]}).to_csv(handles[arm],mode='w' if n==length else 'a',header=n==length,index=False,float_format='%.10g')
        log('TEST_ROWS',n)
    assert n==TEST[job],f'Test row count {n}'
    ids=seen[0].append(seen[1:]);assert ids.is_unique and not ids.hasnans
    if job!='criteo':
        sf=find(['sampleSubmission.gz','sampleSubmission.csv','sample_submission.csv','sample_submission.csv.gz','sampleSubmission.csv.gz']);s=pd.read_csv(sf,usecols=[header_id],dtype={header_id:'string' if job=='avazu' else 'int64'},compression='gzip' if sf.suffix=='.gz' else None);expected=pd.Index(s[header_id]);assert expected.is_unique and len(expected)==n and expected.difference(ids).empty and ids.difference(expected).empty,'Submission ID set mismatch'
        # Submission uses explicit IDs, so test order need not match template order.
    r['files']={}
    for arm,f in handles.items():
        dest=out/f'submission_{arm}.csv';f.replace(dest);r['files'][arm]=dict(name=dest.name,rows=n,sha256=digest(dest),header=[header_id,header_pred])
    r['status']='complete';dump(rp,r);log('SUBMISSIONS_VALIDATED',n,winner);return r

def tests():
    k={'a':np.array([1,1,2],dtype='uint64'),'b':np.array([2,3,3],dtype='uint64')};y=np.array([0,1,1]);q={'a':np.array([1,2,3],dtype='uint64'),'b':np.array([0,0,0],dtype='uint64')};s=dict(op='nunique',keys=['a'],target='b');np.testing.assert_allclose(apply_map(q,s,fit_map(k,y,s)),np.log1p([2,1,0]),rtol=1e-6)
    s=dict(op='rate',keys=['a']);np.testing.assert_allclose(apply_map(q,s,fit_map(k,y,s))[-1],2/3,rtol=1e-6)
    log('TRANSFER_SUBMISSION_TESTS_OK')
def main():
    tests();log('TRANSFER_SUBMISSION_V1',CFG['job'],CFG['plan_hash']);tr,te,info=preflight(CFG['job']);workflow(CFG,tr,te,info,OUT)


CFG={'source_hashes': {'benchmarks/saturation-v1/plan.json': '48fa1c64258e4ec35946ddc5740b6e39d37ccbdd886500879b2644f66c417525', 'results/saturation-v1/report.json': '2023a07fd7138a6a52b82c9e317a57d156b4f3a6de3a093e78956488f1bddb95'}, 'worker_sha': '79cf22ef13a98cc7107ce0e2cf68986c0f494a3fcd31fc0520728e9b11606965', 'seed': 20261201, 'notes': ['Exploratory engineering; no new confirmatory scientific evidence. Same frozen dataset-specific L3 selection votes, translated into fixed earlier-history count/nunique features (not original streaming semantics).', 'Conventional baseline includes raw fields, historical count and smoothed label rates; reference labels come only from earliest disjoint time block. Reference not used as model training rows.', 'Large datasets uniformly sampled for training; full official test predictions where verified. Holdout is evaluated after selection; no claim of leaderboard competitiveness until scored.', 'Criteo uses original row ordinal and checksum-verified test.txt; if absent/mismatched, validation only.'], 'roles': ['device_ip', 'app_id', 'device_id', 'device_model', 'site_id'], 'specs': {'7425337b0055ef37c754': {'op': 'count', 'keys': ['site_id']}, '909d802d22477a2976b8': {'op': 'nunique', 'keys': ['device_id', 'device_ip', 'device_model'], 'target': 'app_id'}, '8446ccb169f44f6fc72a': {'op': 'count', 'keys': ['app_id', 'device_id', 'device_ip', 'device_model']}, 'fc13d9a06165f78701ba': {'op': 'count', 'keys': ['device_id']}, '7cfb76d14e6639f0b4c1': {'op': 'nunique', 'keys': ['device_ip'], 'target': 'site_id'}, 'a937cc3fed5f2921d254': {'op': 'count', 'keys': ['app_id', 'device_ip', 'device_model']}, 'bca922dbab53ce35bf97': {'op': 'nunique', 'keys': ['site_id'], 'target': 'device_id'}, 'fdb80be6c99ce7ef9ec6': {'op': 'count', 'keys': ['app_id', 'device_id']}, 'a808f29867f616bdfb6b': {'op': 'count', 'keys': ['device_id', 'device_ip', 'device_model', 'site_id']}, '5aac519177575249d851': {'op': 'count', 'keys': ['device_model', 'site_id']}, 'c2b2bc96d29287abd8cc': {'op': 'count', 'keys': ['device_ip', 'device_model', 'site_id']}, 'af05c5a43898ae62132d': {'op': 'nunique', 'keys': ['device_ip'], 'target': 'device_id'}, 'ba22a2d8e03e26b74830': {'op': 'nunique', 'keys': ['app_id', 'device_id', 'device_ip'], 'target': 'site_id'}, '55e23074a92ba16b2218': {'op': 'nunique', 'keys': ['app_id', 'device_ip'], 'target': 'site_id'}}, 'groups': {'llm': ['7425337b0055ef37c754', '909d802d22477a2976b8', '8446ccb169f44f6fc72a', 'fc13d9a06165f78701ba', '7cfb76d14e6639f0b4c1', 'a937cc3fed5f2921d254', 'bca922dbab53ce35bf97', 'fdb80be6c99ce7ef9ec6'], 'random': ['fc13d9a06165f78701ba', '8446ccb169f44f6fc72a', '7425337b0055ef37c754', 'a808f29867f616bdfb6b', 'fdb80be6c99ce7ef9ec6', '5aac519177575249d851', 'c2b2bc96d29287abd8cc', 'a937cc3fed5f2921d254'], 'heuristic': ['af05c5a43898ae62132d', '7425337b0055ef37c754', 'ba22a2d8e03e26b74830', 'fc13d9a06165f78701ba', '55e23074a92ba16b2218', 'fdb80be6c99ce7ef9ec6', '8446ccb169f44f6fc72a', 'a808f29867f616bdfb6b'], 'consensus': ['7425337b0055ef37c754', 'fc13d9a06165f78701ba', '8446ccb169f44f6fc72a', 'af05c5a43898ae62132d', 'fdb80be6c99ce7ef9ec6', 'a808f29867f616bdfb6b', 'ba22a2d8e03e26b74830', '5aac519177575249d851']}, 'provenance': {'7425337b0055ef37c754': {'research_id': '19f251b738c4772be27f85c9', 'research_spec': {'keys': ['c4'], 'op': 'count'}, 'votes': {'llm': 4, 'random': 5, 'heuristic': 5, 'consensus': 14}}, '909d802d22477a2976b8': {'research_id': 'ee3c29bf985776a181bb9973', 'research_spec': {'keys': ['c0', 'c2', 'c3'], 'op': 'nunique', 'target': 'c1'}, 'votes': {'llm': 4}}, '8446ccb169f44f6fc72a': {'research_id': '0096748ec17a46e59b506f60', 'research_spec': {'keys': ['c0', 'c1', 'c2', 'c3'], 'op': 'count'}, 'votes': {'llm': 3, 'random': 5, 'heuristic': 1, 'consensus': 9}}, 'fc13d9a06165f78701ba': {'research_id': '02eef80d29113b6b3271f6fe', 'research_spec': {'keys': ['c2'], 'op': 'count'}, 'votes': {'llm': 3, 'random': 7, 'heuristic': 3, 'consensus': 13}}, '7cfb76d14e6639f0b4c1': {'research_id': '1c38594fca27b5ed78e532b8', 'research_spec': {'keys': ['c0'], 'op': 'nunique', 'target': 'c4'}, 'votes': {'llm': 2}}, 'a937cc3fed5f2921d254': {'research_id': 'd055b7f015656d6b87226d22', 'research_spec': {'keys': ['c0', 'c1', 'c3'], 'op': 'count'}, 'votes': {'llm': 2, 'random': 2}}, 'bca922dbab53ce35bf97': {'research_id': '01d0f7c99d9c1c5811bd8b58', 'research_spec': {'keys': ['c4'], 'op': 'nunique', 'target': 'c2'}, 'votes': {'llm': 1}}, 'fdb80be6c99ce7ef9ec6': {'research_id': '5138c310ae20b3c0355d74be', 'research_spec': {'keys': ['c1', 'c2'], 'op': 'count'}, 'votes': {'llm': 1, 'random': 3, 'heuristic': 2, 'consensus': 6}}, 'a808f29867f616bdfb6b': {'research_id': '6ac7e7d723972b552c90a2e9', 'research_spec': {'keys': ['c0', 'c2', 'c3', 'c4'], 'op': 'count'}, 'votes': {'random': 4, 'heuristic': 1, 'consensus': 6}}, '5aac519177575249d851': {'research_id': '83ee459eaf0c9f155e4ba192', 'research_spec': {'keys': ['c3', 'c4'], 'op': 'count'}, 'votes': {'random': 3, 'consensus': 4}}, 'c2b2bc96d29287abd8cc': {'research_id': '1992fb687ca079aaaab48753', 'research_spec': {'keys': ['c0', 'c3', 'c4'], 'op': 'count'}, 'votes': {'random': 2}}, 'af05c5a43898ae62132d': {'research_id': 'c19c09ec08e0b1ca5797571e', 'research_spec': {'keys': ['c0'], 'op': 'nunique', 'target': 'c2'}, 'votes': {'heuristic': 6, 'consensus': 7}}, 'ba22a2d8e03e26b74830': {'research_id': '3b3a8faba88d940fdaae6359', 'research_spec': {'keys': ['c0', 'c1', 'c2'], 'op': 'nunique', 'target': 'c4'}, 'votes': {'heuristic': 4, 'consensus': 4}}, '55e23074a92ba16b2218': {'research_id': '35a75c95ddaddc81b5f0abff', 'research_spec': {'keys': ['c0', 'c1'], 'op': 'nunique', 'target': 'c4'}, 'votes': {'heuristic': 2}}}, 'job': 'avazu', 'comp': 'avazu-ctr-prediction', 'train_cap': 3000000, 'search_cap': 500000, 'valid_cap': 150000, 'rounds': 450, 'threads': 4, 'threshold': 0.0001, 'criteo_train_sha': 'f09ccdc7e76403030cd56455b8c16fde6a2ab73a9e3736a1563ffb0cd02d68fb', 'plan_hash': 'a067f865fbcf23ffa510203c74f68afcef63b7a80183176d7a3eb9cac109df1a'}
if __name__=="__main__":main()
