#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
base=benchmarks/transfer-submission-v1
out=results/transfer-submission-v1
jobs=(avazu ieee criteo)
field(){ python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]])' "$base/kernels.json" "$1" "$2"; }
verify(){ python3 - "$base" <<'PY'
import hashlib,json,sys
from pathlib import Path
b=Path(sys.argv[1]);p=json.loads((b/'plan.json').read_text());m=json.loads((b/'integrity.json').read_text());m.update(p['configs']['avazu']['source_hashes']);
for f,h in m.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,'Integrity mismatch '+f
PY
}
setup(){
 if [[ -f "$base/plan.json" ]];then verify;echo 'Existing frozen plan reused';return;fi
 git diff --cached --quiet || { echo 'Unstage unrelated files first';return 1; }
 mkdir -p "$base" "$out"
  cat > "$base/worker.py" <<'TRANSFER_EMBED_worker_py'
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

TRANSFER_EMBED_worker_py
  cat > "$base/prepare.py" <<'TRANSFER_EMBED_prepare_py'
import json, hashlib, os, sys
from collections import Counter
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
COMPS={'avazu':'avazu-ctr-prediction','ieee':'ieee-fraud-detection','criteo':'criteo-display-ad-challenge'}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def fid(s):return hashlib.sha256(json.dumps(s,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:20]
def design(plan,report,job):
    d=report['jobs'][job];roles=d['data']['roles']; mapping={f'c{i}':v for i,v in enumerate(roles)}; specs={};groups={};source={}
    for kind in ('llm','random','heuristic','consensus'):
        arms=[a for a in d['selected'] if kind=='consensus' or (kind=='random' and '-null' in a) or a.endswith('-'+kind)];votes=Counter(i for a in arms for i in d['selected'][a]['L3']);ids=[]
        for i in sorted(votes,key=lambda i:(-votes[i],i)):
            s=plan['specs'][i];assert s['op'] in ('count','nunique');t=dict(op=s['op'],keys=sorted(mapping[k] for k in s['keys']))
            if s['op']=='nunique':t['target']=mapping[s['target']]
            j=fid(t);specs[j]=t;source.setdefault(j,{'research_id':i,'research_spec':s,'votes':{}})['votes'][kind]=votes[i];ids.append(j)
            if len(ids)>=8:break
        if ids:groups[kind]=ids
    assert len(groups)>=3 and specs
    return dict(roles=roles,specs=specs,groups=groups,provenance=source)
def main():
    p=ROOT/'benchmarks/saturation-v1/plan.json';r=ROOT/'results/saturation-v1/report.json';plan=read(p);report=read(r);assert report['status']=='complete' and report['plan_hash']==sha(p),'Saturation report/plan mismatch';assert all(report['jobs'][j]['status']=='complete' for j in COMPS)
    user=os.getenv('KUSER') or read(ROOT/'legacy/kernel-metadata.json')['id'].split('/')[0];gpu=int(os.getenv('GPU_HOSTS','2'));assert gpu in (0,1,2)
    common=dict(source_hashes={str(q.relative_to(ROOT)):sha(q) for q in (p,r)},worker_sha=sha(B/'worker.py'),seed=20261201,notes=['Exploratory engineering; no new confirmatory scientific evidence. Same frozen dataset-specific L3 selection votes, translated into fixed earlier-history count/nunique features (not original streaming semantics).','Conventional baseline includes raw fields, historical count and smoothed label rates; reference labels come only from earliest disjoint time block. Reference not used as model training rows.','Large datasets uniformly sampled for training; full official test predictions where verified. Holdout is evaluated after selection; no claim of leaderboard competitiveness until scored.','Criteo uses original row ordinal and checksum-verified test.txt; if absent/mismatched, validation only.'])
    configs={}
    for j in COMPS:
        cap=int(os.getenv('TRAIN_CAP','3000000')) if j!='ieee' else 590540
        cfg=dict(**common,**design(plan,report,j),job=j,comp=COMPS[j],train_cap=cap,search_cap=int(os.getenv('SEARCH_CAP','500000')),valid_cap=int(os.getenv('VALID_CAP','150000')),rounds=int(os.getenv('ROUNDS','450')),threads=int(os.getenv('THREADS','4')),threshold=.0001,criteo_train_sha=report['jobs']['criteo']['data']['source_train_sha256'])
        assert 100000<=cap<=6000000 and 10000<=cfg['search_cap']<=1000000 and 10000<=cfg['valid_cap']<=300000 and 50<=cfg['rounds']<=1000 and 1<=cfg['threads']<=16
        configs[j]=cfg
    testmirror=os.getenv('CRITEO_TEST_DATASET','').strip();mirror='mrkmakr/criteo-dataset';sources=list(dict.fromkeys([mirror]+([testmirror] if testmirror else [])));assert all('/' in x for x in sources)
    planout=dict(configs=configs,gpu_hosts=gpu,criteo_sources=sources);dump(B/'plan.json',planout);ph=sha(B/'plan.json');kernels={};paths=[B/'worker.py',B/'prepare.py',B/'verify.py',B/'PROTOCOL.md',B/'plan.json']
    for j,cfg in configs.items():
        slug=f'blind-transfer-{ph[:8]}-{j}';path=ROOT/'kaggle'/slug;path.mkdir(parents=True,exist_ok=False);rel=str(path.relative_to(ROOT));gpu_on=j in (['avazu','criteo'] if gpu==2 else ['criteo'] if gpu==1 else [])
        md=dict(id=f'{user}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=gpu_on,enable_tpu=False,enable_internet=False,dataset_sources=sources if j=='criteo' else [],competition_sources=[] if j=='criteo' else [COMPS[j]],kernel_sources=[])
        dump(path/'kernel-metadata.json',md);text=(B/'worker.py').read_text()+'\nCFG='+repr({**cfg,'plan_hash':ph})+'\nif __name__=="__main__":main()\n';compile(text,str(path/'run.py'),'exec');(path/'run.py').write_text(text);kernels[j]=dict(id=md['id'],path=rel,comp=COMPS[j]);paths.extend([path/'run.py',path/'kernel-metadata.json'])
    dump(B/'kernels.json',kernels);paths.append(B/'kernels.json');dump(B/'integrity.json',{str(q.relative_to(ROOT)):sha(q) for q in paths});print('Frozen',ph,'kernels',kernels)
if __name__=='__main__':main()

TRANSFER_EMBED_prepare_py
  cat > "$base/verify.py" <<'TRANSFER_EMBED_verify_py'
import csv, hashlib, json, math, sys
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def verify(job,out):
    r=json.loads((out/'submission_report.json').read_text());assert r['job']==job and r['plan_hash']==sha(B/'plan.json') and r['selection_sealed'];assert r['status'] in ('complete','validation_only');assert 'holdout' in r['results']['baseline'] and 'holdout' in r['results'][r['selected']]
    if r['status']=='validation_only':assert job=='criteo' and not r['source']['test_verified'];print(job,'validation only; no competition submission');return r
    assert r['source']['test_verified'];expected={'avazu':(4577464,['id','click']),'ieee':(506691,['TransactionID','isFraud']),'criteo':(6042135,['Id','Predicted'])}[job]
    for arm in ('baseline','selected'):
        m=r['files'][arm];p=out/f'submission_{arm}.csv';assert m['name']==p.name and m['rows']==expected[0] and m['header']==expected[1] and sha(p)==m['sha256'];n=0
        with p.open(newline='') as f:
            rd=csv.reader(f);assert next(rd)==expected[1]
            for row in rd:
                assert len(row)==2 and row[0] and math.isfinite(float(row[1])) and 0<=float(row[1])<=1
                if job=='criteo':assert int(row[0])==60000000+n
                n+=1
        assert n==expected[0]
    print(job,'CSV checks OK; selected:',r['selected']);return r
if __name__=='__main__':verify(sys.argv[1],Path(sys.argv[2]))

TRANSFER_EMBED_verify_py
  cat > "$base/PROTOCOL.md" <<'TRANSFER_EMBED_PROTOCOL_md'
# Engineering transfer submission track

This track is separate from the frozen scientific experiments. It makes no claim that LLM search is superior or that its baseline is leaderboard competitive before an actual score is returned.

- Source: completed saturation plan and report, with matching SHA-256. For each dataset, take up to eight distinct L3 validation-selected count/nunique structures per proposal family (LLM, matched random, heuristic, all-arm consensus), ranked by selection frequency. Translate anonymous roles back to original columns using the dataset-specific report. Compare each pool, the union, and the union of the two best validation pools. Exclude exact baseline duplicates. All past holdouts are considered inspected.
- Features are adapted to a fixed, earlier, disjoint history reference: log group frequency, log distinct count and smoothed label rate (baseline only). This is not a replication of the saturation stream-count semantics. No labels from later blocks or competition test are used for feature computation. The reference is intentionally not used for supervised model training; it remains fixed through final refit, avoiding self-label target encoding. Hashing introduces collision risk. All raw fields are included where representable. IEEE includes raw transaction/identity, amount and time features, and card/address/device frequency/rate pairs; CTR tasks include per-field and cross-field frequencies/rates. This is a practical LightGBM starting baseline, not a reconstruction of competition winners' models.
- Avazu: Oct 21–22 history, Oct 23–28 training, Oct 29 validation, Oct 30 holdout. IEEE: first 20% of elapsed time history, next 60% training, next 10% validation, final 10% holdout. Criteo: same fraction of row order, not actual timestamps. Criteo train/test released order must be respected. The large training datasets are scanned and uniformly sampled (default expected 3M rows, configurable to 6M); IEEE uses all rows except history/reference and search caps. Search train/validation caps 500k/150k. Native log loss for Avazu/Criteo and ROC AUC for IEEE determine selection; AUC and log loss both reported. Baseline retained unless validation gain exceeds 0.0001. Holdout metrics for baseline and selected model only. Final refit uses all sampled non-reference labeled rows. All verified competition test rows predicted in chunks. No calibration on test or leaderboard-based selection.
- Criteo test is optional: exact original released `test.txt` MD5 `94ccf2787a67fd3d6e78a62129af0ed9`, training SHA-256 from completed saturation report, expected 6,042,135 test rows. Only then reconstruct competition IDs 60000000..66042134, in row order. Otherwise finish validation only; never submit a substitute labeled test split. Avazu and IEEE require official test and sample submission ID set match. Prediction files are hashed and locally revalidated. File submission is explicit (`submit-all` or `night-submit`) and guarded against duplicate content; a failed/ambiguous attempt requires manual review. Local polling is bounded; no autonomous continuation after shell exits. No LLM or TPU usage. GPU-hosted kernels run CPU LightGBM and can consume GPU allocation.
- Public references: https://www.kaggle.com/competitions/avazu-ctr-prediction/data ; https://www.kaggle.com/competitions/ieee-fraud-detection/data ; https://github.com/ycjuan/kaggle-2014-criteo (published test checksum) ; https://www.kaggle.com/competitions/criteo-display-ad-challenge/discussion/9985 (competition host confirms release removes IDs) ; https://gist.github.com/myui/aaeef548a17eb90c4e88f824c3ca1bcd (ID reconstruction). Access to original test data and acceptance of late submissions are not guaranteed. Review competition and dataset terms before use.

TRANSFER_EMBED_PROTOCOL_md
 python3 "$base/prepare.py"
 printf '%s\n' '*.csv' '*.csv.tmp' '*.log' '*.attempted' 'download/' > "$out/.gitignore"
 paths=();for j in "${jobs[@]}";do paths+=("$(field "$j" path)");done
 git add -f -- "$base" "$out/.gitignore" "${paths[@]}"
 git commit -m 'Freeze Avazu IEEE Criteo engineering submission track' -- "$base" "$out/.gitignore" "${paths[@]}"
}
status_one(){ kaggle kernels status "$(field "$1" id)"; }
push_one(){
 local j=$1;mkdir -p "$out/$j";local mark="$out/$j/push.attempted"
 if [[ -e "$mark" ]];then echo "$j already attempted; use retry if failed";return 0;fi
 date -Is > "$mark"
 kaggle kernels push -p "$(field "$j" path)" 2>&1 | tee "$out/$j/push.log"
 grep -qi 'successfully pushed' "$out/$j/push.log"
}
retry(){
 verify;local j=$1 s;s=$(status_one "$j" 2>&1 || true);echo "$s"
 if grep -qiE 'KernelWorkerStatus\.(RUNNING|QUEUED|COMPLETE)' <<< "$s";then echo 'Active or complete; refusing retry';return 1;fi
 if ! grep -qiE 'KernelWorkerStatus\.(ERROR|CANCELLED|CANCELED)|Cannot access kernel|not found|404' <<< "$s";then echo 'Unknown status; refusing retry';return 1;fi
 rm -f "$out/$j/push.attempted";push_one "$j"
}
collect_one(){
 local j=$1 s;s=$(status_one "$j" 2>&1 || true);echo "$s";grep -q 'KernelWorkerStatus.COMPLETE' <<< "$s" || return 1
 mkdir -p "$out/$j/download";rm -f "$out/$j/download/"submission_{report.json,baseline.csv,selected.csv}
 kaggle kernels output "$(field "$j" id)" -p "$out/$j/download" || return 1
 python3 "$base/verify.py" "$j" "$out/$j/download" || return 1
 for f in submission_report.json submission_baseline.csv submission_selected.csv;do [[ ! -f "$out/$j/download/$f" ]] || mv "$out/$j/download/$f" "$out/$j/$f";done
}
submit_one(){
 local j=$1;python3 "$base/verify.py" "$j" "$out/$j" || return 1
 local s;s=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["status"])' "$out/$j/submission_report.json")
 if [[ $s != complete ]];then echo "$j validation-only; no submission";return 0;fi
 local arm h marker;for arm in baseline selected;do
  h=$(sha256sum "$out/$j/submission_$arm.csv"|cut -d' ' -f1);marker="$out/$j/submit-$h.attempted"
  if [[ -e $marker ]];then echo "$j $arm already attempted (or identical predictions); check scores";continue;fi
  date -Is > "$marker"
  kaggle competitions submit "$(field "$j" comp)" -f "$out/$j/submission_$arm.csv" -m "Research transfer $j $arm ${h:0:10}" 2>&1 | tee "$out/$j/submit-$arm.log" || { echo 'Submission failed or uncertain; inspect log before clearing marker';return 1; }
 done
}
all(){ local cmd=$1 j rc=0;shift;for j in "${jobs[@]}";do echo "=== $j ==="; "$cmd" "$j" "$@" || rc=1;done;return "$rc"; }
scores_one(){ kaggle competitions submissions "$(field "$1" comp)"; }
wait_submit(){
 local end=$((SECONDS+6600)) j s pending rc;while (( SECONDS<end ));do
  pending=0;rc=0
  for j in "${jobs[@]}";do
   [[ ! -e "$out/$j/auto.done" ]] || continue
   s=$(status_one "$j" 2>&1 || true);echo "$s"
   if grep -q 'KernelWorkerStatus.COMPLETE' <<< "$s";then
    if collect_one "$j" && submit_one "$j";then touch "$out/$j/auto.done";else rc=1;fi
   elif grep -qE 'KernelWorkerStatus\.(RUNNING|QUEUED)' <<< "$s";then pending=1
   else rc=1;fi
  done
  if (( !pending ));then return "$rc";fi;sleep 120
 done
 echo 'Local polling ended after 110 minutes; remote jobs continue. Resume with wait-submit.'
}
case ${1:-} in
 setup) setup;;
 night) setup;verify;all push_one;;
 night-submit) setup;verify;all push_one || true;wait_submit;;
 push) verify;if [[ ${2:-} ]];then push_one "$2";else all push_one;fi;;
 status) verify;all status_one;;
 logs) verify;kaggle kernels logs "$(field "${2:?job}" id)";;
 retry) retry "${2:?job}";;
 collect) verify;if [[ ${2:-} ]];then collect_one "$2";else all collect_one;fi;;
 submit-all) verify;if [[ ${2:-} ]];then submit_one "$2";else all submit_one;fi;;
 wait-submit) verify;wait_submit;;
 scores) verify;all scores_one;;
 *) echo "Usage: $0 {setup|night|night-submit|push [job]|status|logs job|retry job|collect [job]|submit-all [job]|wait-submit|scores}";exit 1;;
esac
