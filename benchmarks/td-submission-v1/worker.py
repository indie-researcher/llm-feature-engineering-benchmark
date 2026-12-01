"""TalkingData engineering track. No competition labels used in features."""
import gc, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
START=time.monotonic(); CFG={}; OUT=Path('/kaggle/working')
RAW=['ip','app','device','os','channel']; KEYS=[f'c{i}' for i in range(5)]; RENAME=dict(zip(RAW,KEYS)); DTYPES=dict(ip='uint32',app='uint16',device='uint16',os='uint16',channel='uint16',is_attributed='uint8',click_id='uint32'); CHUNK=750000

def log(*x):print(*x,flush=True)
def guard():
    if time.monotonic()-START>7.5*3600:raise RuntimeError('7.5h soft remote limit; report checkpoint retained; lower NEG_RATE/ROUNDS in a new plan if needed')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def dump(p,r):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def find(names):
    root=Path('/kaggle/input')
    for n in names:
        paths=sorted(root.rglob(n));paths=[p for p in paths if 'talkingdata' in str(p).lower()]
        if len(paths)==1:return paths[0]
        if len(paths)>1:raise RuntimeError('Ambiguous competition input: '+str(paths))
    raise FileNotFoundError('Missing '+str(names)+' in '+str(list(root.iterdir())))
def seconds(s):return pd.to_datetime(s,format='%Y-%m-%d %H:%M:%S',errors='raise').to_numpy(dtype='datetime64[s]').astype('int64')
def read_hours(path,training,hours=None,days=None):
    """One UTC hour at a time; monotonic source check; only one hour buffered."""
    cols=RAW+['click_time','is_attributed' if training else 'click_id'];last=None;parts=[];active=None
    for ch in pd.read_csv(path,usecols=cols,dtype={k:v for k,v in DTYPES.items() if k in cols},chunksize=CHUNK):
        guard();t=seconds(ch.pop('click_time'));ch['time']=t;ch=ch.rename(columns=RENAME);hh=t//3600
        if len(t)==0:continue
        if (last is not None and t[0]<last) or np.any(t[1:]<t[:-1]):raise ValueError('Source is not ordered by click_time; refusing unsafe hour partition')
        last=t[-1]; starts=np.r_[0,np.flatnonzero(hh[1:]!=hh[:-1])+1,len(hh)]
        for a,b in zip(starts[:-1],starts[1:]):
            h=int(hh[a]); day=str(np.datetime64(h,'h').astype('datetime64[D]'))
            if active!=h:
                if parts:yield active,pd.concat(parts,ignore_index=True);parts=[]
                active=h
            if (hours is None or h%24 in hours) and (days is None or day in days):parts.append(ch.iloc[a:b].copy())
    if parts:yield active,pd.concat(parts,ignore_index=True)

def sample_index(ids):
    order=np.argsort(ids,kind='stable'); ordered=ids[order]
    if len(ordered)>1 and np.any(ordered[1:]==ordered[:-1]):raise ValueError('Duplicate sample click_id')
    return ordered,order

def locate_ids(ids,ordered,order,seen):
    i=np.searchsorted(ordered,ids)
    if np.any(i>=len(ordered)) or not np.array_equal(ordered[i],ids):raise ValueError('Unknown test click_id')
    p=order[i]
    if len(np.unique(p))!=len(p) or np.any(seen[p]):raise ValueError('Duplicate test click_id')
    seen[p]=True
    return p

def inspect_test(test,sample,expected):
    if list(pd.read_csv(sample,nrows=0).columns)!=['click_id','is_attributed']:raise ValueError('Unexpected submission schema')
    ids=pd.read_csv(sample,usecols=['click_id'],dtype={'click_id':'uint32'}).click_id.to_numpy(copy=True)
    if len(ids)!=expected:raise ValueError(f'Sample row count {len(ids)} != {expected}')
    ordered,order=sample_index(ids);seen=np.zeros(len(ids),dtype=bool)
    hours=set();n=0;last=None
    for x in pd.read_csv(test,usecols=['click_id','click_time'],dtype={'click_id':'uint32'},chunksize=CHUNK):
        guard();locate_ids(x.click_id.to_numpy(),ordered,order,seen);t=seconds(x.click_time)
        if len(t)==0:continue
        if (last is not None and t[0]<last) or np.any(t[1:]<t[:-1]):raise ValueError('Test not in chronological order')
        last=t[-1];hours.update(map(int,np.unique(t//3600%24)));n+=len(x)
    if n!=expected or not seen.all():raise ValueError(f'Incomplete test ID coverage {n}/{expected}')
    return hours,n,ids

def id_sha(ids):return hashlib.sha256(ids.astype('<u4',copy=False).tobytes()).hexdigest()

def feature(d,s):
    k=s['keys'];op=s['op'];g=d.groupby(k,sort=False,observed=True,dropna=False);t=s.get('target')
    if op=='batch_count':x=g['time'].transform('size')
    elif op=='batch_unique':x=g[t].transform('nunique')
    elif op in ('prior_count_row','prior_count_time'):x=g.cumcount()
    elif op in ('prior_unique_row','prior_unique_time'):
        m=(~d.duplicated(k+[t])).astype('int32');x=m.groupby([d[z] for z in k],sort=False,dropna=False).cumsum()-m
    elif op in ('gap','shift'):
        n=s['n'] if s['mode']=='prev' else -s['n'];shift=g['time' if op=='gap' else t].shift(n)
        if op=='shift':x=shift
        else:x=(d.time-shift) if n>0 else (shift-d.time)
    else:raise ValueError(s)
    if op.endswith('_time'):x=x.groupby([d[z] for z in k]+[d.time],sort=False,dropna=False).transform('first')
    return x.to_numpy(dtype='float32')

def make_matrix(d,ix,ids):
    x=np.empty((len(ix),7+len(ids)),dtype='float32')
    for j,k in enumerate(KEYS):x[:,j]=d[k].to_numpy()[ix]
    t=d.time.to_numpy()[ix];x[:,5]=t//3600%24;x[:,6]=t//60%60
    # Per-column full-context computations; only retained rows are stored.
    for j,i in enumerate(ids,7):guard();x[:,j]=feature(d,CFG['specs'][i])[ix]
    return x

def tests():
    d=pd.DataFrame({'c0':[1,1,1,2,1],'c1':[4,5,4,4,6],'time':[0,0,1,2,3]})
    def ck(op,expected,**kw):np.testing.assert_allclose(feature(d,dict(op=op,keys=['c0'],**kw)),expected,equal_nan=True)
    ck('batch_count',[4,4,4,1,4]);ck('batch_unique',[3,3,3,1,3],target='c1');ck('prior_count_row',[0,1,2,0,3]);ck('prior_count_time',[0,0,2,0,3]);ck('prior_unique_row',[0,1,2,0,2],target='c1');ck('prior_unique_time',[0,0,2,0,2],target='c1');ck('gap',[0,1,2,np.nan,np.nan],mode='next',n=1);ck('gap',[np.nan,0,1,np.nan,2],mode='prev',n=1);ck('shift',[np.nan,4,5,np.nan,4],mode='prev',n=1,target='c1')
    np.testing.assert_allclose(calibrate(np.array([.5]),.1),[1/11]);log('TD_SUBMISSION_TESTS_OK')

def load_train(path,hours,ids):
    rng=np.random.default_rng(CFG['seed']);parts={d:[] for d in CFG['train_days']};labels={d:[] for d in parts};raw={d:[0,0] for d in parts};rate=CFG['negative_rate']
    for h,d in read_hours(path,True,hours,set(parts)):
        day=str(np.datetime64(h,'h').astype('datetime64[D]'));y=d.is_attributed.to_numpy(dtype='uint8');assert np.all((y==0)|(y==1));raw[day][0]+=len(y);raw[day][1]+=int(y.sum())
        ix=np.flatnonzero((y==1)|(rng.random(len(y))<rate));parts[day].append(make_matrix(d,ix,ids));labels[day].append(y[ix]);log('TRAIN_HOUR',day,h%24,'context',len(d),'kept',len(ix),'positives',int(y[ix].sum()));del d;gc.collect()
    data={}
    for day in parts:
        if not parts[day]:raise ValueError('Missing training day '+day)
        xx=np.concatenate(parts[day]);yy=np.concatenate(labels[day]);parts[day].clear();labels[day].clear();assert len(np.unique(yy))==2;data[day]=(xx,yy)
    log('TRAIN_DATA',[(d,len(y),int(y.sum())) for d,(x,y) in data.items()]);return data,raw

def calibrate(p,rate):
    p=np.asarray(p,dtype='float64');return np.clip(rate*p/(1-p+rate*p),1e-12,1-1e-12)
def metrics(y,p):
    rate=CFG['negative_rate'];q=calibrate(p,rate);w=np.where(y==1,1.,1./rate)
    return dict(auc=float(roc_auc_score(y,p)),population_logloss_est=float(log_loss(y,q,sample_weight=w,labels=[0,1])))
def params():return dict(objective='binary',metric='auc',learning_rate=.05,num_leaves=63,max_bin=127,min_data_in_leaf=100,feature_fraction=1.,bagging_fraction=.85,bagging_freq=1,lambda_l2=5.,cat_smooth=20,cat_l2=10,max_cat_threshold=32,num_threads=CFG['threads'],seed=CFG['seed'],deterministic=True,force_col_wise=True,verbosity=-1)
def fit(x,y,cols,cats,n,valid=None):
    guard();t=time.monotonic();cat=[j for j,c in enumerate(cols) if c in cats];tr=lgb.Dataset(x[:,cols],label=y,categorical_feature=cat,free_raw_data=True)
    def timeout_cb(env):guard()
    callbacks=[timeout_cb];kw={}
    if valid is not None:
        vx,vy=valid;va=lgb.Dataset(vx[:,cols],label=vy,reference=tr,categorical_feature=cat,free_raw_data=True);kw=dict(valid_sets=[va],valid_names=['validation']);callbacks.append(lgb.early_stopping(45,first_metric_only=True,verbose=False))
    m=lgb.train(params(),tr,num_boost_round=n,callbacks=callbacks,**kw);m.free_dataset();log('FIT',len(cols),'rounds',m.current_iteration(),'seconds',round(time.monotonic()-t,1));gc.collect();return m

def predict(m,x,cols):
    p=np.empty(len(x),dtype='float64')
    for a in range(0,len(x),250000):guard();p[a:a+250000]=m.predict(x[a:a+250000,cols],num_threads=CFG['threads'])
    if not np.all(np.isfinite(p)):raise ValueError('Nonfinite predictions')
    return p

def workflow(train,test,sample,out,expected,supplement=None):
    out.mkdir(parents=True,exist_ok=True);rp=out/'submission_report.json';r=dict(status='running',plan_hash=CFG['plan_hash'],negative_rate=CFG['negative_rate'],protocol=CFG['notes'],groups=CFG['groups'],omitted_groups=CFG.get('omitted_groups',[]),unsupported_skipped=CFG.get('unsupported_skipped',{}),provenance=CFG['provenance'],source_hashes=CFG['source_hashes'],software=dict(lightgbm=lgb.__version__,pandas=pd.__version__,numpy=np.__version__))
    dump(rp,r);hours,n,sample_ids=inspect_test(test,sample,expected);r['sample_id_sha256']=id_sha(sample_ids);r['submission_order']='sample template';r['test_hours_utc']=sorted(hours);r['test_rows']=n;r['test_context']='test_supplement (unlabeled, tuple-matched)' if supplement else 'official test only (supplement absent; distribution mismatch possible)';dump(rp,r);log('TEST_PREFLIGHT_OK',n,sorted(hours));ids=list(CFG['specs']);col={i:j for j,i in enumerate(ids,7)};raw=list(range(7));base=raw+[col[i] for i in CFG['base']];cats=set(range(6))|{col[i] for i in ids if CFG['specs'][i]['op']=='shift'}
    # Use a fixed sorted column order, including for all group ablations.
    arms={'raw':raw,'baseline':base};arms.update({name:sorted(set(base)|{col[i] for i in v}) for name,v in CFG['groups'].items()});arms['all_candidates']=sorted(set(base)|{col[i] for v in CFG['groups'].values() for i in v});r['arm_features']={k:[ids[i-7] for i in v if i>=7] for k,v in arms.items()}
    data,raw_counts=load_train(train,hours,ids);d0,d1,d2=CFG['train_days'];tx,ty=data[d0];vx,vy=data[d1];hx,hy=data[d2];r['days']={d:dict(rows=len(y),positives=int(y.sum()),context_rows=raw_counts[d][0],context_positives=raw_counts[d][1]) for d,(x,y) in data.items()};r['validation']={};dump(rp,r)
    models={};preds={};iters={}
    for name,cols in arms.items():
        log('VALIDATE',name);m=fit(tx,ty,cols,cats,CFG['rounds'],(vx,vy));p=predict(m,vx,cols);models[name]=m;preds[name]=p;iters[name]=m.current_iteration();r['validation'][name]={**metrics(vy,p), 'rounds':iters[name],'width':len(cols)};dump(rp,r)
    baseline_auc=r['validation']['baseline']['auc'];threshold=CFG['validation_threshold'];r['validation_deltas']={k:v['auc']-baseline_auc for k,v in r['validation'].items()};best=max([k for k in arms if k not in ('raw','baseline')],key=lambda k:(r['validation'][k]['auc'],k));chosen=['baseline'];weights=[1.]
    if r['validation'][best]['auc']>=baseline_auc+threshold:
        chosen=[best];weights=[1.]
        # Predeclared 50/50 blend; choice uses validation only. Blend calibrated probabilities.
        z=.5*calibrate(preds['baseline'],CFG['negative_rate'])+.5*calibrate(preds[best],CFG['negative_rate']);auc=float(roc_auc_score(vy,z));r['validation_blend_auc']=auc
        if auc>=r['validation'][best]['auc']+threshold:chosen=['baseline',best];weights=[.5,.5]
    r['selection']=dict(arms=chosen,weights=weights,baseline_auc=baseline_auc,threshold=threshold,locked_before_holdout=True,rounds={k:iters[k] for k in set(chosen+['baseline'])});dump(rp,r);log('SELECTION_LOCKED',r['selection'])
    def holdout(names,weights):
        p=sum(w*calibrate(predict(models[k],hx,arms[k]),CFG['negative_rate']) for k,w in zip(names,weights));w=np.where(hy==1,1.,1./CFG['negative_rate']);return dict(auc=float(roc_auc_score(hy,p)),population_logloss_est=float(log_loss(hy,p,sample_weight=w,labels=[0,1])))
    r['holdout']={'baseline':holdout(['baseline'],[1.]),'selected':holdout(chosen,weights)};r['holdout']['selected_minus_baseline_auc']=r['holdout']['selected']['auc']-r['holdout']['baseline']['auc'];dump(rp,r);log('HOLDOUT',r['holdout'])
    # No holdout-based model switch. Refit both arms on all three observed days.
    del models,preds,tx,ty,vx,vy,hx,hy;gc.collect();xx=np.concatenate([data[d][0] for d in CFG['train_days']]);yy=np.concatenate([data[d][1] for d in CFG['train_days']]);del data;gc.collect();final={}
    for name in sorted(set(chosen+['baseline'])):
        log('REFIT',name);final[name]=fit(xx,yy,arms[name],cats,iters[name]);final[name].save_model(str(out/f'model_{name}.txt'))
    del xx,yy;gc.collect();r['status']='predicting';dump(rp,r)
    files={'baseline':out/'submission_baseline.csv','selected':out/'submission.csv'};tmp={k:p.with_suffix('.csv.tmp') for k,p in files.items()};count=0
    ordered,order=sample_index(sample_ids);seen=np.zeros(n,dtype=bool);pred_out={k:np.empty(n,dtype='float64') for k in files}
    # Use the permitted supplementary test set as unlabeled feature context. Map on
    # all five identifiers plus timestamp, never supplement click_id (different IDs).
    # Indistinguishable duplicate tuples receive the average of matching predictions.
    supp=iter(read_hours(supplement,False,hours)) if supplement else None; sh=next(supp,None) if supp else None;r['supplement_audit']=[]
    finalids=[i for i in ids if any(col[i] in arms[k] for k in final)];finalcol={i:j for j,i in enumerate(finalids,7)};remap={old:finalcol[i] for i,old in col.items() if i in finalcol};remap.update({i:i for i in range(7)});predcols={k:[remap[i] for i in arms[k]] for k in final}
    for h,d in read_hours(test,False):
        if supp is not None:
            while sh is not None and sh[0]<h:sh=next(supp,None)
            if sh is None or sh[0]!=h:raise ValueError(f'Supplement lacks official test hour {h}')
            ctx=sh[1];keys=KEYS+['time'];u=d[keys].drop_duplicates().reset_index(drop=True);u['_key']=np.arange(len(u),dtype='int32');off=d[keys].merge(u,on=keys,how='left',sort=False,validate='many_to_one')['_key'].to_numpy();assert len(off)==len(d)
            z=ctx[keys].copy();z['_ix']=np.arange(len(ctx),dtype='int32');matches=z.merge(u,on=keys,how='inner',sort=False,validate='many_to_one');ix=matches['_ix'].to_numpy();kid=matches['_key'].to_numpy();cnt=np.bincount(kid,minlength=len(u));need=np.bincount(off,minlength=len(u));assert len(cnt)==len(need) and np.all(cnt>=need),'Official rows not a multiset subset of supplement';del z,matches,u
            x=make_matrix(ctx,ix,finalids);pred={}
            for k,m in final.items():
                p=calibrate(predict(m,x,predcols[k]),CFG['negative_rate']);pred[k]=(np.bincount(kid,weights=p,minlength=len(cnt))/cnt)[off]
            r['supplement_audit'].append(dict(hour=int(h%24),context_rows=len(ctx),official_rows=len(d),matched_context_rows=len(ix),ambiguous_official_rows=int(np.sum(cnt[off]>1))));del ctx,ix,kid,cnt,need,off;sh=next(supp,None)
        else:
            x=make_matrix(d,np.arange(len(d)),finalids);pred={k:calibrate(predict(m,x,predcols[k]),CFG['negative_rate']) for k,m in final.items()}
        p0=pred['baseline'];p1=sum(w*pred[k] for k,w in zip(chosen,weights));click=d.click_id.to_numpy()
        positions=locate_ids(click,ordered,order,seen)
        for name,p in [('baseline',p0),('selected',p1)]:
            assert len(p)==len(click) and np.all(np.isfinite(p)) and np.all((p>=0)&(p<=1));pred_out[name][positions]=p
        count+=len(click);log('TEST_HOUR',h%24,'rows',len(click),'total',count);del x,d,pred;gc.collect()
    if count!=n or not seen.all():raise ValueError(f'Incomplete test predictions: {count}/{n}')
    del ordered,order,seen,sh,supp;gc.collect()
    for k,p in tmp.items():
        for a in range(0,n,CHUNK):
            guard();z=slice(a,min(a+CHUNK,n));pd.DataFrame({'click_id':sample_ids[z],'is_attributed':pred_out[k][z]}).to_csv(p,mode='w' if a==0 else 'a',header=a==0,index=False,float_format='%.10g')
    del pred_out,sample_ids;gc.collect()
    r['files']={}
    for k,p in files.items():tmp[k].replace(p);r['files'][k]=dict(name=p.name,rows=count,sha256=sha(p),bytes=p.stat().st_size)
    r['status']='complete';r['elapsed_seconds']=time.monotonic()-START;dump(rp,r);log('SUBMISSIONS_COMPLETE',r['files']);return r

def main():
    log('TD_CLICK_ID_FIX_V3',CFG['plan_hash']);tests();train=find(['train.csv','train.csv.gz']);test=find(['test.csv','test.csv.gz']);sample=find(['sampleSubmission.csv','sample_submission.csv','sampleSubmission.csv.gz']);
    try:supp=find(['test_supplement.csv','test_supplement.csv.gz'])
    except FileNotFoundError:supp=None;log('SUPPLEMENT_MISSING: using official test only; see report limitation')
    workflow(train,test,sample,OUT,18790469,supp)
