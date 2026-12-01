#!/usr/bin/env bash
set -euo pipefail
SELF=$(realpath "$0")
if [[ ${TD_FINAL_LIMITED:-0} != 1 ]]; then
  export TD_FINAL_LIMITED=1
  exec timeout --kill-after=15s 110m bash "$SELF" "$@"
fi
cd "$(git rev-parse --show-toplevel)"
base=benchmarks/td-submission-v1
out=results/td-submission-v1
comp=talkingdata-adtracking-fraud-detection
verify() {
  python3 - "$base" <<'PYVERIFY'
import hashlib,json,sys
from pathlib import Path
b=Path(sys.argv[1]);p=json.loads((b/'plan.json').read_text())
for f,h in {**json.loads((b/'integrity.json').read_text()),**p['source_hashes']}.items():
    if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise SystemExit('Frozen file changed: '+f)
print('Frozen payload and source hashes verified.')
PYVERIFY
}
field() { python3 - "$base/kernel.json" "$1" <<'PYFIELD'
import json,sys
print(json.load(open(sys.argv[1]))[sys.argv[2]])
PYFIELD
}
setup() {
  if [[ -f "$base/integrity.json" ]]; then verify;return;fi
  [[ ! -f "$base/plan.json" ]] || { echo 'Incomplete plan: inspect the directory before proceeding.' >&2; return 1; }
  [[ -f results/saturation-v1/report.json && -f data/confirmation_plan.json ]] || { echo 'Run from the finalized blind-feature-discovery repository.' >&2;return 1; }
  git diff --cached --quiet || { echo 'Unstage unrelated changes first.' >&2;return 1; }
  mkdir -p "$base" "$out"
  cat > "$base/prepare.py" <<'TD_FINAL_EMBED_prepare_py'
import csv, json, hashlib, os, sys
from pathlib import Path
from collections import Counter, defaultdict
B=Path(__file__).resolve().parent; ROOT=B.parents[1]
KEYS=set(f'c{i}' for i in range(5)); COMP='talkingdata-adtracking-fraud-detection'
def canon(s):return json.dumps(s,sort_keys=True,separators=(',',':'),allow_nan=False)
def fid(s):return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def norm(s,grammar):
    op=s.get('op'); k=sorted(s.get('keys',[])); t=s.get('target')
    if not k or len(set(k))!=len(k) or not set(k)<=KEYS:return None
    if op=='count':return dict(op='batch_count' if grammar=='legacy' else 'prior_count_time',keys=k)
    if op=='cumcount':return dict(op='prior_count_row',keys=k)
    if op=='nunique' and t in KEYS-set(k):return dict(op={'legacy':'batch_unique','confirmation':'prior_unique_row','saturation':'prior_unique_time'}[grammar],keys=k,target=t)
    if op=='lag' and grammar=='legacy' and s.get('dir') in ('prev','next') and s.get('k') in (1,2,3):return dict(op='gap',keys=k,n=int(s['k']),mode=s['dir'])
    if op=='lag' and grammar=='confirmation' and t in KEYS-set(k) and s.get('mode')=='prev' and isinstance(s.get('n'),int) and 1<=s['n']<=1000:return dict(op='shift',keys=k,target=t,n=s['n'],mode='prev')
    return None

def design(census,confirm,conf_report,sat,sat_report,full_census=()):
    base=[]
    def add(op,keys,**kw):base.append(dict(op=op,keys=sorted(keys.split()),**kw))
    for k in ['c0','c1','c4','c0 c1','c0 c4','c0 c2','c0 c3','c1 c4','c1 c3','c0 c1 c3','c0 c1 c2 c3']:add('batch_count',k)
    for k,t in [('c0','c1'),('c0','c3'),('c0','c4'),('c0','c2'),('c1','c4'),('c0 c1','c4'),('c0 c2','c1')]:add('batch_unique',k,target=t)
    for k in ['c0','c0 c1','c0 c4','c1 c4']:add('prior_count_row',k)
    for k in ['c0','c0 c1','c0 c4','c0 c1 c2 c3','c0 c2','c0 c3']:
        for mode in ('prev','next'):add('gap',k,n=1,mode=mode)
    allspec={fid(s):s for s in base}; baseids=list(allspec); provenance=defaultdict(list); groups={}; rejected=Counter(); omitted=[]
    def group(name,ranked,grammar,cap=8):
        ids=[]
        for s,src,score in ranked:
            n=norm(s,grammar)
            if n is None:rejected[name]+=1;continue
            i=fid(n)
            if i in baseids or i in ids:continue
            allspec[i]=n;ids.append(i);provenance[i].append(dict(group=name,source=src,source_spec=s,source_score=score))
            if len(ids)>=cap:break
        if not ids:omitted.append(name);return
        groups[name]=ids
    needle={'op':'lag','keys':['c0','c1','c3'],'k':1,'dir':'next'}
    rows=[(json.loads(r['canon']),'census_proxy',float(r['d_proxy'])) for r in census]
    rows.sort(key=lambda x:-x[2]);needle_row=next((x for x in rows if x[0]==needle),None)
    if needle_row is None:raise ValueError('Expected historical needle absent from census')
    full=sorted([(json.loads(r['spec']),'census_full_single',float(r['d_full_single'])) for r in full_census],key=lambda x:-x[2])
    needle_full=next((x for x in full if x[0]==needle),needle_row)
    group('census',[needle_full]+full+rows,'legacy')
    scores=conf_report['selected_single_replication']['scores'];dev=confirm['dev_scores']; specs=confirm['specs']
    for name,kinds in [('llm',{'llm'}),('mixed',{'mixed'}),('matched_random',{'control'})]:
        ids={i for a in confirm['arms'] if a['kind'] in kinds for i in a['selected']}
        ranked=sorted(ids,key=lambda i:(i not in scores,-scores.get(i,dev[i]),-dev[i],i))
        group(name,[(specs[i],'confirmation Nov7 selected-single proxy' if i in scores else 'confirmation DEV proxy fallback',scores.get(i,dev[i])) for i in ranked],'confirmation')
    # Preserve the strongest previously evaluated complete stacks, rather than only
    # re-ranking individual features. Both days have already been inspected.
    days=conf_report['days'];arms=[a for a in confirm['arms'] if all(a['id'] in v['stack_results'] for v in days.values())]
    def stack_score(a):return sum(float(v['stack_results'][a['id']]['delta']) for v in days.values())/len(days)
    ranked=sorted(arms,key=lambda a:(-stack_score(a),a['id']))
    group('replicated_stack',[(specs[i],f'confirmation mean two-day stack gain: {a["id"]}',stack_score(a)) for a in ranked for i in a['selected']],'confirmation',cap=10)
    # Votes from the validation-ranked L3 selections; all proposal sources included.
    td=sat_report['jobs']['td']; votes=Counter(i for a,v in td['selected'].items() for i in v['L3']);
    ranked=sorted(votes,key=lambda i:(-votes[i],i))
    group('rich_consensus',[(sat['specs'][i],'saturation TD L3 selection frequency',votes[i]) for i in ranked],'saturation')
    return dict(base=baseids,specs=allspec,groups=groups,provenance=dict(provenance),unsupported_skipped=dict(rejected),omitted_groups=omitted)

def confirmation_complete(report):
    status=report.get('status')
    if not isinstance(status,dict):return False
    return all(isinstance(status.get(k+'_expected'),int) and status[k+'_expected']>0 and status.get(k+'_done')==status[k+'_expected'] and status.get('missing_'+k)==[] for k in ('full','proxy')) and isinstance(report.get('selected_single_replication'),dict) and bool(report['selected_single_replication'].get('scores'))

def main():
    if (B/'plan.json').exists():raise SystemExit('Plan already exists; use status, collect or retry. New settings require a separate version.')
    paths=['reference/census_proxy.csv','data/confirmation_plan.json','results/confirmation/report.json','benchmarks/saturation-v1/plan.json','results/saturation-v1/report.json','legacy/kernel-metadata.json','reference/census_top_full.csv']
    files=[ROOT/p for p in paths]
    for p in files:
        if not p.is_file():raise SystemExit('Missing prior artifact: '+str(p))
    c,cr,s,sr,old=map(read,files[1:6])
    if not confirmation_complete(cr):raise SystemExit('Confirmation incomplete: '+str(cr.get('status')))
    if sr.get('status')!='complete' or not all(sr.get('jobs',{}).get(k,{}).get('status')=='complete' for k in ('td','avazu','ieee','criteo')):raise SystemExit('Saturation incomplete: '+str(sr.get('status')))
    for plan,report in ((files[1],cr),(files[3],sr)):
        if report.get('plan_hash')!=sha(plan):raise SystemExit('Plan/report hash mismatch: '+str(plan))
    with files[0].open() as f,files[6].open() as ff:d=design(list(csv.DictReader(f)),c,cr,s,sr,list(csv.DictReader(ff)))
    assert d['groups'].get('census') and len(d['groups'])>=2, 'Too few transferable candidate groups'
    if d['omitted_groups']:print('Omitted groups (no supported nonbaseline candidates):',d['omitted_groups'])
    rate=float(os.getenv('NEG_RATE','.10'));rounds=int(os.getenv('ROUNDS','450'));threads=int(os.getenv('THREADS','4')); assert .01<=rate<=.35 and 50<=rounds<=1500 and 1<=threads<=16
    d.update(version=1,negative_rate=rate,rounds=rounds,threads=threads,seed=20261201,source_hashes={p:sha(f) for p,f in zip(paths,files)},worker_sha=sha(B/'worker.py'),prepare_sha=sha(B/'prepare.py'),validation_threshold=.0002,comp=COMP,train_days=['2017-11-07','2017-11-08','2017-11-09'],notes=['Exploratory engineering on previously inspected dates; not a new scientific confirmation.','All engineered features reset each UTC hour and are computed before negative sampling. Batch counts and future gaps use unlabeled rows in that hour, not a causal deployment claim. Test supplement is used if available, with multiset key matching and duplicate averaging.','Historical source scores rank candidates, not marginal gains under this baseline. Numeric rolling IDs, ratios and h-based features excluded.','No pretrained baseline checkpoint assumed. Conventional baseline newly fitted.'])
    dump(B/'plan.json',d);ph=sha(B/'plan.json');user=os.getenv('KUSER') or old['id'].split('/')[0];slug='blind-td-submission-'+ph[:10];rel='kaggle/'+slug;dst=ROOT/rel;dst.mkdir(parents=True,exist_ok=False)
    md=dict(id=f'{user}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,dataset_sources=[],competition_sources=[COMP],kernel_sources=[])
    dump(dst/'kernel-metadata.json',md);source=(B/'worker.py').read_text()+'\nCFG='+repr({**d,'plan_hash':ph})+'\nif __name__=="__main__":main()\n';compile(source,str(dst/'run.py'),'exec');(dst/'run.py').write_text(source)
    dump(B/'kernel.json',dict(id=md['id'],path=rel,plan_hash=ph));paths2=[B/x for x in ['worker.py','prepare.py','verify_outputs.py','plan.json','kernel.json']]+[dst/x for x in ['run.py','kernel-metadata.json']];dump(B/'integrity.json',{str(p.relative_to(ROOT)):sha(p) for p in paths2});print('Baseline:',len(d['base']),'engineered features; candidate groups:',{k:len(v) for k,v in d['groups'].items()},'total engineered:',len(d['specs']),'kernel:',md['id'])
if __name__=='__main__':main()
TD_FINAL_EMBED_prepare_py
  cat > "$base/worker.py" <<'TD_FINAL_EMBED_worker_py'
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

def inspect_test(test,sample,expected):
    hours=set();n=0;last=None
    a=pd.read_csv(test,usecols=['click_id','click_time'],dtype={'click_id':'uint32'},chunksize=CHUNK)
    b=pd.read_csv(sample,usecols=['click_id'],dtype={'click_id':'uint32'},chunksize=CHUNK)
    from itertools import zip_longest
    for x,y in zip_longest(a,b):
        guard()
        if x is None or y is None or not np.array_equal(x.click_id.to_numpy(),y.click_id.to_numpy()):raise ValueError('Test/sample submission click_id mismatch')
        if not np.array_equal(x.click_id.to_numpy(),np.arange(n,n+len(x),dtype='uint32')):raise ValueError('Official click_id sequence differs from expected 0..N-1')
        t=seconds(x.click_time)
        if (last is not None and t[0]<last) or np.any(t[1:]<t[:-1]):raise ValueError('Test not in chronological order')
        last=t[-1];hours.update(map(int,np.unique(t//3600%24)));n+=len(x)
    if n!=expected:raise ValueError(f'Test row count {n} != {expected}')
    if list(pd.read_csv(sample,nrows=0).columns)!=['click_id','is_attributed']:raise ValueError('Unexpected submission schema')
    return hours,n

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
    dump(rp,r);hours,n=inspect_test(test,sample,expected);r['test_hours_utc']=sorted(hours);r['test_rows']=n;r['test_context']='test_supplement (unlabeled, tuple-matched)' if supplement else 'official test only (supplement absent; distribution mismatch possible)';dump(rp,r);log('TEST_PREFLIGHT_OK',n,sorted(hours));ids=list(CFG['specs']);col={i:j for j,i in enumerate(ids,7)};raw=list(range(7));base=raw+[col[i] for i in CFG['base']];cats=set(range(6))|{col[i] for i in ids if CFG['specs'][i]['op']=='shift'}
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
    for p in tmp.values():p.write_text('click_id,is_attributed\n')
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
        for name,p in [('baseline',p0),('selected',p1)]:
            assert len(p)==len(click) and np.all(np.isfinite(p)) and np.all((p>=0)&(p<=1));pd.DataFrame({'click_id':click,'is_attributed':p}).to_csv(tmp[name],mode='a',header=False,index=False,float_format='%.10g')
        count+=len(click);log('TEST_HOUR',h%24,'rows',len(click),'total',count);del x,d,pred;gc.collect()
    if count!=n:raise ValueError(f'Incomplete test predictions: {count}/{n}')
    r['files']={}
    for k,p in files.items():tmp[k].replace(p);r['files'][k]=dict(name=p.name,rows=count,sha256=sha(p),bytes=p.stat().st_size)
    r['status']='complete';r['elapsed_seconds']=time.monotonic()-START;dump(rp,r);log('SUBMISSIONS_COMPLETE',r['files']);return r

def main():
    log('TD_FINAL_V1',CFG['plan_hash']);tests();train=find(['train.csv','train.csv.gz']);test=find(['test.csv','test.csv.gz']);sample=find(['sampleSubmission.csv','sample_submission.csv','sampleSubmission.csv.gz']);
    try:supp=find(['test_supplement.csv','test_supplement.csv.gz'])
    except FileNotFoundError:supp=None;log('SUPPLEMENT_MISSING: using official test only; see report limitation')
    workflow(train,test,sample,OUT,18790469,supp)
TD_FINAL_EMBED_worker_py
  cat > "$base/verify_outputs.py" <<'TD_FINAL_EMBED_verify_outputs_py'
import csv, hashlib, json, math, sys
from itertools import zip_longest
from pathlib import Path
ROOT=Path.cwd();B=ROOT/'benchmarks/td-submission-v1';OUT=ROOT/'results/td-submission-v1';K=json.loads((B/'kernel.json').read_text());R=OUT/'submission_report.json';N=18790469

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def validate(n=N):
    r=json.loads(R.read_text());assert r['status']=='complete' and r['plan_hash']==K['plan_hash'] and r['test_rows']==n,'Incomplete or wrong-run report'
    assert r['selection']['locked_before_holdout'] and set(r['files'])=={'baseline','selected'}
    fs=[]
    for key,name in [('baseline','submission_baseline.csv'),('selected','submission.csv')]:
        d=r['files'][key];p=OUT/name;assert d['name']==name and d['rows']==n and p.stat().st_size==d['bytes'] and sha(p)==d['sha256'],'Output hash/size mismatch: '+name;fs.append(p)
    # Full streamed schema, row count, row alignment and probability check.
    with fs[0].open(newline='') as a,fs[1].open(newline='') as b:
        aa,bb=csv.reader(a),csv.reader(b);assert next(aa)==next(bb)==['click_id','is_attributed'];count=0
        for x,y in zip_longest(aa,bb):
            assert x is not None and y is not None and len(x)==len(y)==2 and x[0]==y[0],'CSV mismatch'
            # Official click_ids checked against sample on the worker; also require full unique 0..N-1 order.
            assert int(x[0])==count, f'Unexpected click_id at row {count}: {x[0]}'
            for z in (x,y):
                p=float(z[1]);assert math.isfinite(p) and 0<=p<=1
            count+=1
        assert count==n,f'Row count {count} != {n}'
    print('VALIDATED',count,'rows in each submission');return r
if __name__=='__main__':
    r=validate();print('Validation AUC:')
    for k,v in sorted(r['validation'].items(),key=lambda kv:-kv[1]['auc']):print(f"  {k:20s} {v['auc']:.8f}  delta={r['validation_deltas'][k]:+.8f}")
    print('Selection:',r['selection']);print('Nov9 exploratory holdout:',r['holdout']);print('Test context:',r['test_context']);print('Files:',r['files'])
TD_FINAL_EMBED_verify_outputs_py
  python3 "$base/prepare.py"
  path=$(field path)
  printf '%s\n' '*.csv' '*.csv.tmp' 'model_*.txt' '*.log' '*.attempted' 'download/' > "$out/.gitignore"
  git add -f -- "$base" "$path" "$out/.gitignore"
  git commit -m 'Freeze TalkingData engineering submission track (separate from research)' -- "$base" "$path" "$out/.gitignore"
  echo 'Plan committed; no research artifacts modified.'
}
status() { kaggle kernels status "$(field id)"; }
push() {
  verify;mkdir -p "$out"
  if [[ -e "$out/push.attempted" ]];then echo 'Already attempted. Use status or retry; refusing duplicate push.';return 0;fi
  date -Is > "$out/push.attempted"
  kaggle kernels push -p "$(field path)" 2>&1 | tee "$out/push.log"
  grep -qi 'successfully pushed' "$out/push.log" || { echo 'Push not confirmed; inspect status and log.' >&2;return 1; }
}
retry() {
  verify;s=$(status 2>&1 || true);printf '%s\n' "$s"
  if grep -qiE 'KernelWorkerStatus\.(RUNNING|QUEUED|COMPLETE)' <<< "$s";then echo 'Not retrying an active or completed kernel.';return 1;fi
  if ! grep -qiE 'KernelWorkerStatus\.(ERROR|CANCELLED|CANCELED)|Cannot access kernel|not found|404' <<< "$s";then echo 'Unrecognized status: inspect manually, not retrying.' >&2;return 1;fi
  mv "$out/push.attempted" "$out/push-$(date +%s).attempted" 2>/dev/null || true
  push
}
collect() {
  verify;s=$(status 2>&1 || true);printf '%s\n' "$s";grep -q 'KernelWorkerStatus.COMPLETE' <<< "$s" || { echo 'Worker not complete.' >&2;return 1; }
  mkdir -p "$out/download"
  # Clear only staged outputs, never prior research or validated output files.
  rm -f -- "$out/download/submission.csv" "$out/download/submission_baseline.csv" "$out/download/submission_report.json"
  kaggle kernels output "$(field id)" -p "$out/download"
  for name in submission.csv submission_baseline.csv submission_report.json; do
    [[ -s "$out/download/$name" ]] || { echo "Missing Kaggle output: $name" >&2;return 1; }
    mv -f -- "$out/download/$name" "$out/$name"
  done
  for model in "$out"/download/model_*.txt;do [[ ! -f "$model" ]] || mv -f -- "$model" "$out/";done
  python3 "$base/verify_outputs.py"
}
submit_one() {
  local arm=$1 name message hash marker
  case "$arm" in
    selected) name=submission.csv;message='Research-informed chronological validation selected LightGBM';;
    baseline) name=submission_baseline.csv;message='Conventional TalkingData LightGBM baseline';;
    *) echo 'Unknown arm' >&2;return 1;;
  esac
  hash=$(sha256sum "$out/$name" | cut -d' ' -f1);marker="$out/submit-$hash.attempted"
  if [[ -e "$marker" ]];then echo "Submission content already attempted ($arm). Check Kaggle submissions before retrying.";return 0;fi
  date -Is > "$marker"
  # File submission (this is a prediction competition, not a code competition).
  kaggle competitions submit "$comp" -f "$out/$name" -m "$message $(field plan_hash | cut -c1-10)" 2>&1 | tee "$out/submit-$arm.log"
  echo 'Inspect Kaggle submissions for actual acceptance and score; CLI success is not a scored result.'
}
submit() {
  verify;[[ -s "$out/submission_report.json" && -s "$out/submission.csv" && -s "$out/submission_baseline.csv" ]] || collect
  python3 "$base/verify_outputs.py"
  if [[ ${1:-selected} == all ]];then submit_one baseline;submit_one selected;else submit_one selected;fi
  kaggle competitions submissions "$comp" || true
}
wait_submit() {
  while true;do
    local s;s=$(status 2>&1 || true);printf '%s\n' "$s"
    if grep -q 'KernelWorkerStatus.COMPLETE' <<< "$s";then submit "${1:-selected}";return;fi
    if ! grep -qE 'KernelWorkerStatus\.(RUNNING|QUEUED)' <<< "$s";then echo 'Worker not active; inspect logs.' >&2;return 1;fi
    sleep 120
  done
}
finalize() {
  verify;python3 "$base/verify_outputs.py"
  git diff --cached --quiet || { echo 'Unstage unrelated changes first.' >&2;return 1; }
  git add -f -- "$out/submission_report.json"
  if ! git diff --cached --quiet;then git commit -m 'Record TalkingData engineering validation and submission manifest' -- "$out/submission_report.json";fi
  echo 'CSV and model files are ignored by Git. No remote Git push.'
}
case ${1:-} in
  setup) setup;;
  night) setup;push;;
  night-submit) setup;push;wait_submit "${2:-selected}";;
  push) push;;
  status) status;;
  logs) kaggle kernels logs "$(field id)";;
  retry) retry;;
  collect) collect;;
  submit) submit selected;;
  submit-all) submit all;;
  wait-submit) wait_submit "${2:-selected}";;
  finalize) finalize;;
  scores) kaggle competitions submissions "$comp";;
  *) echo "Usage: bash $(basename "$SELF") {setup|night|night-submit [all]|push|status|logs|retry|collect|submit|submit-all|wait-submit [all]|scores|finalize}";exit 1;;
esac
