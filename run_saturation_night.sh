#!/usr/bin/env bash
set -euo pipefail
SELF=$(realpath "$0")
if [[ ${SATURATION_LIMITED:-0} != 1 ]]; then
  export SATURATION_LIMITED=1
  exec timeout --kill-after=10s 110m bash "$SELF" "$@"
fi
cd "$(git rev-parse --show-toplevel)"
base=benchmarks/saturation-v1
out=results/saturation-v1
verify() {
  python3 - "$base/integrity.json" <<'PYVERIFY'
import hashlib,json,sys
from pathlib import Path
for p,h in json.load(open(sys.argv[1])).items():
    if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise SystemExit('Frozen file changed: '+p)
plan=json.load(open('benchmarks/saturation-v1/plan.json'))
for p,h in plan['source_hashes'].items():
    if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise SystemExit('Frozen source changed: '+p)
PYVERIFY
}
commit_paths() {
  local msg=$1;shift
  git diff --cached --quiet || { echo 'Unstage unrelated files first.' >&2; return 1; }
  git add -f -- "$@"
  if git diff --cached --quiet; then echo 'No changes to commit'; else git commit -m "$msg" -- "$@";fi
}
setup() {
  if [[ -f "$base/integrity.json" ]]; then verify; git rev-parse --verify refs/tags/saturation-v1-freeze >/dev/null; echo 'Frozen plan already exists.';return;fi
  [[ ! -e "$base" ]] || { echo 'Incomplete setup; inspect before rerunning.' >&2;return 1; }
  [[ -f results/mechanism-v1/report.json && -f results/census-mapping-v2/report.json ]] || { echo 'Collect the prior reports in blind-feature-discovery first.' >&2;return 1; }
  git diff --cached --quiet || { echo 'Unstage unrelated files first.' >&2;return 1; }
  git diff --quiet -- README.md || { echo 'Commit or stash existing README edits before setup.' >&2;return 1; }
  git rev-parse --verify refs/tags/saturation-v1-freeze >/dev/null 2>&1 && { echo 'Unexpected existing freeze tag.' >&2;return 1; }
  python3 -c 'import numpy' || { echo 'Use a Python environment with numpy for collection.' >&2;return 1; }
  mkdir -p "$base" "$out"
  cat > "$base/worker.py" <<'SATURATION_EMBED_worker_py'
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
SATURATION_EMBED_worker_py
  cat > "$base/prepare.py" <<'SATURATION_EMBED_prepare_py'
import json, hashlib, itertools, random, os
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; B=Path(__file__).resolve().parent
KEYS=[f'c{i}' for i in range(5)]
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def fid(s):return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def shape(s):return s['op'],len(s['keys'])
def design(report):
    common=[dict(op='count',keys=k) for k in [['c0'],['c0','c1'],['c0','c4'],['c1','c4']]]+[dict(op='nunique',keys=['c0'],target='c1')]
    u={}
    for n in range(1,5):
        for k in itertools.combinations(KEYS,n):
            for s in [dict(op='count',keys=list(k))]+[dict(op='nunique',keys=list(k),target=t) for t in KEYS if t not in k]:u[fid(s)]=s
    for s in common:del u[fid(s)]
    by=defaultdict(list)
    for i,s in sorted(u.items()):by[shape(s)].append(i)
    rng=random.Random(9317); groups=[];arms=[]
    runs=sorted([r for r in report['runs'] if r['arm']=='renamed_blind' and r['rep'] in (0,3,6,9)],key=lambda r:(r['model'],r['rep']))
    assert len(runs)==8 and len({(r['model'],r['rep']) for r in runs})==8
    for n,r in enumerate(runs):
        assert r['unique']==30 and not r['errors'] and not r['missing_slots']
        pool=[]
        for s in r['specs']:
            if s['op'] not in ('count','nunique'):continue
            s={**s,'keys':sorted(s['keys'])};i=fid(s)
            if i in u and i not in pool:pool.append(i)
        assert len(pool)>=10, (r['model'],r['rep'],len(pool));pool=pool[:10]; counts=Counter(shape(u[i]) for i in pool)
        group=f'G{n+1:02d}'; armids=[]
        def add(kind,ids):
            assert len(ids)==len(set(ids))==10 and Counter(shape(u[i]) for i in ids)==counts
            aid=group+'-'+kind;arms.append(dict(id=aid,group=group,kind=kind,pool=ids,model=r['model'],rep=r['rep']));armids.append(aid)
        add('llm',pool)
        for j in range(2):add(f'null{j}',[i for sh,c in sorted(counts.items()) for i in rng.sample(by[sh],c)])
        def score(i):
            s=u[i];k=s['keys'];return 3*('c0'in k)+2*('c1'in k)+('c4'in k)+2*(s.get('target') in ('c1','c4'))
        add('heuristic',[i for sh,c in sorted(counts.items()) for i in sorted(by[sh],key=lambda i:(-score(i),i))[:c]])
        groups.append(dict(id=group,arms=armids,shape={str(k):v for k,v in counts.items()},model=r['model'],rep=r['rep']))
    ids={i for a in arms for i in a['pool']};return dict(base_specs=common,specs={i:u[i] for i in sorted(ids)},groups=groups,arms=arms,universe=len(u),budget=10,k=3)
def main():
    prev=ROOT/'benchmarks/mechanism-v1'; report=ROOT/'results/mechanism-v1/report.json'; mapping=ROOT/'results/census-mapping-v2/report.json'; mp=ROOT/'benchmarks/census-mapping-v2/protocol.json'; meta=ROOT/'legacy/kernel-metadata.json'
    prior=read(report);assert prior['status']=='complete' and prior['plan_hash']==sha(prev/'plan.json')
    for p,h in read(prev/'integrity.json').items():assert sha(ROOT/p)==h,'Previous frozen file changed: '+p
    pr=read(mp)
    for p,h in [('reference/census_proxy.csv',pr['census_sha256']),('benchmarks/census-mapping-v2/task.py',pr['task_sha256']),('benchmarks/census-mapping-v2/analyze.py',pr['analyzer_sha256'])]:assert sha(ROOT/p)==h,'Mapping protocol mismatch: '+p
    r=read(mapping);assert r['status']=='complete';d=design(r)
    jobs={'td':'talkingdata-adtracking-fraud-detection','avazu':'avazu-ctr-prediction','ieee':'ieee-fraud-detection','criteo':'criteo-display-ad-challenge'}; hosts=int(os.environ.get('GPU_HOSTS','2'));assert hosts in (0,2)
    sources=[prev/'plan.json',prev/'integrity.json',report,mapping,mp,meta];audit={k:dict(previous_seed_means_identical=len({canon(vv) for vv in v['seed_means'].values()})==1,weak_single_advantage=v['single_diagnostics']['weak_single_advantage']['mean'],rich_single_advantage=v['single_diagnostics']['rich_single_advantage']['mean']) for k,v in prior['jobs'].items()}
    plan=dict(version=1,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in sources},**d,jobs=jobs,gpu_hosts=hosts,rounds=80,seeds=[9317,9329],caps=[100000,50000,90000],prior_audit=audit,primary='L3-L0 change in LLM-minus-matched-random mean held-out single AUC (L0-selected top3, fixed across levels)',practical_threshold_auc=.0002,protocol_sha=sha(B/'PROTOCOL.md'))
    dump(B/'plan.json',plan);ph=sha(B/'plan.json');ks=[];old=read(meta);user=os.environ.get('KUSER') or old['id'].split('/')[0]
    worker=(B/'worker.py').read_text()
    for j,(job,comp) in enumerate(jobs.items()):
        slug=f'blind-saturation-{ph[:8]}-{job}';rel=f'kaggle/{slug}';dst=ROOT/rel;dst.mkdir(parents=True,exist_ok=False)
        md={**old,'id':f'{user}/{slug}','title':slug,'code_file':'run.py','language':'python','kernel_type':'script','is_private':True,'enable_gpu':bool(hosts and j>=2),'enable_tpu':False,'enable_internet':False,'competition_sources':[comp],'dataset_sources':[],'kernel_sources':[]}
        dump(dst/'kernel-metadata.json',md);src=worker+'\nCFG='+repr({**d,'job':job,'hash':ph,'rounds':plan['rounds']})+'\nif __name__=="__main__":main()\n';compile(src,str(dst/'run.py'),'exec');(dst/'run.py').write_text(src);ks.append(dict(job=job,slug=slug,id=md['id'],path=rel,gpu=md['enable_gpu']))
    dump(B/'kernels.json',ks); paths=[B/x for x in ('worker.py','prepare.py','analyze.py','README_update.py','PROTOCOL.md','plan.json','kernels.json')]+[ROOT/k['path']/n for k in ks for n in ('run.py','kernel-metadata.json')];dump(B/'integrity.json',{str(p.relative_to(ROOT)):sha(p) for p in paths});print('Frozen',ph,'candidates',len(d['specs']),'groups',len(d['groups']),'arms',len(d['arms']))
if __name__=='__main__':main()
SATURATION_EMBED_prepare_py
  cat > "$base/analyze.py" <<'SATURATION_EMBED_analyze_py'
import json, hashlib, statistics as st
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];B=Path(__file__).resolve().parent;OUT=ROOT/'results/saturation-v1'
L=['L0','L1','L2','L3'];SEEDS=[9317,9329]
def read(p):return json.loads(p.read_text())
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def fid(s):return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def desc(x):return dict(mean=float(np.mean(x)),median=float(np.median(x)),min=float(np.min(x)),max=float(np.max(x)),wins=int(np.sum(np.asarray(x)>0)),n=len(x))
def main():
    plan=read(B/'plan.json');ph=hashlib.sha256((B/'plan.json').read_bytes()).hexdigest();out=dict(status='complete',plan_hash=ph,jobs={},primary=plan['primary'],practical_threshold_auc=plan['practical_threshold_auc'],prior_audit=plan['prior_audit'],notes=['Only Criteo is a new dataset in this repository; TD, Avazu and IEEE results exploratory. Criteo chronology is row ordinal, not timestamp.','Restricted transferred count/nunique structures are reinterpreted as strictly prior sampled-stream statistics, not an exact reproduction of original full-day features.','Paired temporal-cluster bootstrap is conditional on fitted models, shared pools and fixed tasks; serial dependence and small number of blocks limit interpretation. No pooled significance claim.','Costs are actual CPU fit times and logical per-arm fit times; inference price/token logs unavailable, feature computation time not attributed. No claim of dollar superiority.','Prespecified AUC materiality .0002 is a research threshold, not a business ROI estimate. No leaderboard claim.'])
    for k in read(B/'kernels.json'):
        job=k['job'];p=OUT/'workers'/k['slug']/'saturation.jsonl';rows={};order={}
        if p.exists():
            for n,line in enumerate(p.read_text().splitlines()):
                r=json.loads(line);assert r['hash']==ph and r['job']==job;key=(r['kind'],r['id']);assert key not in rows;rows[key]=r;order[key]=n
        e=dict(status='partial',records=len(rows));out['jobs'][job]=e
        if ('complete','done') not in rows:out['status']='partial';continue
        seal=rows['sealed','all'];sel=seal['selected'];assert seal['digest']==fid(sel);data=rows['data','split'];assert data['train_max_time']<data['valid_min_time']<=data['valid_max_time']<data['test_min_time']; assert not set(plan['specs'])&{fid(s) for s in plan['base_specs']}
        for key,r in rows.items():
            if key[0]=='fit' and r['fold']==2:assert order[key]>order['sealed','all']
        ids=[a['id'] for a in plan['arms']];pools={a['id']:a['pool'] for a in plan['arms']};assert set(sel)==set(ids)
        def ref(kind,id):return rows['fit',rows[kind,id]['ref']]
        for a in ids:
            assert set(sel[a])==set(L)
            for l in L:
                assert len(sel[a][l])==3 and len(set(sel[a][l]))==3 and set(sel[a][l])<=set(pools[a])
                vv=[rows['fit',fid([l,[i],1,SEEDS[0]])] for i in pools[a]];rank=sorted(vv,key=lambda v:(-v['auc'],v['ids'][0]));assert sel[a][l]==[r['ids'][0] for r in rank[:3]]
        sample=ref('baseline',f'L0/{SEEDS[0]}');pos=np.array(sample['pos'],float);neg=np.array(sample['neg'],float);n=len(pos);assert n==len(data['test_blocks'])
        rng=np.random.default_rng(3117);w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=500)]) if n>=5 else np.ones((1,n));den=(w@pos)*(w@neg);w=w[den>0];den=den[den>0]
        cache={}
        def aucv(r):
            if r['id'] not in cache:
                assert r['pos']==sample['pos'] and r['neg']==sample['neg'];v=np.einsum('bi,ij,bj->b',w,np.asarray(r['u']),w)/den;assert abs(v[0]-r['auc'])<1e-10;cache[r['id']]=v
            return cache[r['id']]
        def stack(a,l,rule):return np.mean([aucv(ref('stack',f'{a}/{l}/{rule}/{s}')) for s in SEEDS],axis=0)
        def single(a,l):return np.mean([aucv(ref('single',f'{a}/{l}/{i}')) for i in sel[a]['L0']],axis=0)
        def loss(a,l,rule):return st.mean(ref('stack',f'{a}/{l}/{rule}/{s}')['logloss'] for s in SEEDS)
        def baseline(l):return np.mean([aucv(ref('baseline',f'{l}/{s}')) for s in SEEDS],axis=0)
        def gain(a,l,rule):return stack(a,l,rule)-baseline(l)
        def avg(xs):return np.mean(xs,axis=0)
        pairs=[];vectors={l:defaultdict_list() for l in L}
        for g in plan['groups']:
            a=g['arms'];ll=a[0];rr=a[1:3];h=a[3];assert ll.endswith('-llm') and h.endswith('-heuristic');rec=dict(group=g['id'],model=g['model'],rep=g['rep'],levels={})
            for l in L:
                vec={'fixed_single_advantage':single(ll,l)-avg([single(i,l) for i in rr]),'fixed_stack_advantage':stack(ll,l,'fixed')-avg([stack(i,l,'fixed') for i in rr]),'reranked_stack_advantage':stack(ll,l,'reranked')-avg([stack(i,l,'reranked') for i in rr]),'reranked_vs_heuristic':stack(ll,l,'reranked')-stack(h,l,'reranked'),'llm_fixed_stack_gain':gain(ll,l,'fixed'),'llm_reranked_stack_gain':gain(ll,l,'reranked'),'random_reranked_stack_gain':avg([gain(i,l,'reranked') for i in rr]),'reranked_logloss_advantage':np.full(len(w),avg([loss(i,l,'reranked') for i in rr])-loss(ll,l,'reranked'))}
                rec['levels'][l]={f:float(v[0]) for f,v in vec.items()}
                for f,v in vec.items():vectors[l][f].append(v)
            pairs.append(rec)
        def summary(vs,ci=True):
            z=avg(vs);return dict(**desc([float(v[0]) for v in vs]),conditional_block_bootstrap_95=[float(x) for x in np.quantile(z[1:],[.025,.975])] if len(z)>1 and ci else None)
        primary=[a-b for a,b in zip(vectors['L3']['fixed_single_advantage'],vectors['L0']['fixed_single_advantage'])];summary_levels={l:{f:summary(vs,ci=f!='reranked_logloss_advantage') for f,vs in v.items()} for l,v in vectors.items()};base={l:dict(auc=float(baseline(l)[0]),logloss=st.mean(ref('baseline',f'{l}/{s}')['logloss'] for s in SEEDS),seed_predictions_differ=ref('baseline',f'{l}/{SEEDS[0]}')['prediction_sha']!=ref('baseline',f'{l}/{SEEDS[1]}')['prediction_sha']) for l in L}
        costs={}
        for l in L:
            costs[l]={}
            for kind in ['llm','null0','null1','heuristic']:
                aa=[a for a in plan['arms'] if a['kind']==kind];sec=[seal['validation_cost'][a['id']][l]['fit_seconds'] for a in aa];gains=[float(gain(a['id'],l,'reranked')[0]) for a in aa];costs[l][kind]=dict(logical_validation_fits=10,mean_validation_fit_seconds=float(np.mean(sec)),mean_reranked_gain_per_validation_cpu_fit_second=float(np.mean(gains)/np.mean(sec)) if np.mean(sec)>0 else None)
        e.update(status='complete',data=data,baseline=base,levels=summary_levels,primary_attenuation=summary(primary),pairs=pairs,search_cost=costs,actual_fits=sum(key[0]=='fit' for key in rows),actual_fit_seconds=sum(v['seconds'] for key,v in rows.items() if key[0]=='fit'),audit=dict(sealed_before_test=True,exact_baseline_overlap=0,all_baseline_seed_predictions_differ=all(v['seed_predictions_differ'] for v in base.values()),test_blocks=n,bootstrap_draws=len(w)-1),selected=sel)
        print(job,'primary attenuation',e['primary_attenuation'],'L3 reranked',e['levels']['L3']['reranked_stack_advantage'],flush=True)
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/'report.json';p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(out['status'],{k:v['status'] for k,v in out['jobs'].items()})
def defaultdict_list():
    from collections import defaultdict
    return defaultdict(list)
if __name__=='__main__':main()
SATURATION_EMBED_analyze_py
  cat > "$base/README_update.py" <<'SATURATION_EMBED_README_update_py'
import json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];P=R/'README.md';p=R/'results/mechanism-v1/report.json';r=json.loads(p.read_text());assert r['status']=='complete'
s='<!-- saturation-v1:start -->';e='<!-- saturation-v1:end -->';x=[s,'## Baseline saturation: evidence and confirmation','', 'The mechanism experiment reduced the individual-feature advantage under richer baselines. This is descriptive evidence, not proof of a universal mechanism. The earlier conditional selection method used extra fits; earlier two-seed results were identical.','', '| Dataset | Weak individual advantage (validation) | Rich individual advantage (validation) | Rich conditional stack advantage (test) |','|---|---:|---:|---:|']
for k,v in r['jobs'].items():
    z=v['single_diagnostics'];x.append(f"| {k} | {z['weak_single_advantage']['mean']:+.6f} | {z['rich_single_advantage']['mean']:+.6f} | {v['contrasts']['rich_conditional']['mean']:+.6f} |")
x+=['','See [frozen protocol](benchmarks/saturation-v1/PROTOCOL.md). The follow-up excludes exact baseline duplicates, uses strictly prior-event statistics, tests four nested baselines and records conditional temporal-block uncertainty and CPU fit costs. Criteo is the only new dataset; other periods were previously inspected. No claims of independent tasks, dollar superiority or leaderboard competitiveness.']
if sys.argv[1]=='results':
    a=json.loads((R/'results/saturation-v1/report.json').read_text());assert a['status']=='complete';x+=['','### Frozen saturation experiment results','', '| Dataset | L0 single advantage | L3 single advantage | L3-L0 attenuation | L3 reranked stack advantage | L3 heuristic contrast |','|---|---:|---:|---:|---:|---:|']
    for k,v in a['jobs'].items():
        l=v['levels'];x.append(f"| {k} | {l['L0']['fixed_single_advantage']['mean']:+.6f} | {l['L3']['fixed_single_advantage']['mean']:+.6f} | {v['primary_attenuation']['mean']:+.6f} | {l['L3']['reranked_stack_advantage']['mean']:+.6f} | {l['L3']['reranked_vs_heuristic']['mean']:+.6f} |")
    x+=['','Full [report](results/saturation-v1/report.json) includes paired contrasts, baseline performance, conditional block-bootstrap intervals, seed audit and fit costs. Intervals are conditional descriptive uncertainty, not independent task-level inference. The candidate grammar and sampled-stream features differ from previous studies.']
else:assert sys.argv[1]=='plan';x+=['','Status: frozen protocol, results pending.']
x.append(e);t=P.read_text();new='\n'.join(x)
if s in t:assert t.count(s)==t.count(e)==1;t=t[:t.index(s)]+new+t[t.index(e)+len(e):]
else:t=t.rstrip()+'\n\n'+new+'\n'
P.write_text(t)
SATURATION_EMBED_README_update_py
  cat > "$base/PROTOCOL.md" <<'SATURATION_EMBED_PROTOCOL_md'
# Saturation v1: frozen confirmation and compute-budget audit

## Research question and prior evidence
Does a previously observed advantage in individually ranked LLM proposals persist as the baseline becomes richer? The earlier mechanism study showed weak-to-rich attenuation for TalkingData and IEEE, but not a universally superior conditional selection method. Its two deterministic training seeds yielded identical aggregate scores. The new design deliberately uses genuine subsampling and tests seed-specific prediction hashes. The previous report and source protocol hashes are frozen. No prior AUC rankings are used to pick the new pools.

## Fixed design
Four private Kaggle workers: TalkingData November 8 (previously inspected, exploratory), Avazu October 28–30 (previously inspected, exploratory), IEEE last 20% of transaction days (previously inspected, exploratory), Criteo Display Advertising Challenge final 20% of chronological labeled rows (new dataset, conditional on no prior inspection by the researcher). Criteo has no actual event timestamps; use chronological row ordinal. Use the first five categorical fields C1..C5 as fixed roles without semantic claims. No new LLM calls; no TPU training. GPU hosts are optional scheduling slots; LightGBM trains on CPU. Criteo source: https://www.kaggle.com/competitions/criteo-display-ad-challenge/data ; chronological format described in the original dataset README reproduced at https://github.com/tneller/criteo . Join competition rules before launch.

Use eight fixed prior renamed-blind proposal runs, two models x repetitions 0,3,6,9, retaining the first ten distinct valid count/nunique specifications involving only c0..c4 and not exact baseline features. Two random controls per pool matched on operation and grouping width, plus a fixed shape-matched heuristic favoring c0,c1,c4 and distinct c1/c4. All four arms have ten candidates and identical selection budgets. No replacement of poorly scoring candidates. Fixed roles across datasets follow earlier transfer mappings; Criteo roles chosen by column position alone. The transfer changes feature semantics from full-day count/nunique to strictly earlier timestamp counts/distinct counts on the sampled event stream, with timestamp ties excluded. No future rows enter feature values; categorical codebook is label-free and factorized in chronological order. Criteo uses event row position. Not a real-time deployment claim: historical features are computed on a sampled stream and raw dataset predictors may have unknown provenance. No target encodings or external labels.

Four nested baseline levels: L0 restricted raw c1..c4 plus hour when available; L1 all available raw predictors except row-specific ID, target and raw timestamp (IEEE includes left-joined identity fields); L2 L1 plus four fixed prior counts (c0, c0/c1, c0/c4, c1/c4) and distinct c1 per c0; L3 L2 plus strictly previous distinct-time gaps for five singleton roles and three pairs, plus prior frequencies for the first up to eight non-role categorical raw columns. Exact L2 count/nunique features excluded from every candidate pool at every level, including L0; therefore attenuation cannot arise simply from exact duplicates becoming no-ops. Correlated and near-equivalent features remain possible. Models use identical fixed 80-round LightGBM settings, 0.85 row/column sampling, paired seeds 9317/9329 for stacks and baseline, seed 9317 for selection and individual test metrics. No early stopping on test. No tuning. A richer feature set need not be stronger empirically, and L3 is not guaranteed leaderboard-competitive.

Uniform label-blind sampling: TD 6% rows of Nov8 08–16, Avazu and Criteo 2.5% rows, IEEE full event stream. Independently cap the train/validation/test samples at 100k/50k/90k uniformly without using labels. TD split 08–12 / 12–14 / 14–16; Avazu Oct21–25 / 26–27 / 28–30; IEEE chronological 60/20/20 percent of days; Criteo 60/20/20 percent of row ordinals. All models train on training fold only. Strict split ordering checked. Feature computations use earlier sampled events across folds, not labels. Store selection digest before any test predictions; verify on collection. Uniform sampling permits descriptive log loss on the sampled dataset, not correction for original data collection sampling.

## Primary and secondary estimands
Primary per dataset: L3 minus L0 change in the LLM-minus-mean-two-matched-random average held-out AUC of the three candidates selected on L0 validation, evaluated individually at each level, seed 9317. This holds selected features fixed and separates selection from final test evaluation. Negative values support baseline-dependent attenuation; they do not prove a general mechanism. Secondary: fixed top3 stack advantage, reranked top3 stack advantage at each baseline, reranked versus heuristic, absolute gains versus baseline and log loss. Both seeds averaged for stack metrics; prediction hashes check whether seeds change predictions. Report individual dataset effects, all group pairs, actual fits/time, logical validation fits/time per arm and gain per validation CPU fit second. No new LLM inference costs; historical inference costs not available, so no dollar superiority claim. Search costs exclude feature creation, overhead and previous LLM inference. All test evaluation uses the same rows per job. Only one new dataset, not a population of independent tasks.

Uncertainty: compute exact positive-negative pair counts across temporal blocks per fitted model. Resample whole blocks with shared multinomial weights for all arms, compute weighted pooled AUC and paired contrasts; 500 draws if >=5 blocks, otherwise omit interval. TD ten-minute blocks, Avazu days, IEEE seven-day blocks, Criteo ten equal ordinal chunks within test. Bootstrap conditional on fitted models, shared proposals and observed dataset, not across tasks, and temporal dependence may invalidate nominal coverage. Intervals are descriptive, not confirmatory p-values. No pooled significance claims, no seed or feature pseudoreplication.

## Decision gate (predeclared)
AUC 0.0002 is a provisional research materiality threshold, not a business ROI estimate. If the Criteo L3 reranked stack advantage is below this threshold or interval includes zero, and inspected datasets do not provide robust supporting results, stop expanding and publish limitations/negative findings. A materially positive Criteo result with descriptive interval above zero and support from richer baseline diagnostics justifies a new independently frozen task; it is not proof of broad superiority. If L0 advantage is absent, do not claim attenuation even if the primary contrast is negative. If L3 underperforms L0, interpret cautiously. Report all outcomes, including failed workers and seed audit issues. Do not select among datasets after seeing results. No competition submission. No leaderboard claim.
SATURATION_EMBED_PROTOCOL_md
  python3 "$base/prepare.py"
  verify
  mapfile -t frozen < <(python3 - "$base/integrity.json" <<'PYLIST'
import json,sys
print('\n'.join(json.load(open(sys.argv[1]))))
PYLIST
)
  commit_paths 'Record completed mechanism study and prior evidence' results/mechanism-v1/report.json results/census-mapping-v2/report.json
  runner=();[[ "$SELF" != "$PWD/run_saturation_night.sh" ]] || runner=(run_saturation_night.sh)
  commit_paths 'Freeze causal baseline saturation, seed audit and cost-matched controls' "$base/integrity.json" "${frozen[@]}" "${runner[@]}"
  git tag saturation-v1-freeze
  python3 "$base/README_update.py" plan
  commit_paths 'Document mechanism findings, limitations and frozen confirmation plan' README.md
  echo 'Frozen protocol. No local model fitting or competition data download.'
}
list_jobs() {
  python3 - "$base/kernels.json" <<'PYJOBS'
import json,sys
for k in json.load(open(sys.argv[1])):print(k['job'],k['id'],k['path'],k['slug'],sep='\t')
PYJOBS
}
push() {
  verify; git rev-parse --verify refs/tags/saturation-v1-freeze >/dev/null
  command -v kaggle >/dev/null || { echo 'Kaggle CLI missing.' >&2;return 1; }
  mkdir -p "$out/launch";local failed=0
  while IFS=$'\t' read -r job id path slug;do
    if [[ -f "$out/launch/$job.attempted" ]];then echo "Already attempted $job; use status before any retry.";continue;fi
    date -Is > "$out/launch/$job.attempted"
    if timeout 15m kaggle kernels push -p "$path" 2>&1 | tee "$out/launch/$job.log";then date -Is > "$out/launch/$job.submitted";else failed=1;fi
  done < <(list_jobs)
  echo 'Check all four kernel statuses before shutting down the laptop.';return "$failed"
}
status() {
  verify
  while IFS=$'\t' read -r job id path slug;do echo "=== $job ===";timeout 90s kaggle kernels status "$id" || true;done < <(list_jobs)
}
collect() {
  verify
  while IFS=$'\t' read -r job id path slug;do
    dest="$out/workers/$slug";mkdir -p "$dest";tmp=$(mktemp -d)
    if timeout 10m kaggle kernels output "$id" -p "$tmp";then
      if [[ -f "$tmp/saturation.jsonl" ]];then
        python3 - "$tmp/saturation.jsonl" "$dest/saturation.jsonl" "$base/plan.json" "$job" <<'PYCOLLECT'
import hashlib,json,sys,shutil
from pathlib import Path
src,dst,plan=map(Path,sys.argv[1:4]);ph=hashlib.sha256(plan.read_bytes()).hexdigest();job=sys.argv[4]
def read(p):
    rr=[json.loads(l) for l in p.read_text().splitlines()];assert all(r['hash']==ph and r['job']==job for r in rr);return rr
r=read(src)
if dst.exists() and len(read(dst))>len(r):print('Keeping more complete local journal:',dst)
else:shutil.copyfile(src,dst)
PYCOLLECT
      else echo "Journal absent: $job" >&2;fi
    else echo "Output unavailable: $job" >&2;fi
    rm -rf "$tmp"
  done < <(list_jobs)
  python3 "$base/analyze.py"
}
finalize() {
  verify
  git diff --quiet -- README.md || { echo 'Commit or stash existing README edits first.' >&2;return 1; }
  python3 - "$out/report.json" "$base/plan.json" <<'PYCHECK'
import json,sys,hashlib
from pathlib import Path
r=json.load(open(sys.argv[1]));assert r['status']=='complete' and len(r['jobs'])==4 and all(v['status']=='complete' for v in r['jobs'].values()),'Do not finalize partial results';assert r['plan_hash']==hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
for k,v in r['jobs'].items():print(k,'seed audit:',v['audit']['all_baseline_seed_predictions_differ'],'primary:',v['primary_attenuation'])
PYCHECK
  commit_paths 'Record saturation study, paired temporal uncertainty and fit costs' "$out/report.json"
  python3 "$base/README_update.py" results
  commit_paths 'Update README with confirmation evidence and limitations' README.md
  echo 'Review git log and README before manually pushing.'
}
retry() (
  verify;wanted=${1:?Specify td, avazu, ieee or criteo}
  while IFS=$'\t' read -r job id path slug;do
    [[ $job == "$wanted" ]] || continue
    stat=$(timeout 90s kaggle kernels status "$id" 2>&1) || true;echo "$stat"
    if grep -Eiq 'KernelWorkerStatus\.(COMPLETE|RUNNING|QUEUED|SCHEDULED|PENDING|CANCEL_REQUESTED)' <<<"$stat";then echo 'Active or complete; refusing retry';exit 1;fi
    if ! grep -Eiq 'KernelWorkerStatus\.(ERROR|CANCEL_ACKNOWLEDGED|FAILED|CANCELLED)|not found|Cannot access kernel' <<<"$stat";then echo 'Unverified failure state; inspect manually';exit 1;fi
    tmp=$(mktemp -d);trap 'rm -rf "$tmp"' EXIT;cp "$path/run.py" "$path/kernel-metadata.json" "$tmp/"
    if [[ ${RETRY_CPU:-0} == 1 ]];then python3 - "$tmp/kernel-metadata.json" <<'PYCPU'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);m=json.loads(p.read_text());m['enable_gpu']=False;m['enable_tpu']=False;p.write_text(json.dumps(m,indent=2)+'\n')
PYCPU
    fi
    mkdir -p "$out/launch";timeout 15m kaggle kernels push -p "$tmp" 2>&1 | tee "$out/launch/$job.retry.log";exit 0
  done < <(list_jobs)
  echo 'Unknown job' >&2;exit 2
)
case "${1:-night}" in
  night) setup;push;;setup) setup;;push) push;;status) status;;collect) collect;;finalize) finalize;;retry) retry "${2:-}";;
  *) echo 'Usage: bash run_saturation_night.sh {night|setup|push|status|collect|finalize|retry JOB}';exit 2;;
esac
