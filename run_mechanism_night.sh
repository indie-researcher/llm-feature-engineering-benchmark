#!/usr/bin/env bash
set -euo pipefail
SELF=$(realpath "$0")
if [[ ${MECHANISM_LIMITED:-0} != 1 ]]; then
  export MECHANISM_LIMITED=1
  exec timeout --kill-after=10s 110m bash "$SELF" "$@"
fi
cd "$(git rev-parse --show-toplevel)"
base=benchmarks/mechanism-v1
out=results/mechanism-v1
prev=benchmarks/night-replication-v1
[[ -f "$prev/plan.json" && -f results/night-replication-v1/report.json ]] || { echo 'Run from blind-feature-discovery after collecting night-replication-v1.' >&2; exit 1; }
verify() {
  python3 - "$base/integrity.json" <<'PYVERIFY'
import hashlib,json,sys
from pathlib import Path
for p,h in json.load(open(sys.argv[1])).items():
    if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise SystemExit('Frozen file changed: '+p)
PYVERIFY
}
commit_paths() {
  local msg=$1; shift
  git diff --cached --quiet || { echo 'Unstage unrelated files first.' >&2; return 1; }
  git add -f -- "$@"
  if git diff --cached --quiet; then echo 'No changes to commit'; else git commit -m "$msg" -- "$@"; fi
}
setup() {
  if [[ -f "$base/integrity.json" ]]; then verify; echo 'Frozen plan exists; use push/status/collect'; return; fi
  [[ ! -e "$base" ]] || { echo 'Incomplete setup; inspect before rerunning.' >&2; return 1; }
  git diff --cached --quiet || { echo 'Unstage unrelated files first.' >&2; return 1; }
  git diff --quiet -- README.md || { echo "Commit or stash existing README edits before setup." >&2; return 1; }
  mkdir -p "$base" "$out"
  cat > "$base/worker_next.py" <<'MECHANISM_EMBED_worker_next_py'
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
MECHANISM_EMBED_worker_next_py
  cat > "$base/prepare.py" <<'MECHANISM_EMBED_prepare_py'
import ast, hashlib, json, os, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; BASE=Path(__file__).resolve().parent
PRE=ROOT/'benchmarks/night-replication-v1'; OLD=ROOT/'results/night-replication-v1/report.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def read(p):return json.loads(p.read_text())
def strip(src):
    lines=src.splitlines(keepends=True)
    for n in reversed(ast.parse(src).body):
        if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test) and '__main__' in ast.unparse(n.test):del lines[n.lineno-1:n.end_lineno]
    return ''.join(lines)
def main():
    old=read(PRE/'plan.json'); report=read(OLD);assert report['status']=='complete' and report['plan_hash']==sha(PRE/'plan.json')
    for p,h in read(PRE/'integrity.json').items():assert sha(ROOT/p)==h, f'Previous frozen file changed: {p}'
    hosts=int(os.environ.get('GPU_HOSTS','2'));assert hosts in (0,2)
    configs=[]
    for c in old['configs']:
        td=c['job'].startswith('td-'); groups=[]; arms=[];by={a['id']:a for a in c['arms']}
        for g in c['groups']:
            if td and not g['id'].startswith('H1-'):continue
            if not td and by[g['arms'][0]]['rep'] not in (0,3,6,9):continue
            aa=[by[i] for i in g['arms']];assert len({len(a['pool']) for a in aa})==1 and len(aa[0]['pool'])>=8
            arms+=aa;groups.append(g)
        assert len(groups)==(12 if td else 8)
        ids={i for a in arms for i in a['pool']};specs={i:c['specs'][i] for i in sorted(ids)}
        def valid(s):
            if s['op']=='ratio':return valid(s['num']) and valid(s['den'])
            return not(s['op']=='lag' and s['mode']=='next')
        assert all(valid(s) for s in specs.values())
        configs.append(dict(job=c['job'],day=c.get('day'),specs=specs,arms=arms,groups=groups,rounds=80))
    source=[PRE/'plan.json',PRE/'integrity.json',OLD,ROOT/'legacy/census_runner.py',ROOT/'scripts/worker.py',ROOT/'legacy/kernel-metadata.json']
    plan=dict(version=1,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in source},configs=configs,primary='rich_conditional minus rich_top in LLM-minus-mean-matched-control AUC; Avazu fresh test dates 28-30 Oct',secondary=['rich-vs-weak same stack attenuation','conditional single-score loss','top1 vs top4 incremental contribution','strong top vs heuristic','held-out seed stability'],seeds=[8451,8452],caps=[180000,90000,150000],k=4,shortlist=8,gpu_hosts=hosts)
    dump(BASE/'plan.json',plan);h=sha(BASE/'plan.json');meta=read(source[-1]);user=os.environ.get('KUSER') or meta['id'].split('/')[0];assert user
    legacy=strip(source[3].read_text())+'\n'+strip(source[4].read_text());worker=(BASE/'worker_next.py').read_text()
    comps={'td-dev':'talkingdata-adtracking-fraud-detection','td-nov7':'talkingdata-adtracking-fraud-detection','avazu':'avazu-ctr-prediction','ieee':'ieee-fraud-detection'};ks=[]
    for j,c in enumerate(configs):
        job=c['job'];slug=f'blind-mechanism-{h[:8]}-{job}';rel=f'kaggle/{slug}';dst=ROOT/rel;dst.mkdir(parents=True,exist_ok=False)
        md={**meta,'id':f'{user}/{slug}','title':slug,'code_file':'run.py','language':'python','kernel_type':'script','is_private':True,'enable_gpu':bool(hosts and j>=2),'enable_tpu':False,'enable_internet':False,'competition_sources':[comps[job]],'dataset_sources':[],'kernel_sources':[]}
        dump(dst/'kernel-metadata.json',md);txt=(legacy+'\n' if job.startswith('td-') else '')+worker+'\nCFG='+repr({**c,'hash':h})+'\nif __name__=="__main__":main_next()\n';compile(txt,str(dst/'run.py'),'exec');(dst/'run.py').write_text(txt)
        ks.append(dict(job=job,slug=slug,id=md['id'],path=rel,gpu=md['enable_gpu']))
        print(job,len(c['groups']),'groups',len(c['arms']),'arms',len(c['specs']),'features; fit upper bound',2+2*len(c['specs'])+7*len(c['arms'])+2*(2+5*len(c['arms'])))
    dump(BASE/'kernels.json',ks)
    paths=[BASE/n for n in ('worker_next.py','prepare.py','analyze.py','README_update.py','PROTOCOL.md','plan.json','kernels.json')]+[ROOT/k['path']/n for k in ks for n in ('run.py','kernel-metadata.json')]
    dump(BASE/'integrity.json',{str(p.relative_to(ROOT)):sha(p) for p in paths});print('Frozen plan',h)
if __name__=='__main__':main()
MECHANISM_EMBED_prepare_py
  cat > "$base/analyze.py" <<'MECHANISM_EMBED_analyze_py'
import hashlib,json,statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; BASE=Path(__file__).resolve().parent; OUT=ROOT/'results/mechanism-v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x):return st.mean(x)
def desc(x):return dict(n=len(x),mean=mean(x),median=st.median(x),min=min(x),max=max(x),wins=sum(v>0 for v in x)) if x else None
RULES=['weak_top','rich_weak_top','rich_top','rich_conditional','rich_anchor']; SEEDS=[8451,8452]
def main():
    plan=read(BASE/'plan.json');ph=sha(BASE/'plan.json');out=dict(status='complete',plan_hash=ph,jobs={},notes=['Avazu dates 28-30 were not evaluated in the prior replication. TD and IEEE are exploratory reuse of inspected data.','Effects are descriptive, shared candidate pools and seeds are dependent. Temporal-block AUC contrasts are not a confidence interval for overall AUC.','Conditional selection uses seven extra pair fits per arm at fixed shortlist size eight; comparison with top selection is not equal-compute. LLM and matched random arms use equal candidate and conditional budgets.','Strong baseline is fuller raw schema plus fixed common counts, not a leaderboard baseline. Transfer uses sampled full-day unlabeled counts; no online claim.'])
    for c,k in zip(plan['configs'],read(BASE/'kernels.json')):
        p=OUT/'workers'/k['slug']/'mechanism.jsonl';rows={}
        if p.exists():
            for line in p.read_text().splitlines():
                r=json.loads(line);assert r['hash']==ph and r['job']==c['job'];key=(r['kind'],r['id']);assert key not in rows or rows[key]==r;rows[key]=r
        ids=[a['id'] for a in c['arms']]; exp={('selection',i) for i in ids}|{('single',i) for i in c['specs']}|{('stack',f'{i}/{r}/{s}') for i in ids for r in RULES for s in SEEDS}|{('baseline',f'{m}/{s}') for m in ['weak','rich'] for s in SEEDS}|{('sealed','all'),('data','split'),('complete','done')}
        missing=sorted(exp-set(rows));e=dict(status='partial' if missing else 'complete',done=len(exp)-len(missing),expected=len(exp),missing=missing);out['jobs'][c['job']]=e
        if missing:out['status']='partial';continue
        selected={i:rows['selection',i]['chosen'] for i in ids};assert hashlib.sha256(json.dumps(selected,sort_keys=True,separators=(',',':')).encode()).hexdigest()==rows['sealed','all']['digest']
        def stack(i,r,s):return rows['stack',f'{i}/{r}/{s}']
        def av(i,r,s,b=None):
            z=stack(i,r,s);return z['auc'] if b is None else z['blocks'].get(b)
        def contrast(g,s,b=None):
            l=next(i for i in g['arms'] if i.endswith('-llm'));null=[i for i in g['arms'] if '-null' in i];heu=[i for i in g['arms'] if i.endswith('-heuristic')];assert null
            if any(av(i,r,s,b) is None for i in [l]+null+heu for r in RULES):return None
            adv={r:av(l,r,s,b)-mean([av(i,r,s,b) for i in null]) for r in RULES}
            a={**adv,'conditional_did':adv['rich_conditional']-adv['rich_top'],'saturation_did':adv['rich_weak_top']-adv['weak_top'],'llm_conditional_gain':av(l,'rich_conditional',s,b)-av(l,'rich_top',s,b),'random_conditional_gain':mean([av(i,'rich_conditional',s,b)-av(i,'rich_top',s,b) for i in null]),'llm_top4_minus_anchor':av(l,'rich_top',s,b)-av(l,'rich_anchor',s,b),'random_top4_minus_anchor':mean([av(i,'rich_top',s,b)-av(i,'rich_anchor',s,b) for i in null]),'llm_conditional_top4_minus_anchor':av(l,'rich_conditional',s,b)-av(l,'rich_anchor',s,b)}
            if heu:a['rich_top_vs_heuristic']=av(l,'rich_top',s,b)-mean([av(i,'rich_top',s,b) for i in heu]);a['rich_conditional_vs_heuristic']=av(l,'rich_conditional',s,b)-mean([av(i,'rich_conditional',s,b) for i in heu])
            return a
        pairs=[];seed_rows={str(s):[] for s in SEEDS};diagnostics=[]
        for g in c['groups']:
            v=[contrast(g,s) for s in SEEDS];a={f:mean([z[f] for z in v]) for f in v[0]};pairs.append(dict(group=g['id'],**a))
            for s,z in zip(SEEDS,v):seed_rows[str(s)].append(z)
            l=next(i for i in g['arms'] if i.endswith('-llm'));null=[i for i in g['arms'] if '-null' in i]
            def top4(i,mode):return mean(sorted(rows['selection',i]['single_'+mode].values(),reverse=True)[:4])
            diagnostics.append(dict(group=g['id'],weak_single_advantage=top4(l,'weak')-mean([top4(i,'weak') for i in null]),rich_single_advantage=top4(l,'rich')-mean([top4(i,'rich') for i in null]),conditional_loss_difference=rows['selection',l]['conditional_minus_single']-mean([rows['selection',i]['conditional_minus_single'] for i in null])))
        e.update(data=rows['data','split'],baselines={m:{str(s):rows['baseline',f'{m}/{s}']['auc'] for s in SEEDS} for m in ['weak','rich']},contrasts={f:desc([z[f] for z in pairs]) for f in pairs[0] if f!='group'},pairs=pairs,seed_means={s:{f:mean([v[f] for v in rr]) for f in rr[0]} for s,rr in seed_rows.items()},single_diagnostics={f:desc([z[f] for z in diagnostics]) for f in diagnostics[0] if f!='group'},diagnostic_pairs=diagnostics)
        blocks=sorted(rows['baseline',f'rich/{SEEDS[0]}']['blocks'],key=int);bd={}
        for b in blocks:
            vv=[contrast(g,s,b) for g in c['groups'] for s in SEEDS]
            if all(v is not None for v in vv):bd[b]={f:mean([v[f] for v in vv]) for f in vv[0]}
        e['temporal_block_effects']=bd;e['actual_fits']=sum(key[0]=='fit' for key in rows);e['fit_seconds']=sum(v['seconds'] for key,v in rows.items() if key[0]=='fit');e['selections']={i:rows['selection',i] for i in ids};e['stacks']={f'{i}/{r}/{s}':stack(i,r,s) for i in ids for r in RULES for s in SEEDS}
        print(c['job'],e['baselines'],{f:round(v['mean'],7) for f,v in e['contrasts'].items()})
    OUT.mkdir(parents=True,exist_ok=True);dump=OUT/'report.json';dump.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(out['status'],{k:(v['done'],v['expected']) for k,v in out['jobs'].items()})
if __name__=='__main__':main()
MECHANISM_EMBED_analyze_py
  cat > "$base/README_update.py" <<'MECHANISM_EMBED_README_update_py'
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; P=ROOT/'README.md'; OLD=ROOT/'results/night-replication-v1/report.json'; NEW=ROOT/'results/mechanism-v1/report.json'
start='<!-- mechanism-v1:start -->';end='<!-- mechanism-v1:end -->'
mode=sys.argv[1];old=json.loads(OLD.read_text());assert old['status']=='complete';x=[start,'## Evidence ledger and mechanism follow-up','', 'Results below compare LLM candidate pools with equal-size structure-matched random pools. Effects are descriptive held-out AUC differences, not independent repeated experiments.','', '| Dataset | Top-ranked stack advantage | MMR stack advantage |','|---|---:|---:|']
for k,v in old['jobs'].items():
    c=v['contrasts'];x.append(f"| {k} | {c['top_advantage']['mean']:+.6f} | {c['mmr_advantage']['mean']:+.6f} |")
x+=['','Correlation-based redundancy reduction did not recover the relative LLM advantage. The transfer experiment used restricted schemas, and its baselines were not competitive leaderboard models. Both TalkingData days and the IEEE test fold are previously inspected. The synthetic experiments establish no general causal mechanism.','','Next protocol: [baseline saturation and conditional utility](benchmarks/mechanism-v1/PROTOCOL.md).']
if mode=='results':
    r=json.loads(NEW.read_text());assert r['status']=='complete';x+=['','### Mechanism follow-up (frozen protocol)','', '| Dataset | Weak base | Rich base | Rich top LLM advantage | Rich conditional LLM advantage | Conditional difference-in-differences |','|---|---:|---:|---:|---:|---:|']
    for k,v in r['jobs'].items():
        b=v['baselines'];c=v['contrasts'];x.append(f"| {k} | {sum(b['weak'].values())/2:.6f} | {sum(b['rich'].values())/2:.6f} | {c['rich_top']['mean']:+.6f} | {c['rich_conditional']['mean']:+.6f} | {c['conditional_did']['mean']:+.6f} |")
    x+=['','Avazu Oct28-30 is newly evaluated in this project, assuming no earlier inspection elsewhere. TD/IEEE reuse inspected folds. Two seeds are sensitivity only; conditional selection uses extra fits. See [complete report](results/mechanism-v1/report.json) for negative findings, baseline saturation, time-block diagnostics and fit costs. No claim of statistical significance or leaderboard superiority.']
else:assert mode=='plan';x+=['','Status: planned; no outcomes yet.']
x.append(end);text=P.read_text();section='\n'.join(x)+'\n'
if start in text:
    assert text.count(start)==text.count(end)==1;a=text.index(start);b=text.index(end,a)+len(end);text=text[:a]+section.rstrip('\n')+text[b:]
else:text=text.rstrip()+'\n\n'+section
P.write_text(text)
MECHANISM_EMBED_README_update_py
  cat > "$base/PROTOCOL.md" <<'MECHANISM_EMBED_PROTOCOL_md'
# Mechanism study v1: baseline saturation and conditional feature utility

## Motivation and evidence before the freeze
The completed night-replication-v1 experiment found LLM minus matched-random stack AUC of -0.000313 (TD Nov9), -0.000157 (TD Nov7), +0.000237 (Avazu), +0.001481 (IEEE). Fixed correlation-penalized MMR did not improve the LLM-relative gap. These are descriptive, not independent replications or evidence of causality. In particular the IEEE limited-schema baseline (0.6785 AUC) leaves substantial headroom.

## Frozen design
Four Kaggle workers: TD Nov9, TD Nov7, Avazu, IEEE. No new model proposals or LLM inference; reuse existing matched pools. TD uses all 12 H1 pairs from the last plan (first matched control only; previously DEV-shortlisted pools, so not an unbiased new discovery test). Avazu/IEEE use blocks 0,3,6,9 for each of two models (8 groups per dataset, selected by index not result), both matched controls and the fixed heuristic. Equal unique candidate budgets within each group. TD uses original prior-event grammar including arbitrary numeric ID rolls; no next lags. Avazu/IEEE use sampled full-day unlabeled counts/nunique, not online. Raw predictors and baseline definitions remain identical across proposal arms.

Weak baseline: c1..c4,h. Rich baseline: all raw predictors except row-specific ID, label and raw timestamp, plus hour and six fixed aggregation features (counts of c0, c0/c1, c0/c4, c1/c4, c0/h; distinct c1 by c0; prior-only TD versions). TD also has minute within hour. Exact baseline feature duplicates in candidate pools are no-ops on the rich baseline, still consume proposal slots. Rich means stronger coverage, not necessarily optimized or competitive leaderboard performance. No target encoding, tuning or post-hoc feature engineering. All fits LightGBM 80 rounds, fixed hyperparameters, categorical encodings without labels. Use fixed case-control samples capped at 180k train, 90k selection, 150k test; retain positives where possible; AUC not probability calibration. TD event features computed before sampling, Avazu 2.5% label-blind initial sample; IEEE full event context. Selection uses seed 8451; held-out models with seeds 8451 and 8452 train on the training partition only. No test labels used for selection. Seeds are sensitivity, not independent evidence.

TD train 08-12, selection 12-13, test 13-15 same day. Both days inspected before. Avazu train Oct21-25, selection Oct26-27, test Oct28-30 2014 (unused in previous replication, fresh conditional on no other prior examination). IEEE original chronological 60/20/20 day split (already inspected). No claim of new independent validation for TD or IEEE. No competition submissions.

## Selection and contrasts
For each pool, compute individual validation gains on weak and rich baseline separately. Evaluate weak-top4 on weak and rich baselines (fixed selected features); rich-top4; rich-conditional4; rich anchor alone. Conditional selection uses the top rich single as anchor and seven pair fits with the remaining top-eight candidates, then selects the best three conditional additions. This is one-anchor lookahead, not full greedy or causal attribution. Seal every arm before any test fit. Compare all arms on common held-out samples. Primary: difference-in-differences, (LLM conditional - matched conditional) - (LLM top - matched top) on rich baseline, separately per task. Secondary: change in LLM advantage for identical weak-selected stacks on rich baseline; rich single vs weak single advantage; conditional minus individual gains; top4 minus anchor; rich vs heuristic; seed sensitivity and per-time-block contrasts. Report actual fit counts and time, plus logical budgets. Matched LLM and random conditional arms have equal search budget; top versus conditional is not equal compute (extra pair fits). No significance claim or IID bootstrap from overlapping pools. Avazu has only three fresh test days; temporal diagnostics are descriptive.

Interpretation: baseline attenuation plus positive conditional difference-in-differences supports (does not prove) a conditional-utility explanation. If conditional selection fails, report the negative finding; do not optimize on the test period. If rich-baseline advantage vanishes, downgrade practical value. If rich baseline itself is worse than weak, do not label it competitive. A robust positive finding warrants a separately frozen replication on new tasks with stronger baselines and cost-matched adaptive search; otherwise stop expansion and publish exploratory portfolio results. Dataset-specific semantic prompting is a later conditional experiment, not a prerequisite for this run.

## Execution and artifacts
Four private Kaggle notebooks, CPU training (two optional GPU hosts only for scheduling). 7.5h soft worker guard and 110m hard local invocation cap. Guards checked between operations, so a single operation may overrun. No raw data or credentials committed; only frozen code, plans and summary results. Partial outputs must not be treated as complete. Never automatically retry remote pushes or modify frozen files. README evidence ledger before launch and after results; commit only explicit paths, no automatic GitHub push. External Kaggle access and runtime unverified.
MECHANISM_EMBED_PROTOCOL_md
  python3 "$base/prepare.py"
  mapfile -t frozen < <(python3 - "$base/integrity.json" <<'PYLIST'
import json,sys
print('\n'.join(json.load(open(sys.argv[1]))))
PYLIST
)
  # Commit completed previous reports before the new experiment, never stage raw inputs.
  previous=()
  for f in results/confirmation/report.json results/census-mapping-v2/report.json results/synthetic-transfer-v1/report.json results/night-replication-v1/report.json; do [[ ! -f "$f" ]] || previous+=("$f"); done
  commit_paths 'Record completed exploratory and transfer results' "${previous[@]}"
  runner=(); [[ "$SELF" != "$PWD/run_mechanism_night.sh" ]] || runner=(run_mechanism_night.sh)
  commit_paths 'Freeze baseline saturation and conditional utility experiment' "$base/integrity.json" "${frozen[@]}" "${runner[@]}"
  git tag mechanism-v1-freeze
  python3 "$base/README_update.py" plan
  commit_paths 'Document evidence and limitations before mechanism follow-up' README.md
  echo 'Frozen. No model training locally.'
}
list_jobs() {
  python3 - "$base/kernels.json" <<'PYJOBS'
import json,sys
for k in json.load(open(sys.argv[1])):print(k['job'],k['id'],k['path'],k['slug'],sep='\t')
PYJOBS
}
push() {
  verify; git rev-parse --verify refs/tags/mechanism-v1-freeze >/dev/null
  mkdir -p "$out/launch"; local failed=0
  while IFS=$'\t' read -r job id path slug; do
    if [[ -f "$out/launch/$job.attempted" ]]; then echo "Already attempted $job; inspect status, do not repeat push."; continue; fi
    date -Is > "$out/launch/$job.attempted"
    if timeout 15m kaggle kernels push -p "$path" 2>&1 | tee "$out/launch/$job.log"; then date -Is > "$out/launch/$job.submitted"; else failed=1; fi
  done < <(list_jobs)
  echo 'Submission attempts finished. Confirm four submitted workers before closing laptop.'; return "$failed"
}
status() {
  verify
  while IFS=$'\t' read -r job id path slug; do echo "=== $job ==="; timeout 90s kaggle kernels status "$id" || true; done < <(list_jobs)
}
collect() {
  verify
  while IFS=$'\t' read -r job id path slug; do
    dest="$out/workers/$slug";mkdir -p "$dest"
    # Download into a temporary directory; retain last successful output on transient CLI errors.
    tmp=$(mktemp -d);if timeout 10m kaggle kernels output "$id" -p "$tmp"; then
      if [[ -f "$tmp/mechanism.jsonl" ]]; then cp "$tmp/mechanism.jsonl" "$dest/mechanism.jsonl"; fi
    else echo "Output unavailable: $job" >&2;fi;rm -rf "$tmp"
  done < <(list_jobs)
  python3 "$base/analyze.py"
}
finalize() {
  verify
  git diff --quiet -- README.md || { echo "Commit or stash existing README edits before finalize." >&2; return 1; }
  python3 - "$out/report.json" <<'PYCHECK'
import json,sys
r=json.load(open(sys.argv[1]));assert r['status']=='complete' and len(r['jobs'])==4,'Do not finalize partial results'
PYCHECK
  commit_paths 'Record completed conditional-utility experiment and diagnostics' "$out/report.json"
  python3 "$base/README_update.py" results
  commit_paths 'Update README with mechanism results and remaining limitations' README.md
  echo 'Review README and git log before manually pushing to GitHub.'
}
retry() (
  verify; wanted=${1:?Specify td-dev, td-nov7, avazu or ieee}
  while IFS=$'\t' read -r job id path slug; do
    [[ $job == "$wanted" ]] || continue
    stat=$(timeout 90s kaggle kernels status "$id" 2>&1) || true;echo "$stat"
    if grep -Eiq 'KernelWorkerStatus\.(COMPLETE|RUNNING|QUEUED|SCHEDULED|PENDING|CANCEL_REQUESTED)' <<<"$stat"; then echo 'Active or complete; refusing retry';exit 1;fi
    if ! grep -Eiq 'KernelWorkerStatus\.(ERROR|CANCEL_ACKNOWLEDGED|FAILED|CANCELLED)|not found|Cannot access kernel' <<<"$stat"; then echo 'Unverified failed/deleted state; inspect manually';exit 1;fi
    tmp=$(mktemp -d);trap 'rm -rf "$tmp"' EXIT;cp "$path/run.py" "$path/kernel-metadata.json" "$tmp/"
    if [[ ${RETRY_CPU:-0} == 1 ]]; then python3 - "$tmp/kernel-metadata.json" <<'PYCPU'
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
  night) setup;push;; setup) setup;; push) push;; status) status;; collect) collect;; finalize) finalize;; retry) retry "${2:-}";;
  *) echo 'Usage: bash run_mechanism_night.sh {night|setup|push|status|collect|finalize|retry JOB}';exit 2;;
esac
