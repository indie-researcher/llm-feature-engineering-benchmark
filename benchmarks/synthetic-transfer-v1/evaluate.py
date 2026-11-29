import itertools, json, math, random, statistics as st, hashlib, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent
OUT=B.parents[1]/'results/synthetic-transfer-v1'
K=tuple(f'c{i}' for i in range(5))+('h',)
MODELS=('gpt-6.2-astra','claude-sonnet-5-5-default')
N=6000; BUDGET=30

def canon(s):return json.dumps(s,sort_keys=True,separators=(',',':'))
def universe():
 for n in range(1,5):
  for ks in itertools.combinations(K,n):
   b={'keys':sorted(ks)}
   for op in ('count','cumcount'):yield {**b,'op':op}
   for t in K:
    if t not in ks:yield {**b,'op':'nunique','target':t}
   for k,d in itertools.product((1,2,3),('prev','next')):yield {**b,'op':'lag','k':k,'dir':d}
   for w in (60,600,3600):yield {**b,'op':'roll','w':w}
U={canon(s):s for s in universe()};assert len(U)==796

def shape(s):return (s['op'],len(s['keys']),'h' in s['keys'],s.get('target')=='h',s.get('k'),s.get('dir'),s.get('w'))

def synth(d,day,n=N):
 rng=np.random.default_rng(d['seed']+day); nactor=300; nitem=65
 # Each day draws a fresh session mix; within actor, preferences persist statistically.
 session_n=int(n/3)+1
 act=rng.zipf(1.35,session_n)%nactor
 item=(act*7+rng.integers(0,12,session_n))%nitem
 client=(act+rng.integers(0,3,session_n))%12
 region=(act//7+rng.integers(0,2,session_n))%9
 source=(item+rng.integers(0,4,session_n))%7
 length=np.clip(rng.poisson(3,session_n)+1,1,12)
 while length.sum()<n: length[np.argmax(length)]+=1
 start=rng.integers(0,28800,session_n)
 t=np.minimum(np.repeat(start,length)+rng.integers(0,900,length.sum()),28799)
 x=np.column_stack([np.repeat(v,length) for v in (act,item,client,region,source)])
 keep=rng.choice(len(t),n,replace=False);t=t[keep];x=x[keep]
 # A little role variation between events.
 change=rng.random(n)<.18;x[change,1]=rng.integers(0,nitem,change.sum())
 order=np.argsort(t,kind='stable');t=t[order];x=x[order]
 W={a:x[:,i] for i,a in enumerate(d['aliases'])};W['h']=t//3600;W['t']=t
 return W,rng

def features(W):
 t=W['t'];n=len(t); pos=np.arange(n); out={}
 for width in range(1,5):
  for keys0 in itertools.combinations(K,width):
   keys=sorted(keys0);base={'keys':keys}
   _,c=np.unique(np.column_stack([W[k] for k in keys]),axis=0,return_inverse=True)
   c=c.reshape(-1);g=int(c.max())+1;order=np.argsort(c,kind='stable');cs=c[order];ts=t[order]
   start=np.searchsorted(cs,cs,'left'); back=np.empty(n,dtype=int);back[order]=pos
   def add(op,v,**extra):out[canon({**base,'op':op,**extra})]=v
   add('count',np.bincount(c)[c]);add('cumcount',(pos-start)[back])
   for target in K:
    if target in keys:continue
    pairs=np.unique(np.column_stack([c,W[target]]),axis=0)
    add('nunique',np.bincount(pairs[:,0],minlength=g)[c],target=target)
   for k,d in itertools.product((1,2,3),('prev','next')):
    j=pos+(-k if d=='prev' else k); jj=np.clip(j,0,n-1);ok=(j>=0)&(j<n)&(cs==cs[jj]);v=np.full(n,np.nan);v[ok]=abs(ts[ok]-ts[jj[ok]])
    add('lag',v[back],k=k,dir=d)
   z=cs.astype(np.int64)*65536+ts
   for w in (60,600,3600):
    lo=np.searchsorted(z,cs.astype(np.int64)*65536+np.maximum(ts-w,0),side='left');add('roll',(pos-lo)[back],w=w)
 assert set(out)==set(U)
 return out

def labels(x,rng):
 # Fixed signal definition, not fit to observed label results.
 v=np.nan_to_num(x,nan=-1.);u,inv,counts=np.unique(v,return_inverse=True,return_counts=True)
 rank=(np.cumsum(counts)-.5*counts)/len(v);z=rank[inv]
 p=1/(1+np.exp(-(-2.4+4*(z-.5))))
 return (rng.random(len(x))<p).astype(int)

def score(x,y,z,v):
 finite=x[np.isfinite(x)]
 cuts=np.unique(np.quantile(finite,np.linspace(0,1,17)[1:-1])) if len(finite) else np.array([])
 def bins(a):return np.where(np.isfinite(a),np.searchsorted(cuts,np.nan_to_num(a),side='right')+1,0)
 a=bins(x);b=bins(z);m=len(cuts)+2
 p=(np.bincount(a,weights=y,minlength=m)+1)/(np.bincount(a,minlength=m)+2)
 # Exact tie-aware ROC AUC of independently evaluated binned training rates.
 _,rank=np.unique(p,return_inverse=True);r=rank[b];pos=np.bincount(r,weights=v,minlength=len(p));neg=np.bincount(r,weights=1-v,minlength=len(p))
 return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/(pos.sum()*neg.sum()))

def oracle(n=N):
 data=[]
 for d in json.loads((B/'private_design.json').read_text()):
  w,r=synth(d,0,n);x=features(w);y=labels(x[canon(d['planted'])],r)
  w,r=synth(d,1,n);z=features(w);v=labels(z[canon(d['planted'])],r)
  assert min(y.sum(),v.sum())>0 and max(y.sum(),v.sum())<n
  scores={c:score(x[c],y,z[c],v) for c in U};truth=canon(d['planted']);assert all(math.isfinite(a) for a in scores.values())
  data.append({'id':d['id'],'name':d['name'],'planted':d['planted'],'truth_auc':scores[truth],'truth_rank':1+sum(a>scores[truth] for a in scores.values()),'train_positives':int(y.sum()),'test_positives':int(v.sum()),'scores':scores})
  print(d['name'], 'truth rank',data[-1]['truth_rank'],'AUC',round(scores[truth],4),flush=True)
 (B/'oracle.json').write_text(json.dumps(data,indent=2)+'\n')

def parse(raw):
 s=raw.strip()
 if s.startswith('```') and s.endswith('```'):s=s.split('\n',1)[1].rsplit('```',1)[0].strip()
 a=json.loads(s);assert isinstance(a,dict) and set(a)=={'features'} and isinstance(a['features'],list)
 return a['features']

def summarize():
 # All comparisons, seeds, oracle and task definitions fixed before inference.
 p=json.loads((B/'protocol.json').read_text())
 for name,h in p['hashes'].items():assert hashlib.sha256((B/name).read_bytes()).hexdigest()==h,name
 oracle_rows=json.loads((B/'oracle.json').read_text());out=OUT;out.mkdir(parents=True,exist_ok=True)
 rng=random.Random(441029);runs=[];missing=[];byshape=defaultdict(list)
 for c,s in U.items():byshape[shape(s)].append(c)
 for model in MODELS:
  paths=[f for f in (out/'downloads').rglob('synthetic_responses.json') if model in f.parts]
  if len(paths)!=1:missing.append({'model':model,'files':[str(f) for f in paths]});continue
  rows=json.loads(paths[0].read_text())
  for d in oracle_rows:
   scores=d['scores'];truth=canon(d['planted']);elite=set(sorted(U,key=lambda c:(-scores[c],c))[:40])
   for arm in ('blind','semantic'):
    matches=[r for r in rows if r['id']==d['id'] and r['arm']==arm]
    if len(matches)!=1 or 'raw' not in matches[0]:missing.append({'model':model,'id':d['id'],'arm':arm});continue
    try:items=parse(matches[0]['raw'])
    except Exception:items=[]
    ids=[];seen=set()
    for s in items[:BUDGET]:
     try:
      if not isinstance(s,dict) or not isinstance(s.get('keys'),list):raise ValueError()
      c=canon({**s,'keys':sorted(s['keys'])})
      if c not in U or c in seen:raise ValueError()
      ids.append(c);seen.add(c)
     except (ValueError,TypeError,KeyError):ids.append(None)
    ids += [None]*(BUDGET-len(ids));hits=sum(c in elite for c in ids);sh=Counter(shape(U[c]) for c in seen)
    refs=[sum(c in elite for k,n in sh.items() for c in rng.sample(byshape[k],n)) for _ in range(2000)]
    # uniform expected elite hits is 30*40/796. Matched conditioned on valid proposals.
    runs.append({'model':model,'id':d['id'],'task':d['name'],'arm':arm,'valid_unique':len(seen),'hits':hits,'planted_hit':truth in seen,'truth_rank':d['truth_rank'],'best_auc':max((scores[c] for c in seen),default=None),'matched_mean_hits':st.mean(refs),'matched_excess_hits':hits-st.mean(refs),'uniform_excess_hits':hits-BUDGET*40/796,'curve_hits':{str(k):sum(c in elite for c in ids[:k]) for k in (5,10,20,30)}})
 by={(r['model'],r['id'],r['arm']):r for r in runs};contrasts=[]
 for d in oracle_rows:
  i=d['id']
  if all((m,i,a) in by for m in MODELS for a in ('blind','semantic')):
   sem=[by[m,i,'semantic'] for m in MODELS];blind=[by[m,i,'blind'] for m in MODELS]
   contrasts.append({'task':d['name'],'semantic_minus_blind_hit_rate':st.mean((x['hits']-y['hits'])/BUDGET for x,y in zip(sem,blind)),'semantic_minus_matched_hit_rate':st.mean(x['matched_excess_hits']/BUDGET for x in sem),'semantic_planted_recovery':st.mean(x['planted_hit'] for x in sem),'blind_planted_recovery':st.mean(x['planted_hit'] for x in blind)})
 def interval(key):
  v=[r[key] for r in contrasts]
  if len(v)!=len(oracle_rows):return None
  rr=random.Random(11209);bs=sorted(st.mean(rr.choices(v,k=len(v))) for _ in range(10000))
  return {'mean':st.mean(v),'task_bootstrap_descriptive_95_interval':[bs[249],bs[9749]],'n_tasks':len(v)}
 report={'status':'complete' if not missing and len(runs)==len(oracle_rows)*len(MODELS)*2 else 'partial','primary':'semantic minus blind elite hit rate, paired by task and model; task averaged over fixed models','task_contrasts':contrasts,'primary_estimate':interval('semantic_minus_blind_hit_rate'),'secondary_matched_estimate':interval('semantic_minus_matched_hit_rate'),'runs':runs,'missing':missing,'limitations':['Eight designed synthetic scenarios with shared generator family and one planted signal each, not a random sample of real tasks.','Univariate binned model AUC on independent synthetic day, not incremental or stack AUC; oracle ranking can differ from planted truth.','Bootstrap across eight scenario blocks is descriptive. Models, prompt conditions and generator fixed.','Matched random conditions on valid proposals; uniform uses raw budget. Default hosted Gemini run excluded.','No causal claim about reasoning or contamination, no comparison of reasoning-effort settings.']}
 (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='runs'},indent=2))
if __name__=='__main__':
 if sys.argv[1]=='oracle':oracle()
 elif sys.argv[1]=='selftest':
  d=json.loads((B/'private_design.json').read_text())[0];w,r=synth(d,0,600);f=features(w);assert len(f)==796
  assert score(np.arange(100),np.arange(100)>49,np.arange(100),np.arange(100)>49)>.98
  assert score(np.ones(100),np.arange(100)>49,np.ones(100),np.arange(100)>49)==.5
  print('Synthetic feature and AUC smoke tests passed')
 elif sys.argv[1]=='analyze':summarize()

