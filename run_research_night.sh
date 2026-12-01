#!/usr/bin/env bash
set -euo pipefail
cd "${REPO:-$HOME/AAA_GHUB/blind-feature-discovery}"
base=benchmarks/synthetic-transfer-v1
out=results/synthetic-transfer-v1
task=blind-synthetic-transfer-v1
mkdir -p "$out"
setup() {
  if [[ -f "$base/protocol.json" ]]; then echo 'Existing frozen protocol retained'; return; fi
  if [[ -e "$base" ]]; then echo "Incomplete setup directory: $base. Inspect before retrying." >&2; return 1; fi
  python3 -c 'import numpy' || { echo 'Install NumPy in your active Python environment first.' >&2; return 1; }
  mkdir -p "$base"
  cat > "$base/prepare.py" <<'PREPARE_PY'
import hashlib, itertools, json, random, sys
from pathlib import Path
B=Path(__file__).resolve().parent
K=[f'c{i}' for i in range(5)]+['h']
# Role order is internal only; random aliases differ for every task.
# Each row: domain, goal, roles, planted operation, group role indexes, extra params.
SCENARIOS=[
 ('Marketplace','Predict whether a browsing interaction leads to a purchase.','visitor listing client region referral', 'count',[0,1],{}),
 ('Support','Predict whether a support interaction is escalated.','customer topic interface office queue','nunique',[0],{'target':1}),
 ('Media','Predict whether a playback interaction is completed.','viewer title player market source','cumcount',[0],{}),
 ('Payments','Predict whether a payment interaction is flagged for review.','account merchant terminal country gateway','lag',[0,1],{'k':1,'dir':'prev'}),
 ('Telemetry','Predict whether a device event triggers an alert.','sensor signal firmware site collector','roll',[0],{'w':600}),
 ('Logistics','Predict whether a tracking event requires intervention.','parcel route scanner depot carrier','count',[1,4],{}),
 ('Reservations','Predict whether an appointment interaction is cancelled.','customer slot interface clinic referral','lag',[0,2],{'k':1,'dir':'next'}),
 ('Subscriptions','Predict whether a subscription interaction results in renewal.','subscriber plan client territory campaign','nunique',[1],{'target':0}),
]
PROMPT='''You are an applied ML feature-engineering researcher. Propose exactly 30 distinct features in descending expected predictive utility. TASK\nRows are chronologically ordered; the complete eight-hour window of unlabeled covariates is available at feature-computation time. Categorical numeric encodings have no meaning. No labels, metrics, prior proposals, external data, or feedback. COLUMN_INFO\nUse only these JSON object schemas (K is a list of 1-4 distinct column names; T is a column outside K):\n{"op":"count","keys":K}: full-window number of rows with those keys.\n{"op":"nunique","keys":K,"target":T}: full-window distinct target count in group.\n{"op":"cumcount","keys":K}: preceding rows in group (zero based).\n{"op":"lag","keys":K,"k":1,"dir":"prev"}: seconds to kth previous or next event in group; k in {1,2,3}, dir in {prev,next}; missing if absent.\n{"op":"roll","keys":K,"w":60}: prior event count in group during w seconds; w in {60,600,3600}.\nFull-window counts and next lags are permitted in this batch setting. No ratios, nesting, extra fields, or duplicates. Return only JSON {"features":[...]} with 30 feature objects. No explanations.'''
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
 rng=random.Random(920117); private=[]; public=[]
 for i,(name,goal,roles,op,keys,extra) in enumerate(SCENARIOS):
  aliases=K[:-1].copy();rng.shuffle(aliases);roles=roles.split();order=aliases.copy();rng.shuffle(order)
  # c columns are aliases for latent roles, h always remains the hour.
  spec={'op':op,'keys':sorted(aliases[k] for k in keys),**extra}
  if 'target' in spec:spec['target']=aliases[spec['target']]
  private.append({'id':i,'name':name,'aliases':aliases,'roles':roles,'planted':spec,'seed':81000+100*i})
  arms=['blind','semantic'];rng.shuffle(arms)
  for arm in arms:
   info='Columns '+', '.join(order)+' are categorical identifiers; h is hour index 0-7. '
   if arm=='semantic':info+='Identifier roles: '+', '.join(a+' = '+roles[aliases.index(a)] for a in order)+'.'
   else:info+='Their real-world roles are unknown.'
   public.append({'id':i,'arm':arm,'prompt':PROMPT.replace('TASK',goal).replace('COLUMN_INFO',info)})
 write(B/'private_design.json',private)
 # Hosted file contains only public prompts; no data, truth, or feature scores.
 (B/'task.py').write_text('''# %%\nimport json\nfrom pathlib import Path\nimport kaggle_benchmarks as kbench\nROWS = '''+repr(public)+'''\n\n# %%\n@kbench.task(name="blind-synthetic-transfer-v1")\ndef run(llm) -> float:\n    rows=[];good=0\n    for entry in ROWS:\n        row=dict(entry)\n        try:\n            row["raw"]=str(llm.prompt(entry["prompt"]))\n            s=row["raw"].strip()\n            if s.startswith("```") and s.endswith("```"):\n                s=s.split("\\n",1)[1].rsplit("```",1)[0].strip()\n            good+=int(len(json.loads(s)["features"])==30)\n        except Exception as exc:\n            row["error"]=repr(exc)\n        rows.append(row)\n        Path("synthetic_responses.json").write_text(json.dumps(rows,indent=2))\n    return good/len(ROWS)\n\nrun.run(kbench.llm)\n''')
if __name__=='__main__':main()

PREPARE_PY
  cat > "$base/evaluate.py" <<'EVALUATE_PY'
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

EVALUATE_PY
  python3 "$base/prepare.py"
  python3 -m py_compile "$base/prepare.py" "$base/evaluate.py" "$base/task.py"
  python3 "$base/evaluate.py" selftest
  python3 "$base/evaluate.py" oracle
  cat > "$base/PROTOCOL.md" <<'DOC'
# Synthetic transfer: frozen pilot

Eight independently seeded, designed scenarios (a shared synthetic event generator, not eight sampled real-world datasets), each with one pre-specified latent feature driving binary outcomes. Per scenario, train a simple smoothed binned classifier separately for each of the 796 valid non-ratio features on a 6,000-row synthetic day and rank its AUC on another independently generated 6,000-row day. The oracle is frozen before inference and never passed to models. One feature may have equally predictive surrogates; exact planted-spec recovery and empirical elite discovery are different outcomes.

Primary: semantic minus blind top-40/796 hit rate over 30 raw proposal slots, averaged within scenario over two fixed models. Both arms receive the same anonymous identifiers, presentation order and task goal; only role metadata differs. Secondary: uniform and structure-matched random controls, exact planted-spec recovery, best held-out univariate AUC, discovery curves. Invalid, duplicate and missing slots are misses; API failures are missing runs, not imputed. Ties at the elite cutoff are resolved by canonical lexicographic order. Task-level bootstrap intervals are descriptive, not population inference. No model selection or generator changes after observing responses. Automatic default model excluded from frozen analysis.

No real competition rows or previous feature scores provided; no claim about leaderboard AUC, novel real-world transfer, functional redundancy or reasoning effort. The synthetic oracle is a univariate rank, not marginal gain over an existing baseline. Synthetic task selection is deliberately designed, not randomized over possible tasks. Hosted default effort and inference cost are uncontrolled. No change to existing benchmark or confirmation protocols. Planned requests: 16 per model, two explicit models plus default = up to 48 calls in one launch, excluding platform retries. No enforceable dollar cap in this script.
DOC
  python3 - "$base" <<'PY'
import json,hashlib,sys
from pathlib import Path
b=Path(sys.argv[1]);names=['prepare.py','evaluate.py','task.py','private_design.json','oracle.json','PROTOCOL.md']
(b/'protocol.json').write_text(json.dumps({'version':1,'models':['gpt-6.2-astra','claude-sonnet-5-5-default'],'tasks':8,'raw_budget':30,'arms':['blind','semantic'],'hashes':{n:hashlib.sha256((b/n).read_bytes()).hexdigest() for n in names}},indent=2)+'\n')
PY
  git add -- "$base/prepare.py" "$base/evaluate.py" "$base/task.py" "$base/private_design.json" "$base/oracle.json" "$base/PROTOCOL.md" "$base/protocol.json"
  git commit --only -m 'Freeze synthetic feature discovery transfer experiment' -- "$base/prepare.py" "$base/evaluate.py" "$base/task.py" "$base/private_design.json" "$base/oracle.json" "$base/PROTOCOL.md" "$base/protocol.json"
}
verify() {
  python3 - "$base" <<'PY'
import json,hashlib,sys
from pathlib import Path
b=Path(sys.argv[1]);p=json.loads((b/'protocol.json').read_text())
for n,h in p['hashes'].items():assert hashlib.sha256((b/n).read_bytes()).hexdigest()==h,n
PY
}
old_collect() {
  if [[ -f run_census_mapping.sh ]]; then bash run_census_mapping.sh collect || echo 'Mapping collection failed; inspect separately.' >&2; fi
  if [[ -f scripts/confirmation_jobs.sh ]]; then bash scripts/confirmation_jobs.sh collect || echo 'Confirmation still incomplete or collection failed; no jobs resubmitted.' >&2; fi
}
launch() {
  verify
  [[ ${AI_OK:-0} == 1 ]] || { echo 'Check remaining daily/monthly AI credits in Kaggle UI, then set AI_OK=1. Up to 48 calls; cost is not capped.' >&2; return 1; }
  if [[ -f "$out/launch_attempted" ]]; then echo 'Launch previously attempted. Inspect status; do not repeat push automatically.' >&2; return 1; fi
  if kaggle benchmarks tasks status "$task" > "$out/prelaunch-status.txt" 2>&1; then
    echo 'Remote task already exists; no repeat submission.' >&2; cat "$out/prelaunch-status.txt"; return 1
  fi
  # Require the explicit not-found response, not a network/auth failure.
  if ! grep -qi 'not found' "$out/prelaunch-status.txt"; then cat "$out/prelaunch-status.txt"; echo 'Cannot establish task is new; aborting launch.' >&2; return 1; fi
  date -Is > "$out/launch_attempted"
  kaggle benchmarks tasks push "$task" -f "$base/task.py" --wait
  kaggle benchmarks tasks run "$task" -m gpt-6.2-astra -m claude-sonnet-5-5-default
  date -Is > "$out/models_submitted"
}
collect() {
  verify
  mkdir -p "$out/downloads"
  kaggle benchmarks tasks download "$task" -o "$out/downloads"
  python3 "$base/evaluate.py" analyze
}
wait_collect() {
  for ((i=0;i<180;i++)); do
    local status
    status=$(kaggle benchmarks tasks status "$task" 2>&1) || { echo "$status"; sleep 120; continue; }
    echo "$status"
    if grep -Eq 'gpt-6\.2-astra[[:space:]]+Completed' <<<"$status" && grep -Eq 'claude-sonnet-5-5-default[[:space:]]+Completed' <<<"$status"; then collect; return; fi
    if grep -Ei '(gpt-6\.2-astra|claude-sonnet-5-5-default)[[:space:]]+(Failed|Error|Cancelled)' <<<"$status"; then echo 'A planned run failed; collecting partial outputs without retry.'; collect; return; fi
    sleep 120
  done
  echo 'Local polling ended after six hours; remote runs are not cancelled.'
}
case "${1:-night}" in
 setup) setup;;
 launch) launch;;
 status) kaggle benchmarks tasks status "$task";;
 collect) collect;;
 collect-old) old_collect;;
 night) setup; old_collect; launch; wait_collect;;
 *) echo 'Usage: bash run_research_night.sh {night|setup|launch|status|collect|collect-old}';exit 2;;
esac
