"""Descriptive DEV analysis. A fresh-day stack confirmation is intentionally separate."""
import hashlib,itertools,json,random,statistics as st
from pathlib import Path
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1];p=ROOT/'data/manifest.json';m=json.loads(p.read_text());h=hashlib.sha256(p.read_bytes()).hexdigest()
scores={i:r['d_proxy'] for i,r in m['cached'].items()}; fresh={}; errors=[]
for f in sorted((ROOT/'results/workers').glob('*/scores.jsonl')):
    for line in f.read_text().splitlines():
        r=json.loads(line)
        if r.get('manifest_hash')!=h:raise ValueError(f'wrong manifest: {f}')
        if r['id'] not in {j['id'] for j in m['jobs']}:raise ValueError('unknown worker id')
        if 'd_proxy' in r:
            if r['id'] in fresh and abs(fresh[r['id']]-r['d_proxy'])>1e-9:raise ValueError('conflicting scores')
            fresh[r['id']]=r['d_proxy']
        else:errors.append(r)
scores.update(fresh);missing=set(m['specs'])-set(scores)
print(f'{len(scores)}/{len(m["specs"])} scores; missing {len(missing)}, error records {len(errors)}')
if missing:
    (ROOT/'results/missing_after_run.json').write_text(json.dumps([j for j in m['jobs'] if j['id'] in missing],indent=2));raise SystemExit('Incomplete experiment; do not silently analyze a selected subset.')
rng=random.Random(73142); rows=[r for r in m['rows'] if r['valid'] and not r['duplicate']]; controls=m['controls'];runs=defaultdict(set);nulls=defaultdict(set)
for r in rows:runs[r['model'],r['run']].add(r['id'])
for r in controls:nulls[r['model'],r['run'],r['rep']].add(r['id'])
def metric(ids):
    v=sorted((scores[i] for i in ids),reverse=True);return st.mean(v[:min(10,len(v))])
def subsample(ids,n):return rng.sample(sorted(ids),n)
def compare(a,b,n=None):
    n=min(len(a),len(b)) if n is None else n
    if not n:return None
    return st.mean(metric(subsample(a,n))-metric(subsample(b,n)) for _ in range(100))
def allowed(i,mode):
    s=m['specs'][i]
    if mode!='batch' and s['op']=='lag' and s['mode']=='next':return False
    if mode=='causal_no_numeric_id_roll' and s['op']=='roll' and s['target']!='h':return False
    return True
# H1/H6: equal unique budgets across real/control and both availability modes within each paired run.
contrasts=[]
for (model,run),a in runs.items():
    for rep in range(m['reps']):
        b=nulls[model,run,rep];ac={i for i in a if allowed(i,'causal')};bc={i for i in b if allowed(i,'causal')};n=min(len(ac),len(bc),len(a),len(b))
        if not n:continue
        batch=compare(a,b,n);causal=compare(ac,bc,n)
        an={i for i in a if allowed(i,'causal_no_numeric_id_roll')};bn={i for i in b if allowed(i,'causal_no_numeric_id_roll')}
        contrasts.append(dict(model=model,run=run,rep=rep,budget=n,batch_advantage=batch,causal_advantage=causal,advantage_loss=batch-causal,no_numeric_id_roll_advantage=compare(an,bn)))
# H2: all triples of independent runs from distinct models vs all three runs from one model.
models=sorted({k[0] for k in runs});within=[set.union(*(v for (x,_),v in runs.items() if x==model)) for model in models];mixed=[]
for triple in itertools.combinations(models,3):
    pools=[[v for (x,_),v in runs.items() if x==model] for model in triple]
    for combo in itertools.product(*pools):mixed.append(set.union(*combo))
budget=min(map(len,within+mixed));
def pool_metric(a):return st.mean(metric(subsample(a,budget)) for _ in range(100))
w=[pool_metric(a) for a in within];x=[pool_metric(a) for a in mixed]
# H3: feature consensus by independent model identity; within-family comparisons avoid composition confounds.
byid=defaultdict(set)
for r in rows:byid[r['id']].add(r['model'])
consensus=[]
for op in sorted({m['specs'][i]['op'] for i in byid}):
    for k in range(1,5):
        v=[scores[i] for i,a in byid.items() if len(a)==k and m['specs'][i]['op']==op]
        if v:consensus.append(dict(op=op,models=k,n=len(v),mean=st.mean(v),median=st.median(v)))
# H5: descriptive redundancy and validity, not predictive redundancy (requires stack tests).
compliance=[]
for model in models:
    rr=[r for r in m['rows'] if r['model']==model];valid=[r for r in rr if r['valid']];compliance.append(dict(model=model,raw=len(rr),invalid=len(rr)-len(valid),within_run_duplicates=sum(r.get('duplicate',False) for r in rr),unique=len({r['id'] for r in valid})))
# H4 exploratory: empirical rarity (single-model vs multi-model), not a full grammar probability.
report=dict(endpoint='mean top 10 individual proxy AUC deltas at equal unique budgets; not a stack score',H1_H6=contrasts,H1_H6_means={k:st.mean(r[k] for r in contrasts) for k in ('batch_advantage','causal_advantage','advantage_loss')},H2=dict(budget=budget,within= w,mixed=x,mean_within=st.mean(w),mean_mixed=st.mean(x),difference=st.mean(x)-st.mean(w)),H3=consensus,H5=compliance,limitations=['DEV only; shared features and runs are dependent','Three runs per model; no population-level statistical claim','H1 controls randomize identifiers conditional on proposed structure, not the entire grammar','H6 only tests next-lag availability and numeric-ID rolling sensitivity; no online deployment claim','No independent-day or stack evaluation yet'])
(ROOT/'results/report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps({k:v for k,v in report.items() if k in ('H1_H6_means','H3','H5')},indent=2));print('H2 difference',report['H2']['difference'],'budget',budget)

