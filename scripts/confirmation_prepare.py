import ast, hashlib, itertools, json, math, os, random, statistics as st
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v): p.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')

def prepare():
    p=ROOT/'data/manifest.json'; m=json.loads(p.read_text()); h=sha(p)
    scores={i:float(r['d_proxy']) for i,r in m['cached'].items()}; jobs={j['id'] for j in m['jobs']}; hashes={str(p.relative_to(ROOT)):h}
    for f in sorted((ROOT/'results/workers').glob('*/scores.jsonl')):
        hashes[str(f.relative_to(ROOT))]=sha(f)
        for line in f.read_text().splitlines():
            r=json.loads(line); i=r['id']
            if r['manifest_hash']!=h or i not in jobs: raise ValueError(f'wrong manifest or id: {f}')
            if 'd_proxy' not in r: continue
            v=float(r['d_proxy'])
            if i in scores and abs(scores[i]-v)>1e-9: raise ValueError('conflicting score '+i)
            scores[i]=v
    if set(scores)!=set(m['specs']) or not all(map(math.isfinite,scores.values())): raise ValueError('Incomplete/nonfinite DEV scores: collect original workers first')
    for f in ('results/report.json','scripts/worker.py','legacy/census_runner.py','legacy/kernel-metadata.json'):
        hashes[f]=sha(ROOT/f)
    rng=random.Random(86271); K=10; runs=defaultdict(set); nulls=defaultdict(set); models_by_id=defaultdict(set)
    def allowed(i):
        s=m['specs'][i]; return not(s['op']=='lag' and s['mode']=='next')
    for r in m['rows']:
        if r['valid']:
            models_by_id[r['id']].add(r['model'])
            if allowed(r['id']):runs[r['model'],r['run']].add(r['id'])
    for r in m['controls']:
        if allowed(r['id']):nulls[r['model'],r['run'],r['rep']].add(r['id'])
    models=sorted({k[0] for k in runs}); assert len(models)==4 and len(runs)==12 and m['reps']==3
    arms=[]; groups=[]
    def arm(name,pool,budget,**meta):
        assert budget>=K
        pool=rng.sample(sorted(pool),budget); top=sorted(pool,key=lambda i:(-scores[i],i))[:K]
        arms.append(dict(id=name,budget=budget,candidates=sorted(pool),selected=top,dev_top10_mean=st.mean(scores[i] for i in top),**meta))
        return name
    for j,((model,run),a) in enumerate(sorted(runs.items())):
        bs=[nulls[model,run,r] for r in range(m['reps'])]; budget=min(map(len,[a]+bs)); g=f'H1-{j+1:02d}'
        llm=arm(g+'-llm',a,budget,group=g,kind='llm',model=model,run=run)
        controls=[arm(g+f'-null{r}',b,budget,group=g,kind='control',model=model,run=run,rep=r) for r,b in enumerate(bs)]
        groups.append(dict(id=g,arms=[llm]+controls))
    # H2: four balanced mixtures; each model omitted once, same three proposal calls and equal unique budgets.
    within=[set.union(*(v for (x,_),v in runs.items() if x==model)) for model in models]
    mixed=[]; mixes=[]
    for omit in models:
        choices=[(model,rng.choice(sorted(r for x,r in runs if x==model))) for model in models if model!=omit]
        mixed.append(set.union(*(runs[k] for k in choices))); mixes.append(choices)
    budget=min(map(len,within+mixed))
    for j,(model,a) in enumerate(zip(models,within)):
        g=f'H2-within-{j+1}'; groups.append(dict(id=g,arms=[arm(g,a,budget,group=g,kind='within',model=model)]))
    for j,(choices,a) in enumerate(zip(mixes,mixed)):
        g=f'H2-mixed-{j+1}'; groups.append(dict(id=g,arms=[arm(g,a,budget,group=g,kind='mixed',sources=choices)]))
    # Where is the advantage? Use the original paired identifier permutations, not independent observations.
    strata=defaultdict(list)
    for r in m['controls']:
        i,j=r['source'],r['id']; s=m['specs'][i]
        if not allowed(i) or not allowed(j): continue
        width=len(s['keys']) if 'keys' in s else None
        for field,key in [('op',s['op']),('width',str(width) if width is not None else 'ratio'),('model',r['model'])]:
            strata[field,key].append(scores[i]-scores[j])
    diagnostics=[dict(field=f,value=k,n=len(v),mean_delta=st.mean(v),median_delta=st.median(v),win_fraction=sum(x>0 for x in v)/len(v)) for (f,k),v in sorted(strata.items())]
    plan=dict(version=1,seed=86271,train_seeds=[0],stack_size=K,days=['2017-11-09','2017-11-07'],source_hashes=hashes,arms=arms,groups=groups,specs=m['specs'],dev_scores=scores,consensus={i:len(v) for i,v in models_by_id.items()},dev_diagnostics=diagnostics,primary='mean across 12 runs of LLM top10 full-track stack AUC minus mean of 3 equally searched control top10 stack AUCs on Nov7',availability='prior-only features; next lags excluded; numeric ID roll retained; full-day dense ID mapping',notes='No holdout selection or tuning; day-specific retraining, not cross-day model transfer; H2 secondary.')
    return plan

def build(plan):
    path=ROOT/'data/confirmation_plan.json'; dump(path,plan); h=sha(path)
    src=(ROOT/'legacy/census_runner.py').read_text(); lines=src.splitlines(keepends=True)
    for n in reversed(ast.parse(src).body):
        if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test) and '__main__' in ast.unparse(n.test): del lines[n.lineno-1:n.end_lineno]
    src=''.join(lines); worker=(ROOT/'scripts/worker.py').read_text(); extra=(ROOT/'scripts/confirmation_worker.py').read_text()
    n=int(os.environ.get('WORKERS','4')); assert n in (2,4), 'WORKERS must be 2 or 4'
    slots=n//2; byid={a['id']:a for a in plan['arms']}; shards=[[] for _ in range(slots)]; loads=[0]*slots
    for g in sorted(plan['groups'],key=lambda g:-len(g['arms'])):
        i=min(range(slots),key=lambda x:loads[x]); shards[i].extend(byid[x] for x in g['arms']); loads[i]+=len(g['arms'])
    meta=json.loads((ROOT/'legacy/kernel-metadata.json').read_text()); user=os.environ.get('KUSER') or meta['id'].split('/')[0]; kernels=[]
    # With 4 workers both days have a CPU and GPU-hosted CPU fit. With 2, both use CPU hosts.
    for di,day in enumerate(plan['days']):
        for j,arms in enumerate(shards):
            slug=f'blind-confirm-{h[:8]}-{day[-2:]}-{j+1}'; d=ROOT/'kaggle'/slug; d.mkdir(parents=True,exist_ok=True)
            md={**meta,'id':f'{user}/{slug}','title':slug,'code_file':'run.py','enable_gpu':j>=1}; dump(d/'kernel-metadata.json',md)
            ids=sorted({i for a in arms for i in a['selected']}); config=dict(hash=h,day=day,arms=[{k:a[k] for k in ('id','selected')} for a in arms],specs={i:plan['specs'][i] for i in ids},replicate_proxy=day=='2017-11-07',train_seeds=plan['train_seeds'])
            text=src+'\n'+worker+'\n'+extra+'\nCONF='+repr(config)+'\nif __name__=="__main__": confirmation_worker()\n'; compile(text,str(d/'run.py'),'exec'); (d/'run.py').write_text(text)
            kernels.append(slug); print(slug,len(arms),'stacks;',len(ids),'unique selected features;', 'GPU host / CPU fit' if j>=1 else 'CPU host')
    dump(ROOT/'data/confirmation_kernels.json',kernels)

if __name__=='__main__': build(prepare())
