#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
for f in data/manifest.json results/report.json scripts/worker.py legacy/census_runner.py legacy/kernel-metadata.json; do
  [[ -f "$f" ]] || { echo "Missing $f. Run inside blind-feature-discovery after collecting discovery results."; exit 1; }
done
if git rev-parse --verify refs/tags/blind-confirmation-freeze >/dev/null 2>&1; then
  echo 'Already frozen. Use bash scripts/confirmation_jobs.sh status|collect|push'; exit 1
fi
git diff --cached --quiet || { echo 'Commit or unstage unrelated staged changes first.'; exit 1; }
mkdir -p scripts docs data results/confirmation
cat > scripts/confirmation_prepare.py <<'PY'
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
PY
cat > scripts/confirmation_worker.py <<'PY'
# Uses unchanged historical Track and the expanded-grammar new_compute.
import gc, hashlib, json, os, time
from pathlib import Path

def confirmation_worker():
    global WINDOW_DAY, DAY_START_ROW
    unit_tests(); assert not TEST, 'AF_TEST must be unset'
    WINDOW_DAY=CONF['day']; assert WINDOW_DAY in ('2017-11-09','2017-11-07')
    # For Nov7 scan from beginning; never guess the day offset.
    if WINDOW_DAY=='2017-11-07': DAY_START_ROW=0
    work=Path('/kaggle/working'); work.mkdir(parents=True,exist_ok=True)
    out=work/'confirmation.jsonl'; start=time.monotonic(); done={}
    if out.exists():
        for line in out.read_text().splitlines():
            r=json.loads(line); assert r['hash']==CONF['hash'] and r['day']==WINDOW_DAY
            done[r['kind'],r['id'],r['seed']]=r
    def emit(kind,id,seed,**vals):
        r=dict(hash=CONF['hash'],day=WINDOW_DAY,kind=kind,id=id,seed=seed,**vals)
        with out.open('a') as f: f.write(json.dumps(r,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
        done[kind,id,seed]=r; print(json.dumps(r),flush=True)
    def guard():
        if (time.monotonic()-start)>8.5*3600:
            print('TIME_GUARD: clean stop; partial output only',flush=True); raise SystemExit(0)
    W=get_window(Path('/tmp/blind_confirmation_windows')); full=Track(W,F['neg_train'],F['neg_eval'])
    cache=Path('/tmp')/('confirm_cols_'+CONF['hash'][:12]+'_'+WINDOW_DAY); cache.mkdir(exist_ok=True)
    def cols(i,track,window,tag):
        p=cache/(tag+'_'+i+'.npz')
        if not p.exists():
            guard(); a=new_compute(CONF['specs'][i],window); c=track.col(a); del a
            tmp=p.with_suffix('.tmp.npz');np.savez(tmp,*c);os.replace(tmp,p);del c
        with np.load(p) as z:return tuple(z[f'arr_{k}'] for k in range(3))
    def blocks(y,p):
        ans=[]
        for ix in np.array_split(np.arange(len(y)),12):
            yy=y[ix];ans.append(float(roc_auc_score(yy,p[ix])) if len(yy) and yy.min()!=yy.max() else None)
        return ans
    # Primary full-track stacks first, so secondary proxy fits cannot delay the core result.
    for seed in CONF['train_seeds']:
        guard(); b=full.fit([],seed); ba=float(b['auc']); bb=blocks(full.yev,b['pred']); del b
        old=done.get(('full_base','base',seed))
        if old: assert abs(old['auc']-ba)<1e-6
        else: emit('full_base','base',seed,auc=ba,blocks=bb,eval_n=len(full.yev),eval_pos=int(full.yev.sum()))
        for a in CONF['arms']:
            if ('full_stack',a['id'],seed) in done: continue
            guard(); t=time.monotonic(); x=[cols(i,full,W,'full') for i in a['selected']]; r=full.fit(x,seed); del x
            ab=blocks(full.yev,r['pred']); emit('full_stack',a['id'],seed,auc=float(r['auc']),delta=float(r['auc']-ba),blocks=ab,seconds=time.monotonic()-t,iters=int(r['iters'])); del r;gc.collect()
    # Secondary replication: fixed DEV-selected individual features, never re-rank on Nov7.
    if CONF['replicate_proxy']:
        Wp={k:v[W['c0']%F['proxy_mod']==0] for k,v in W.items()}; del W,full;gc.collect()
        prox=Track(Wp,F['proxy_neg_train'],1.0); seed=0;guard(); b=prox.fit([],seed);ba=float(b['auc']);del b
        old=done.get(('proxy_base','base',seed))
        if old: assert abs(old['auc']-ba)<1e-6
        else:emit('proxy_base','base',seed,auc=ba,eval_n=len(prox.yev),eval_pos=int(prox.yev.sum()))
        for i,s in sorted(CONF['specs'].items()):
            if ('proxy_single',i,seed) in done:continue
            guard(); t=time.monotonic(); a=new_compute(s,Wp); r=prox.fit([prox.col(a)],seed);del a
            emit('proxy_single',i,seed,auc=float(r['auc']),delta=float(r['auc']-ba),seconds=time.monotonic()-t);del r
    print('CONFIRMATION_DONE',flush=True)
PY
cat > scripts/confirmation_analyze.py <<'PY'
import hashlib,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; p=ROOT/'data/confirmation_plan.json'; plan=json.loads(p.read_text()); h=hashlib.sha256(p.read_bytes()).hexdigest()
rows={}; errors=[]
for f in sorted((ROOT/'results/confirmation/workers').glob('*/confirmation.jsonl')):
    for line in f.read_text().splitlines():
        r=json.loads(line); assert r['hash']==h,'wrong frozen plan'; k=(r['day'],r['kind'],r['id'],r['seed'])
        if k in rows and abs(rows[k]['auc']-r['auc'])>1e-6: raise ValueError(f'Conflicting duplicate {k}')
        rows[k]=r
arms=plan['arms']; groups=plan['groups']; days=plan['days']; seeds=plan['train_seeds']; ids={i for a in arms for i in a['selected']}
expected={(d,'full_stack',a['id'],s) for d in days for a in arms for s in seeds}|{(d,'full_base','base',s) for d in days for s in seeds}
proxy_expected={('2017-11-07','proxy_single',i,0) for i in ids}|{('2017-11-07','proxy_base','base',0)}
missing=expected-set(rows); mp=proxy_expected-set(rows)
status=dict(full_done=len(expected)-len(missing),full_expected=len(expected),proxy_done=len(proxy_expected)-len(mp),proxy_expected=len(proxy_expected),missing_full=sorted(missing),missing_proxy=sorted(mp))
print(json.dumps({k:v for k,v in status.items() if not k.startswith('missing')},indent=2))
(ROOT/'results/confirmation/status.json').write_text(json.dumps(status,indent=2)+'\n')
if missing:raise SystemExit('Full stacks incomplete; no final comparison on selected subset.')

def mean(v):return st.mean(v)
def describe(v):return dict(mean=mean(v),median=st.median(v),min=min(v),max=max(v),wins=sum(x>0 for x in v),n=len(v))
byid={a['id']:a for a in arms}; report=dict(plan_hash=h,status=status,days={},dev_where_why=plan['dev_diagnostics'],notes=['DEV-selected fixed features, Nov7 unseen before this frozen run (assuming prior seal intact).','Within-day retraining with day-specific ID encoding; not cross-day transfer or leaderboard submission.','Full track retains historical negative subsampling; AUC differences are descriptive.','Only next lags excluded: numeric identifier rolls and full-day encoding remain; not an online deployment claim.','Run/control/model comparisons share features and data. No independent-replicate p-values.','Top10 stack selection uses individual proxy scores, not greedy conditional utility.','H2 four fixed balanced mixtures; secondary.'])
for d in days:
    s=seeds[0]; base=rows[d,'full_base','base',s]; vals={a['id']:rows[d,'full_stack',a['id'],s] for a in arms}; pairs=[]
    for g in groups:
        if not g['id'].startswith('H1'):continue
        l,*cs=g['arms']; la=vals[l]['auc']; ca=[vals[c]['auc'] for c in cs]; block=[]
        for k in range(12):
            v=[vals[c]['blocks'][k] for c in cs]; x=vals[l]['blocks'][k];block.append(x-mean(v) if x is not None and all(z is not None for z in v) else None)
        pairs.append(dict(group=g['id'],model=byid[l]['model'],run=byid[l]['run'],llm_auc=la,control_aucs=ca,llm_gain=la-base['auc'],control_gain=mean(ca)-base['auc'],advantage=la-mean(ca),block_advantages=block))
    w=[vals[a['id']]['auc'] for a in arms if a['kind']=='within']; x=[vals[a['id']]['auc'] for a in arms if a['kind']=='mixed']
    report['days'][d]=dict(baseline=base['auc'],eval_n=base['eval_n'],eval_pos=base['eval_pos'],H1_stack=describe([p['advantage'] for p in pairs]),llm_stack_gain=describe([p['llm_gain'] for p in pairs]),control_stack_gain=describe([p['control_gain'] for p in pairs]),pairs=pairs,H2_stack=dict(within=w,mixed=x,difference=mean(x)-mean(w)),stack_results=vals)
if not mp:
    fresh={i:rows['2017-11-07','proxy_single',i,0]['delta'] for i in ids}; dev=plan['dev_scores']; contrasts=[]
    for g in groups:
        if not g['id'].startswith('H1'):continue
        l,*cs=g['arms']
        def metric(a,score):return mean(score[i] for i in byid[a]['selected'])
        contrasts.append(dict(group=g['id'],dev=metric(l,dev)-mean(metric(c,dev) for c in cs),fresh=metric(l,fresh)-mean(metric(c,fresh) for c in cs)))
    from scipy.stats import spearmanr
    rho=float(spearmanr([dev[i] for i in sorted(ids)],[fresh[i] for i in sorted(ids)]).statistic)
    report['selected_single_replication']=dict(n=len(ids),spearman=rho if math.isfinite(rho) else None,dev_advantage=describe([r['dev'] for r in contrasts]),fresh_advantage=describe([r['fresh'] for r in contrasts]),pairs=contrasts,scores=fresh,scope='DEV-selected subset only; not an unbiased estimate of grammar-wide consensus or rarity.')
else:report['selected_single_replication']='Incomplete: no subset analysis.'
(ROOT/'results/confirmation/report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
for d,v in report['days'].items():print(d,json.dumps({k:v[k] for k in ('baseline','H1_stack','llm_stack_gain','control_stack_gain','H2_stack')},indent=2))
if mp:print('Full stack report ready; secondary individual replication incomplete.')
PY
cat > scripts/confirmation_jobs.sh <<'BASH'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mapfile -t slugs < <(python3 -c 'import json; print("\n".join(json.load(open("data/confirmation_kernels.json"))))')
mode=${1:-status}
case "$mode" in
 push)
  git rev-parse --verify refs/tags/blind-confirmation-freeze >/dev/null
  git diff --quiet blind-confirmation-freeze -- data/confirmation_plan.json data/confirmation_kernels.json scripts/confirmation* scripts/worker.py legacy docs/CONFIRMATION_PROTOCOL.md "${slugs[@]/#/kaggle/}" || { echo 'Frozen inputs changed';exit 1; }
  failed=0; for slug in "${slugs[@]}"; do kaggle kernels push -p "kaggle/$slug" || failed=1; done; exit "$failed";;
 status|collect)
  for slug in "${slugs[@]}"; do
    id=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["id"])' "kaggle/$slug/kernel-metadata.json")
    if [[ $mode == status ]]; then kaggle kernels status "$id" || true
    else mkdir -p "results/confirmation/workers/$slug"; kaggle kernels output "$id" -p "results/confirmation/workers/$slug" || true; fi
  done
  [[ $mode != collect ]] || python3 scripts/confirmation_analyze.py;;
 *) echo 'Use push, status or collect'; exit 2;;
esac
BASH
cat > docs/CONFIRMATION_PROTOCOL.md <<'DOC'
# Frozen follow-up: blind feature discovery

Primary: Nov 7 mean AUC advantage of 12 LLM top-10 feature stacks over three matched random top-10 stacks per run. Each run's four candidate pools are reduced to the same unique budget with a seeded draw, then ranked by existing DEV single-feature proxy gain. Exactly the same selected specifications are evaluated on Nov 9 and Nov 7. Do not reselect on Nov 7. All next lags excluded in this follow-up; numeric-ID roll features retained to preserve the expanded grammar. Use unchanged expanded feature computations and historical full-track LightGBM, same seed and subsampling. Day-specific encoding and within-day retraining are intentional; this tests portability of feature specifications, not a model trained on one day and deployed on another. Full AUC is the historical sampled evaluation fold, not a Kaggle leaderboard prediction. No submission.

Secondary: H2 four within-model three-run unions versus four balanced cross-model three-run unions, each reduced to the same candidate budget and top 10. H2 uses a fixed random mixture design, not all 108 mixtures. On Nov 7, also evaluate individual proxy gains of the union of selected features and compare fixed DEV-selected top-10 means and Spearman rank correlation. This selected sample cannot establish grammar-wide consensus or rarity. DEV-only diagnostics report mean paired feature-level advantage by operation, width, and model; matching is conditional on LLM feature structure, not a uniform full-grammar baseline. Contrasts are dependent, descriptive. No new tuning on Nov 7. Temporal-block differences are descriptive, not independent samples. No model leaderboard rank claim (model-specific prompts confound identity). If run incomplete, collect and report missing arms; do not change selection based on partial results. Retrying the exact same frozen shard is permitted for execution failures, but Nov 7 is no longer unopened after its first read. Git tag and plan hash freeze before push. No remote Git push.
DOC
chmod +x scripts/confirmation_jobs.sh
python3 scripts/confirmation_prepare.py
python3 -c 'import runpy; runpy.run_path("scripts/worker.py")["unit_tests"]()'
python3 -m py_compile scripts/confirmation_{prepare,worker,analyze}.py
printf '\nresults/confirmation/\n__pycache__/\n' >> .gitignore
mapfile -t slugs < <(python3 -c 'import json; print("\n".join(json.load(open("data/confirmation_kernels.json"))))')
git add .gitignore scripts/confirmation* docs/CONFIRMATION_PROTOCOL.md data/confirmation_plan.json data/confirmation_kernels.json "${slugs[@]/#/kaggle/}"
git commit -m 'Freeze independent-day feature stack confirmation and discovery diagnostics'
git tag blind-confirmation-freeze
if [[ ${1:-} == --push ]]; then bash scripts/confirmation_jobs.sh push; else echo 'Prepared. To launch: bash scripts/confirmation_jobs.sh push'; fi
