#!/usr/bin/env bash
set -euo pipefail
cd ~/AAA_GHUB/blind-feature-discovery
base=benchmarks/census-mapping-v2
out=results/census-mapping-v2
task=blind-census-mapping-v2
case "${1:-setup}" in
setup)
  test -f reference/census_proxy.csv
  test ! -e "$base" || { echo "Already prepared: $base"; exit 1; }
  mkdir -p "$base" "$out"
  cat > "$base/task.py" <<'PY'
# %%
import json, random
from pathlib import Path
import kaggle_benchmarks as kbench

BUDGET=30
REPS=10
KEYS=['c0','c1','c2','c3','c4']
ROLES=dict(zip(KEYS,['IP','app','device','OS','channel']))
ARMS=('canonical_blind','renamed_blind','renamed_semantic')
PROMPT='''You are an applied ML feature-engineering researcher. Propose exactly 30 distinct features, in descending order of expected predictive utility, for binary post-click conversion prediction. No labels, metrics, previous proposals, external data or lookup tables are available. Rows are chronologically ordered; the complete eight-hour window of unlabeled covariates is available. Features will be evaluated on a chronological split. The identifier values are categorical and their numeric encodings have no meaning.
COLUMN_INFO
Use only these JSON object schemas (K is a list of 1-4 distinct column names; T is one column outside K):
{"op":"count","keys":K}: full-window number of rows with those keys.
{"op":"nunique","keys":K,"target":T}: full-window distinct target count within group.
{"op":"cumcount","keys":K}: number of preceding rows in group (zero based).
{"op":"lag","keys":K,"k":1,"dir":"prev"}: seconds to kth previous or next event in group; k in {1,2,3}, dir in {prev,next}; missing if no such event.
{"op":"roll","keys":K,"w":60}: prior event count in group during w seconds; w in {60,600,3600}.
Full-window counts and next lags are permitted under this batch setting. No ratios, nested expressions, extra fields, or duplicate features. Optimize utility and diversity. No operation quotas. Return only JSON {"features":[...]} with 30 feature objects, not strings or explanations.'''

def design():
    rng=random.Random(650031)
    for rep in range(REPS):
        aliases=['id_a','id_b','id_c','id_d','id_e']; rng.shuffle(aliases)
        renamed=dict(zip(KEYS,aliases)); renamed['h']='h'
        identity={k:k for k in KEYS+['h']}
        order=KEYS[:]; rng.shuffle(order)
        arms=list(ARMS); rng.shuffle(arms)
        for arm in arms:
            mp=identity if arm=='canonical_blind' else renamed
            info='Columns '+', '.join(mp[k] for k in order)+' are categorical identifiers; h is the hour index (0-7). '
            if arm=='renamed_semantic':
                info+='Identifier roles: '+', '.join(mp[k]+' = '+ROLES[k] for k in order)+'.'
            else: info+='Their real-world roles are unknown.'
            prompt=PROMPT.replace('COLUMN_INFO',info)+f'\nTrial identifier: {rep+1:02d}. This identifier has no predictive meaning.'
            yield {'rep':rep,'arm':arm,'mapping':mp.copy(),'prompt':prompt}

# %%
@kbench.task(name='blind-census-mapping-v2')
def pilot(llm) -> float:
    rows=[]; good=0; path=Path('census_mapping.json')
    for row in design():
        try:
            row['raw']=str(llm.prompt(row['prompt']))
            raw=row['raw'].strip()
            if raw.startswith('```') and raw.endswith('```'):
                raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
            good+=int(len(json.loads(raw)['features'])==BUDGET)
        except Exception as exc:
            row['error']=repr(exc)
        rows.append(row)
        path.write_text(json.dumps(rows,indent=2))
    return good/(REPS*len(ARMS))

pilot.run(kbench.llm)
PY
  cat > "$base/analyze.py" <<'PY'
import csv, json, hashlib, itertools, math, random, statistics as st
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; BASE=Path(__file__).resolve().parent
OUT=ROOT/'results/census-mapping-v2'
K=tuple('c'+str(i) for i in range(5))+('h',)
B=30; REPS=10; MODELS=('gpt-6.2-astra','claude-sonnet-5-5-default'); ARMS=('canonical_blind','renamed_blind','renamed_semantic')

def canon(s):return json.dumps(s,sort_keys=True,separators=(',',':'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def normalize(s):
    fields={'count':set(),'cumcount':set(),'nunique':{'target'},'lag':{'k','dir'},'roll':{'w'}}
    if not isinstance(s,dict) or not isinstance(s.get('op'),str) or s['op'] not in fields:raise ValueError('bad op')
    op=s['op']
    if set(s)!=fields[op]|{'op','keys'}:raise ValueError('bad fields')
    ks=s['keys']
    if not isinstance(ks,list) or not 1<=len(ks)<=4 or any(not isinstance(k,str) or k not in K for k in ks) or len(set(ks))!=len(ks):raise ValueError('bad keys')
    if op=='nunique' and (s['target'] not in K or s['target'] in ks):raise ValueError('bad target')
    if op=='lag' and (type(s['k'])!=int or s['k'] not in (1,2,3) or s['dir'] not in ('prev','next')):raise ValueError('bad lag')
    if op=='roll' and (type(s['w'])!=int or s['w'] not in (60,600,3600)):raise ValueError('bad roll')
    return {**s,'keys':sorted(ks)}
def universe():
    for n in range(1,5):
        for ks in itertools.combinations(K,n):
            b={'keys':list(ks)}
            for op in ('count','cumcount'):yield {**b,'op':op}
            for t in K:
                if t not in ks:yield {**b,'op':'nunique','target':t}
            for k,d in itertools.product((1,2,3),('prev','next')):yield {**b,'op':'lag','k':k,'dir':d}
            for w in (60,600,3600):yield {**b,'op':'roll','w':w}
def parse(raw):
    raw=raw.strip()
    if raw.startswith('```') and raw.endswith('```'):raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
    x=json.loads(raw)
    if not isinstance(x,dict) or set(x)!={'features'} or not isinstance(x['features'],list):raise ValueError('bad envelope')
    return x['features']
def remap(s,mp):
    z={**s,'keys':[mp[k] for k in s['keys']]}
    if 'target' in s:z['target']=mp[s['target']]
    return canon(normalize(z))
def shape(s):return (s['op'],len(s['keys']),'h' in s['keys'],s.get('target')=='h',s.get('k'),s.get('dir'),s.get('w'))
def mean(xs):return st.mean(xs) if xs else None

def heur_score(s,semantic=False):
    # Fixed hand-written prior, not fitted to census scores. Equal scores are shuffled.
    ks=set(s['keys']); n=len(ks); op=s['op']
    v={1:1,2:3,3:2,4:0}[n]+{'count':2,'cumcount':1,'nunique':2,'lag':3,'roll':2}[op]
    if op=='lag':v+=2*(s['k']==1)+(s['k']==2)
    if op=='roll':v+=int(s['w']==600)
    if 'h' in ks:v-=1
    if semantic:
        v+=3*('c0' in ks)+int('c1' in ks)+int('c4' in ks)
        if op=='nunique':v+=2*('c0' in ks and s['target'] in ('c1','c4'))
        if op in ('lag','roll','cumcount'):v+=int('c0' in ks and 'c1' in ks)
    return v

def reference(xs,obs=None):
    a=sorted(xs); n=len(a)
    return {'mean':mean(a),'reference_95_interval':[a[int(.025*(n-1))],a[int(.975*(n-1))]],'tail_ge_observed':None if obs is None else (1+sum(v>=obs for v in a))/(n+1)}

def main():
    pr=json.loads((BASE/'protocol.json').read_text()); cp=ROOT/'reference/census_proxy.csv'
    for f,key in ((BASE/'task.py','task_sha256'),(BASE/'analyze.py','analyzer_sha256'),(cp,'census_sha256')):assert sha(f)==pr[key],f'Frozen input changed: {f}'
    U={canon(normalize(s)):normalize(s) for s in universe()}; assert len(U)==796
    score={}
    with cp.open() as f:
        for r in csv.DictReader(f):
            if r['group']!='nonratio':continue
            c=canon(normalize(json.loads(r['canon']))); assert c not in score
            score[c]=float(r['d_proxy'])
    assert set(score)==set(U) and all(math.isfinite(v) for v in score.values())
    cutoff=sorted(score.values(),reverse=True)[math.ceil(.05*len(U))-1]; elite={c for c,v in score.items() if v>=cutoff}
    ordered=sorted(U); byshape=defaultdict(list)
    for c in ordered:byshape[shape(U[c])].append(c)
    rng=random.Random(419003); draws=2000
    def metrics(ids):
        vals=sorted((score[c] for c in ids if c is not None),reverse=True)
        hits=sum(c in elite for c in ids)
        return {'hits':hits,'hit_rate':hits/B,'unique':len(vals),'mean_delta':mean(vals),'best_delta':vals[0] if vals else None,'top5_mean_delta':mean(vals[:5]) if len(vals)>=5 else None,'curve_hits':{str(k):sum(c in elite for c in ids[:k]) for k in (5,10,20,30)},'curve_best':{str(k):max((score[c] for c in ids[:k] if c is not None),default=None) for k in (5,10,20,30)}}
    # Precompute strong score-free controls, at same raw evaluation budget.
    control_draws={}
    for name in ('uniform','structural_heuristic','semantic_heuristic'):
        seqs=[]
        for _ in range(draws):
            if name=='uniform':ids=rng.sample(ordered,B)
            else:
                ids=ordered[:];rng.shuffle(ids)
                ids.sort(key=lambda c:heur_score(U[c],name=='semantic_heuristic'),reverse=True);ids=ids[:B]
            seqs.append(metrics(ids))
        control_draws[name]=seqs
    controls={name:{'hits':reference([r['hits'] for r in rs]),'curve_mean_hits':{k:mean([r['curve_hits'][k] for r in rs]) for k in ('5','10','20','30')},'mean_top5_delta':mean([r['top5_mean_delta'] for r in rs])} for name,rs in control_draws.items()}
    # Reproduce the task design without importing a hosted dependency.
    expected={}; design_rng=random.Random(650031)
    for rep in range(REPS):
        aliases=['id_a','id_b','id_c','id_d','id_e'];design_rng.shuffle(aliases)
        mp=dict(zip(K[:-1],aliases));mp['h']='h'
        order=list(K[:-1]);design_rng.shuffle(order); arms=list(ARMS);design_rng.shuffle(arms)
        for a in ARMS:expected[rep,a]={k:k for k in K} if a=='canonical_blind' else mp.copy()
    runs=[]; missing=[]; slots_by={}
    for model in MODELS:
        paths=[p for p in sorted((OUT/'downloads').rglob('census_mapping.json')) if model in p.relative_to(OUT/'downloads').parts[:-1]]
        if len(paths)!=1:
            missing.append({'model':model,'reason':'expected exactly one run','files':[str(p) for p in paths]});continue
        rows=json.loads(paths[0].read_text())
        for rep,a in itertools.product(range(REPS),ARMS):
            matches=[r for r in rows if r.get('rep')==rep and r.get('arm')==a]
            if len(matches)!=1 or 'raw' not in matches[0]:missing.append({'model':model,'rep':rep,'arm':a,'reason':'missing/API failure'});continue
            row=matches[0]; assert row['mapping']==expected[rep,a], 'Mapping mismatch'
            inv={v:k for k,v in row['mapping'].items()}; errors=Counter()
            try:items=parse(row['raw'])
            except (ValueError,TypeError,IndexError,AttributeError):items=[];errors['malformed_response']+=1
            ids=[];seen=set()
            for s in items[:B]:
                try:
                    if not isinstance(s,dict) or not isinstance(s.get('keys'),list):raise ValueError('bad spec')
                    c=remap(s,inv)
                    if c in seen:errors['duplicate']+=1;ids.append(None)
                    else:ids.append(c);seen.add(c)
                except (ValueError,TypeError,KeyError):errors['invalid']+=1;ids.append(None)
            ids += [None]*(B-len(ids)); slots_by[model,rep,a]=ids
            m=metrics(ids);counts=Counter(shape(U[c]) for c in ids if c is not None)
            matched=[sum(c in elite for sh,n in counts.items() for c in rng.sample(byshape[sh],n)) for _ in range(draws)]
            m.update(model=model,rep=rep,arm=a,mapping=row['mapping'],returned=len(items),errors=dict(errors),missing_slots=max(0,B-len(items)),extra=max(0,len(items)-B),matched=reference(matched,m['hits']),matched_excess=m['hits']-mean(matched),control_excess={name:m['hits']-v['hits']['mean'] for name,v in controls.items()},operations=dict(Counter(U[c]['op'] for c in ids if c is not None)),specs=[json.loads(c) if c else None for c in ids]);runs.append(m)
    summary={}
    for model,a in itertools.product(MODELS,ARMS):
        rs=[r for r in runs if r['model']==model and r['arm']==a]; sets=[set(c for c in slots_by[model,r['rep'],a] if c is not None) for r in rs]
        summary[f'{model}/{a}']={'runs':len(rs),'mean_hits':mean([r['hits'] for r in rs]),'mean_hit_rate':mean([r['hit_rate'] for r in rs]),'mean_matched_excess':mean([r['matched_excess'] for r in rs]),'mean_top5_delta':mean([r['top5_mean_delta'] for r in rs if r['top5_mean_delta'] is not None]),'mean_unique':mean([r['unique'] for r in rs]),'unique_across_runs':len(set().union(*sets)),'mean_jaccard':mean([len(x&y)/len(x|y) for x,y in itertools.combinations(sets,2) if x|y]),'curve_mean_hits':{k:mean([r['curve_hits'][k] for r in rs]) for k in ('5','10','20','30')}}
    by={(r['model'],r['rep'],r['arm']):r for r in runs}; contrasts={}
    for name,a,b in [('semantic_effect','renamed_semantic','renamed_blind'),('renaming_effect','renamed_blind','canonical_blind')]:
        pairs=[];blocks=[]
        for rep in range(REPS):
            ds=[]
            for model in MODELS:
                if (model,rep,a) in by and (model,rep,b) in by:
                    d=by[model,rep,a]['hit_rate']-by[model,rep,b]['hit_rate'];ds.append(d);pairs.append({'model':model,'rep':rep,'hit_rate_difference':d})
            if len(ds)==len(MODELS):blocks.append(mean(ds))
        bs=[mean(rng.choices(blocks,k=len(blocks))) for _ in range(10000)] if len(blocks)==REPS else []
        contrasts[name]={'mean_complete_block_difference':mean(blocks),'n_complete_blocks':len(blocks),'descriptive_block_bootstrap_95_interval':reference(bs)['reference_95_interval'] if bs else None,'pairs':pairs}
    report={'status':'complete' if not missing and len(runs)==len(MODELS)*REPS*len(ARMS) else 'partial','universe':len(U),'elite_count':len(elite),'elite_cutoff':cutoff,'primary':'renamed semantic minus renamed blind hit rate, paired by model and mapping block','summary':summary,'controls':controls,'contrasts':contrasts,'missing':missing,'runs':runs,'limitations':['One known task, DEV individual proxy gains, no stack or independent-day claim.','Ten randomized mapping blocks with two fixed models; bootstrap conditions on these models and this task, not population inference. Shared mappings are the resampling unit.','No evidence about memorization from renaming alone. Canonical-versus-renamed contrast changes alias vocabulary and assignment jointly, while preserving underlying role presentation order; semantic contrast keeps both fixed.','Heuristics are hand-written, pilot-informed controls, not learned or optimized on this census. No tuning after results.','Hosted default reasoning settings, possible response caching/dependence, cost and training-data contamination unverified. Automatic default model excluded.','Invalid, duplicate and missing slots count as misses; API failures are missing runs. Matched control conditions on valid unique proposals.']}
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('status','elite_count','summary','controls','contrasts','missing')},indent=2))
if __name__=='__main__':main()
PY
  cat > "$base/PROTOCOL.md" <<'EOF'
# Randomized naming and semantic information

Primary descriptive endpoint: difference in top-5% census hits per 30 raw slots, semantic vs blind on the same randomized aliases and presentation order. Secondary: canonical blind vs renamed blind, discovery curves, redundancy and score-free heuristics. Ten mapping blocks, two fixed models; random call order, shared mappings across models, 30 proposals per call, no feedback. One known dataset, so this is an extended pilot and not a population-level confirmation. No new model training. The previous pilot was used to choose this experiment; it is not pooled for inference.

Controls: 2,000 uniform distinct draws, fixed structural and semantic heuristic rankings with randomized ties (no census score in rankings), and structure-matched draws for each run. Primary contrast pairs by block and model, averages over the two models and bootstraps whole complete blocks. The interval is descriptive and conditional on this task; do not claim independent task replication. Missing API runs are not imputed, malformed outputs count as misses. Freeze prompts, evaluator and census hashes before submission. No use of Nov 7 or leaderboard results. The automatically executed default model is not in the frozen cohort. A separate synthetic-task experiment is required to investigate transfer and contamination; this experiment does not establish either.
EOF
  python3 - "$base" <<'PY'
import json,hashlib,sys
from pathlib import Path
b=Path(sys.argv[1]);h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(b/'protocol.json').write_text(json.dumps({'census_sha256':h(Path('reference/census_proxy.csv')),'task_sha256':h(b/'task.py'),'analyzer_sha256':h(b/'analyze.py'),'models':['gpt-6.2-astra','claude-sonnet-5-5-default'],'reps':10,'budget':30,'arms':['canonical_blind','renamed_blind','renamed_semantic']},indent=2)+'\n')
PY
  python3 -m py_compile "$base/task.py" "$base/analyze.py"
  git add "$base/task.py" "$base/analyze.py" "$base/PROTOCOL.md" "$base/protocol.json"
  git commit --only -m 'Freeze randomized identifier and heuristic census comparison' -- "$base/task.py" "$base/analyze.py" "$base/PROTOCOL.md" "$base/protocol.json"
  echo 'Prepared. Check daily/monthly AI quota in Kaggle UI before push (60 planned calls plus default run).'
  ;;
push)
  python3 - "$base" <<'PY'
import json,hashlib,sys
from pathlib import Path
b=Path(sys.argv[1]);p=json.loads((b/'protocol.json').read_text());h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert p['task_sha256']==h(b/'task.py') and p['analyzer_sha256']==h(b/'analyze.py') and p['census_sha256']==h(Path('reference/census_proxy.csv'))
PY
  kaggle benchmarks tasks push "$task" -f "$base/task.py" --wait
  kaggle benchmarks tasks run "$task" -m gpt-6.2-astra -m claude-sonnet-5-5-default
  ;;
status) kaggle benchmarks tasks status "$task" ;;
collect)
  mkdir -p "$out/downloads"
  kaggle benchmarks tasks download "$task" -o "$out/downloads"
  python3 "$base/analyze.py"
  ;;
*) echo 'Usage: bash run_census_mapping.sh {setup|push|status|collect}' >&2;exit 2;;
esac
