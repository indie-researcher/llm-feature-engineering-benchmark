#!/usr/bin/env bash
set -euo pipefail
cd ~/AAA_GHUB/blind-feature-discovery
base=benchmarks/census-pilot-v1
out=results/census-pilot-v1
task=blind-census-pilot-v1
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

BUDGET = 30
REPS = 3
MODELS = ['gpt-6.2-astra', 'claude-sonnet-5-5-default']
KEYS = ['c0','c1','c2','c3','c4','h']
PROMPT = '''You are an applied ML feature-engineering researcher. Propose exactly 30 distinct features, in descending order of expected predictive utility, for binary post-click conversion prediction. No labels, metrics, previous proposals, external data or lookup tables are available. Rows are chronologically ordered; the complete eight-hour window of unlabeled covariates is available. Features will be evaluated on a chronological split. The identifier values are categorical and their numeric encodings have no meaning.
COLUMN_INFO
Use only these JSON object schemas (K is a list of 1-4 distinct column names; T is one column outside K):
{"op":"count","keys":K}: full-window number of rows with those keys.
{"op":"nunique","keys":K,"target":T}: full-window distinct target count within group.
{"op":"cumcount","keys":K}: number of preceding rows in group (zero based).
{"op":"lag","keys":K,"k":1,"dir":"prev"}: seconds to kth previous or next event in group; k in {1,2,3}, dir in {prev,next}; missing if no such event.
{"op":"roll","keys":K,"w":60}: prior event count in group during w seconds; w in {60,600,3600}.
Full-window counts and next lags are permitted under this batch setting. No ratios, nested expressions, extra fields, or duplicate features. Optimize utility and diversity. No operation quotas. Return only JSON {"features":[...]} with 30 feature objects, not strings or explanations.'''
INFO = {'blind':'Columns c0, c1, c2, c3, c4 are anonymous categorical identifiers; h is the hour index (0-7). Their real-world roles are unknown.', 'semantic':'Columns c0, c1, c2, c3, c4 are categorical identifiers for IP, app, device, OS, channel, respectively; h is the hour index (0-7).'}

def parse(raw):
    raw=raw.strip()
    if raw.startswith('```') and raw.endswith('```'):
        raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
    obj=json.loads(raw)
    if not isinstance(obj,dict) or set(obj)!={'features'} or not isinstance(obj['features'],list):
        raise ValueError('bad envelope')
    return obj['features']

# %%
@kbench.task(name='blind-census-pilot-v1')
def pilot(llm) -> float:
    rng=random.Random(4618)
    rows=[]
    path=Path('census_pilot.json')
    for rep in range(REPS):
        order=['blind','semantic']; rng.shuffle(order)
        for arm in order:
            prompt=PROMPT.replace('COLUMN_INFO',INFO[arm])
            row={'rep':rep,'arm':arm,'prompt':prompt}
            try:
                row['raw']=str(llm.prompt(prompt))
            except Exception as exc:
                row['api_error']=repr(exc)
            rows.append(row)
            path.write_text(json.dumps(rows,indent=2))
    # Hosted score is only a format check. True utility is scored offline.
    good=0
    for row in rows:
        try: good += len(parse(row['raw'])) == BUDGET
        except (ValueError,KeyError,TypeError,IndexError): pass
    return good/(REPS*2)

pilot.run(kbench.llm)
PY
  cat > "$base/analyze.py" <<'PY'
import csv, json, hashlib, itertools, math, random, re, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=Path(__file__).resolve().parent
OUT=ROOT/'results/census-pilot-v1'
K=tuple('c'+str(i) for i in range(5))+('h',)
B=30; REPS=3; MODELS=['gpt-6.2-astra','claude-sonnet-5-5-default']
def canon(s):return json.dumps(s,sort_keys=True,separators=(',',':'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def normalize(s):
    if not isinstance(s,dict):raise ValueError('not object')
    op=s.get('op'); fields={'count':set(),'cumcount':set(),'nunique':{'target'},'lag':{'k','dir'},'roll':{'w'}}
    if not isinstance(op,str) or op not in fields or set(s)!=fields[op]|{'op','keys'}:raise ValueError('bad fields')
    ks=s['keys']
    if not isinstance(ks,list) or not 1<=len(ks)<=4 or any(not isinstance(k,str) or k not in K for k in ks) or len(set(ks))!=len(ks):raise ValueError('bad keys')
    if op=='nunique' and (s['target'] not in K or s['target'] in ks):raise ValueError('bad target')
    if op=='lag' and (type(s['k'])!=int or s['k'] not in (1,2,3) or s['dir'] not in ('prev','next')):raise ValueError('bad lag')
    if op=='roll' and (type(s['w'])!=int or s['w'] not in (60,600,3600)):raise ValueError('bad roll')
    return {**s,'keys':sorted(ks)}
def universe():
    for n in range(1,5):
        for ks in itertools.combinations(K,n):
            base={'keys':list(ks)}
            for op in ('count','cumcount'):yield {**base,'op':op}
            for t in K:
                if t not in ks:yield {**base,'op':'nunique','target':t}
            for k,d in itertools.product((1,2,3),('prev','next')):yield {**base,'op':'lag','k':k,'dir':d}
            for w in (60,600,3600):yield {**base,'op':'roll','w':w}
def parse(raw):
    raw=raw.strip(); fenced=raw.startswith('```') and raw.endswith('```')
    if fenced:raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
    x=json.loads(raw)
    if not isinstance(x,dict) or set(x)!={'features'} or not isinstance(x['features'],list):raise ValueError('bad envelope')
    return x['features'],fenced

def shape(s):
    return (s['op'],len(s['keys']),'h' in s['keys'],s.get('target')=='h',s.get('k'),s.get('dir'),s.get('w'))
def remap(s,mp):
    z={**s,'keys':sorted(mp[k] for k in s['keys'])}
    if 'target' in s:z['target']=mp[s['target']]
    return canon(z)
def mean(xs):return st.mean(xs) if xs else None

def main():
    protocol=json.loads((BASE/'protocol.json').read_text())
    census=ROOT/'reference/census_proxy.csv'
    assert sha(census)==protocol['census_sha256'],'Census changed'
    assert sha(BASE/'task.py')==protocol['task_sha256'],'Prompt changed'
    assert sha(BASE/'analyze.py')==protocol['analyzer_sha256'],'Analysis changed'
    U={canon(normalize(s)):normalize(s) for s in universe()}; assert len(U)==796
    score={}
    with census.open() as f:
        for r in csv.DictReader(f):
            if r['group']!='nonratio':continue
            c=canon(normalize(json.loads(r['canon'])))
            assert c not in score
            score[c]=float(r['d_proxy'])
    assert set(score)==set(U) and all(math.isfinite(v) for v in score.values()),'Incomplete census'
    cutoff=sorted(score.values(),reverse=True)[math.ceil(.05*len(U))-1]
    elite={c for c,v in score.items() if v>=cutoff}
    byshape=defaultdict(list)
    for c,s in U.items():byshape[shape(s)].append(c)
    perms=[dict(zip(K,p+('h',))) for p in itertools.permutations(K[:-1])]
    rng=random.Random(804711)
    def metrics(slots):
        ids=[c for c in slots if c is not None]; vals=sorted((score[c] for c in ids),reverse=True)
        return {'hits':sum(c in elite for c in ids),'hit_rate_raw':sum(c in elite for c in ids)/B,'unique':len(ids),'mean_delta':mean(vals),'best_delta':max(vals) if vals else None,'top5_mean_delta':mean(vals[:5]) if len(vals)>=5 else None,'curves':{str(k):{'hits':sum(c in elite for c in slots[:k]),'best_delta':max((score[c] for c in slots[:k] if c is not None),default=None)} for k in (5,10,20,30)}}
    def random_summary(draws,actual):
        a=sorted(draws);return {'expected_hits':mean(a),'reference_95_interval':[a[int(.025*(len(a)-1))],a[int(.975*(len(a)-1))]],'fraction_at_least_observed':sum(v>=actual for v in a)/len(a)}
    found=defaultdict(list)
    for p in sorted((OUT/'downloads').rglob('census_pilot.json')):
        rel=p.relative_to(OUT/'downloads').parts
        if rel[0] in MODELS:found[rel[0]].append(p)
    runs=[]; missing=[]; slots_by={}
    for model in MODELS:
        paths=found[model]
        if len(paths)!=1:
            missing.append({'model':model,'reason':'expected exactly one downloaded run','files':[str(p) for p in paths]});continue
        rows=json.loads(paths[0].read_text())
        for rep,arm in itertools.product(range(REPS),('blind','semantic')):
            candidates=[r for r in rows if r.get('rep')==rep and r.get('arm')==arm]
            if len(candidates)!=1 or 'raw' not in candidates[0]:
                missing.append({'model':model,'rep':rep,'arm':arm,'reason':'missing or API failure'});continue
            r=candidates[0]; errors=Counter(); fenced=False
            try:items,fenced=parse(r['raw'])
            except (ValueError,TypeError,IndexError):items=[];errors['malformed_response']=1
            seen=set();slots=[]
            for s in items[:B]:
                try:
                    c=canon(normalize(s))
                    if c in seen:errors['duplicate']+=1;slots.append(None)
                    else:seen.add(c);slots.append(c)
                except (ValueError,TypeError,KeyError):errors['invalid']+=1;slots.append(None)
            slots += [None]*(B-len(slots)); m=metrics(slots)
            ids=[c for c in slots if c is not None];counts=Counter(shape(U[c]) for c in ids)
            uniform=[sum(c in elite for c in rng.sample(sorted(U),B)) for _ in range(2000)]
            matched=[sum(c in elite for sh,n in counts.items() for c in rng.sample(byshape[sh],n)) for _ in range(2000)]
            pv=[sum(remap(U[c],mp) in elite for c in ids) for mp in perms]
            m.update(model=model,rep=rep,arm=arm,returned=len(items),fenced=fenced,errors=dict(errors),extra=max(0,len(items)-B),missing_slots=max(0,B-len(items)),operations=dict(Counter(U[c]['op'] for c in ids)),uniform=random_summary(uniform,m['hits']),structure_matched=random_summary(matched,m['hits']),global_permutation=random_summary(pv,m['hits']))
            runs.append(m);slots_by[model,rep,arm]=slots
    pairs=[]
    for model,rep in itertools.product(MODELS,range(REPS)):
        rs={r['arm']:r for r in runs if r['model']==model and r['rep']==rep}
        if len(rs)==2:
            a,b=rs['blind'],rs['semantic'];pairs.append({'model':model,'rep':rep,'semantic_minus_blind_hits':b['hits']-a['hits'],'semantic_minus_blind_rate':b['hit_rate_raw']-a['hit_rate_raw'],'semantic_minus_blind_top5_mean_delta':b['top5_mean_delta']-a['top5_mean_delta'] if None not in (a['top5_mean_delta'],b['top5_mean_delta']) else None})
    summary={}
    for model in MODELS:
        for arm in ('blind','semantic'):
            rs=[r for r in runs if r['model']==model and r['arm']==arm]
            ids=[set(c for c in slots_by[model,r['rep'],arm] if c is not None) for r in rs]
            overlaps=[len(a&b)/len(a|b) for a,b in itertools.combinations(ids,2) if a|b]
            summary[f'{model}/{arm}']={'runs':len(rs),'mean_hits':mean([r['hits'] for r in rs]),'mean_unique':mean([r['unique'] for r in rs]),'mean_top5_delta':mean([r['top5_mean_delta'] for r in rs if r['top5_mean_delta'] is not None]),'mean_structure_matched_excess_hits':mean([r['hits']-r['structure_matched']['expected_hits'] for r in rs]),'mean_uniform_excess_hits':mean([r['hits']-r['uniform']['expected_hits'] for r in rs]),'mean_jaccard_between_runs':mean(overlaps),'unique_across_runs':len(set.union(*ids)) if ids else 0}
    # Same global permutation across ALL blind runs; preserves repeated proposals/dependence.
    blind=[s for (m,r,a),s in slots_by.items() if a=='blind']; blind_ids=[c for s in blind for c in s if c is not None]
    obs=sum(c in elite for c in blind_ids)
    global_blind=random_summary([sum(remap(U[c],mp) in elite for c in blind_ids) for mp in perms],obs) if blind else None
    report={'status':'complete' if not missing and len(runs)==len(MODELS)*REPS*2 else 'partial','universe':len(U),'elite_count':len(elite),'elite_cutoff':cutoff,'primary':'semantic minus blind top-5% hit rate per 30 raw slots; pilot descriptive','summary':summary,'paired_differences':pairs,'aggregate_blind_global_permutation':global_blind,'missing':missing,'runs':runs,'limitations':['DEV proxy single-feature score only; not stack AUC or independent-day validation','Three pairs/model, fixed models, one dataset; no confirmatory p-values','Permutation is a conditional reference for arbitrary anonymous identifier assignment; not proof of memorization or reasoning','Uniform control uses 30 distinct valid specs; structure-matched control conditions on valid unique proposals and preserves h roles','Jaccard measures repeated specification selection, not functional feature correlation','Hosted model defaults and actual inference cost not controlled']}
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('status','elite_count','summary','paired_differences','aggregate_blind_global_permutation','missing')},indent=2))
if __name__=='__main__':main()
PY
  cat > "$base/PROTOCOL.md" <<'EOF'
# Census pilot: information and identifier-assignment sensitivity

Primary descriptive contrast: semantic vs anonymous prompts, top-5% historical proxy-score hits per 30 raw proposal slots. Ties at cutoff included. Invalid/duplicate/missing output slots count as misses; API failures are missing runs, not zero scores. Extra output is truncated. Three paired repetitions per fixed model, randomized call order, no score feedback. Default provider reasoning settings. No hypothesis test or general model ranking from this pilot.

Controls: 2,000 uniform draws of 30 distinct features; 2,000 structure-matched draws at each run's valid unique budget, retaining operation, arity, lag direction/offset, window, hour key and hour target status; all 120 simultaneous permutations of five anonymous identifiers, with hour fixed. The global permutation is also applied jointly to all blind runs. Report reference ranges and tail fractions, not confidence intervals or evidence of contamination. No direct prompt token-renaming intervention: anonymous assignments are observationally indistinguishable when all five identifiers are unspecified; this tests sensitivity to mapping. Semantic arm is a positive-information control, not a blind test.

Secondary: discovery curves at 5/10/20/30 slots, top-five mean individual gain, and between-run Jaccard overlap. This is a batch-covariate, DEV-proxy experiment using the exhaustive historical non-ratio universe. No new ML training, no independent-day access, no leaderboard claim. Original 720 expanded-grammar proposals remain separate. The next confirmatory study must use independent tasks/days, more runs, and stack-level utility at matched budgets.
EOF
  python3 - "$base" <<'PY'
import hashlib,json,sys
from pathlib import Path
b=Path(sys.argv[1]); h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(b/'protocol.json').write_text(json.dumps({'census_sha256':h(Path('reference/census_proxy.csv')),'task_sha256':h(b/'task.py'),'analyzer_sha256':h(b/'analyze.py'),'budget':30,'reps':3,'models':['gpt-6.2-astra','claude-sonnet-5-5-default']},indent=2)+'\n')
PY
  python3 -m py_compile "$base/task.py" "$base/analyze.py"
  # Commit only this new experiment; leave existing confirmation jobs untouched.
  git add "$base/task.py" "$base/analyze.py" "$base/PROTOCOL.md" "$base/protocol.json"
  git commit --only -m 'Freeze census pilot: semantic information and identifier assignment' -- "$base/task.py" "$base/analyze.py" "$base/PROTOCOL.md" "$base/protocol.json"
  echo 'Prepared. Check AI quota in Kaggle UI, then run this script push.'
  ;;
push)
  test -f "$base/protocol.json"
  python3 - "$base" <<'PY'
import hashlib,json,sys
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
*) echo 'Usage: bash run_census_pilot.sh {setup|push|status|collect}' >&2;exit 2;;
esac
