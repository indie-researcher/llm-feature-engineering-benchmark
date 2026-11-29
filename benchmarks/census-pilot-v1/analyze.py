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
        for model in MODELS:
            if model in rel[:-1]:found[model].append(p)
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
