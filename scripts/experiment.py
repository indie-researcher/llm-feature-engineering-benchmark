"""Blind feature discovery: frozen proposal grammar and matched controls."""
import ast, csv, hashlib, itertools, json, random, re, sys
from pathlib import Path
from collections import Counter, defaultdict
ROOT=Path(__file__).resolve().parents[1]
KEYS=tuple('c'+str(i) for i in range(5))+('h',)
SEED=73141
REPS=3

def canon(s): return json.dumps(s,sort_keys=True,separators=(',',':'))
def fid(s): return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def dump(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def parse(text):
    # Canonical strings have semicolon-separated parameters for lag/roll.
    text=text.replace(';',',')
    text=re.sub(r'\b(prev|next|mean|sum|max|min|std)\b',r'"\1"',text)
    def rec(n,leaf=False):
        if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Name) or n.keywords: raise ValueError('bad call')
        op=n.func.id; a=n.args
        if op=='ratio' and not leaf:
            if len(a)!=2: raise ValueError('ratio arity')
            u,v=[rec(x,True) for x in a]
            if u==v: raise ValueError('identical ratio operands after count=cumcount')
            return dict(op=op,num=u,den=v)
        arity={'count':1,'cumcount':1,'nunique':2,'lag':4,'roll':4}
        if op not in arity or (leaf and op not in ('count','cumcount','nunique')) or len(a)!=arity[op]: raise ValueError('unsupported operation or arity')
        if not isinstance(a[0],ast.List) or not all(isinstance(x,ast.Name) for x in a[0].elts): raise ValueError('bad keys')
        ks=[x.id for x in a[0].elts]
        if not 1<=len(ks)<=6 or len(set(ks))!=len(ks) or not set(ks)<=set(KEYS): raise ValueError('bad key set')
        s=dict(op='cumcount' if op=='count' else op,keys=sorted(ks))
        if op in ('nunique','lag','roll'):
            if not isinstance(a[1],ast.Name) or a[1].id not in set(KEYS)-set(ks): raise ValueError('invalid target')
            s['target']=a[1].id
        if op in ('lag','roll'):
            k,d=map(ast.literal_eval,a[2:])
            if type(k)!=int or not 1<=k<=1000: raise ValueError('invalid offset/window')
            if d not in (('prev','next') if op=='lag' else ('mean','sum','max','min','std')): raise ValueError('invalid direction/stat')
            s.update(n=k,mode=d)
        return s
    return rec(ast.parse(text,mode='eval').body)

def future(s): return s['op']=='lag' and s['mode']=='next'
def numeric_id(s): return s['op']=='roll' and s['target']!='h'
def permute(s,rng):
    # One bijection per feature preserves key intersections, target types, ratio topology.
    ids=list(KEYS[:-1]); shuffled=ids[:]; rng.shuffle(shuffled); mp=dict(zip(ids,shuffled));mp['h']='h'
    def f(x):
        if x['op']=='ratio': return dict(op='ratio',num=f(x['num']),den=f(x['den']))
        y={**x,'keys':sorted(mp[k] for k in x['keys'])}
        if 'target' in x:y['target']=mp[x['target']]
        return y
    return f(s)

def prepare():
    raw=json.loads((ROOT/'data/proposals_720.json').read_text())['proposals']
    assert len(raw)==4 and all(len(v)==3 and all(len(r)==60 for r in v.values()) for v in raw.values())
    rng=random.Random(SEED); specs={}; rows=[]; controls=[]
    def add(s):
        i=fid(s); specs[i]=s; return i
    for model,runs in raw.items():
        for run,items in runs.items():
            seen=set()
            for x in items:
                row=dict(model=model,run=run,raw_id=x['id'],raw_spec=x['raw_spec'],canonical_spec=x['canonical_spec'],op=x['op'])
                try:
                    # Supplied canonical strings are used as-is; flat syntax interpretation is provisional.
                    if not x['valid']: raise ValueError('input flagged invalid')
                    s=parse(x['canonical_spec']); i=add(s)
                    row.update(id=i,future=future(s),numeric_id=numeric_id(s),duplicate=i in seen,valid=True)
                    seen.add(i)
                except (ValueError,SyntaxError,TypeError) as e: row.update(valid=False,error=str(e))
                rows.append(row)
            valid=[r for r in rows if r['model']==model and r['run']==run and r['valid'] and not r['duplicate']]
            for rep in range(REPS):
                used=set()
                for r in valid:
                    s=specs[r['id']]
                    # Uniform random column assignment conditional on structure, without duplicate controls where possible.
                    candidates={fid(t):t for t in (permute(s,rng) for _ in range(120))}
                    available=sorted(set(candidates)-used)
                    j=rng.choice(available) if available else rng.choice(sorted(candidates))
                    t=candidates[j]; add(t); used.add(j)
                    controls.append(dict(model=model,run=run,rep=rep,source=r['id'],id=j,future=future(t),numeric_id=numeric_id(t)))
    # Historical count is NOT prior count; only canonical cumcount on <=4 keys is reusable.
    cached={}
    with (ROOT/'reference/census_proxy.csv').open() as f:
        for r in csv.DictReader(f):
            s=json.loads(r['canon']); i=fid(s)
            if s['op']=='cumcount' and i in specs: cached[i]=dict(id=i,d_proxy=float(r['d_proxy']),finite_frac=float(r['finite_frac']),source='legacy_seed0',spec=s)
    jobs=[dict(id=i,spec=s) for i,s in sorted(specs.items()) if i not in cached]
    dump(ROOT/'data/manifest.json',dict(specs=specs,rows=rows,controls=controls,cached=cached,jobs=jobs,seed=SEED,reps=REPS))
    print(json.dumps(dict(raw=len(rows),invalid=sum(not r['valid'] for r in rows),duplicates=sum(r.get('duplicate',False) for r in rows),unique_llm=len({r['id'] for r in rows if r['valid']}),unique_total=len(specs),cached=len(cached),jobs=len(jobs),by_op=Counter(j['spec']['op'] for j in jobs)),indent=2))

if __name__=='__main__': prepare()

