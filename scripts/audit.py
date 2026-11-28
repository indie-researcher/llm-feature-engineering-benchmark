"""Score-blind audit against the historical batch grammar. Stdlib only."""
import ast,csv,json
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
KEYS={'c0','c1','c2','c3','c4','h'}
def canon(s): return json.dumps(s,sort_keys=True,separators=(',',':'))
def parse(s):
    def rec(n,leaf=False):
        if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Name) or n.keywords: raise ValueError('not a supported call')
        op=n.func.id; a=n.args
        if op=='ratio' and not leaf:
            if len(a)!=2: raise ValueError('ratio arity')
            u,v=(rec(x,True) for x in a)
            if u==v: raise ValueError('trivial ratio')
            return dict(op=op,num=u,den=v)
        if op not in {'count','cumcount','nunique'}: raise ValueError('unsupported operation')
        if len(a)!=(2 if op=='nunique' else 1) or not isinstance(a[0],ast.List): raise ValueError('invalid arguments')
        if not all(isinstance(x,ast.Name) for x in a[0].elts): raise ValueError('invalid key')
        ks=[x.id for x in a[0].elts]
        if not 1<=len(ks)<=4 or len(set(ks))!=len(ks) or not set(ks)<=KEYS: raise ValueError('invalid key set')
        out=dict(op=op,keys=sorted(ks))
        if op=='nunique':
            if not isinstance(a[1],ast.Name) or a[1].id not in KEYS-set(ks): raise ValueError('invalid target')
            out['target']=a[1].id
        return out
    return rec(ast.parse(s,mode='eval').body)
def main():
    raw=json.loads((ROOT/'data/proposals_720.json').read_text())['proposals']
    assert len(raw)==4 and all(len(runs)==3 and all(len(items)==60 for items in runs.values()) for runs in raw.values()),'Unexpected proposal dimensions'
    with (ROOT/'reference/census_proxy.csv').open() as f:
        cached={canon(json.loads(r['canon'])) for r in csv.DictReader(f)}
    out=[]; missing={}; groups=defaultdict(list); counts=defaultdict(Counter); uniques=defaultdict(set)
    for model,runs in raw.items():
        for run,items in runs.items():
            assert len({x['id'] for x in items})==len(items),'Repeated run-local IDs'
            for x in items:
                row={**x,'model':model,'run':run,'proposal_id':f'{model}/{run}/{x["id"]}','legacy_spec':None,'legacy_canon':None}
                op=x['op']
                if op=='lag': status='incompatible_lag_semantics'
                elif op=='roll': status='incompatible_roll_semantics'
                elif not x['valid']: status='invalid_input'
                else:
                    try:
                        spec=parse(x['canonical_spec'])
                        if spec['op']!=op: raise ValueError('op mismatch')
                        c=canon(spec); row.update(legacy_spec=spec,legacy_canon=c)
                        status='cache_hit' if c in cached else 'cache_miss'
                        if status=='cache_miss': missing[c]=spec
                        groups[c].append(row['proposal_id']); uniques[model].add(c)
                    except (ValueError,SyntaxError) as exc:
                        status='invalid_legacy_spec'; row['error']=str(exc)
                row['status']=status; out.append(row); counts[model][status]+=1
    # A nonratio cache miss is unexpected in the exhaustive legacy census.
    assert all(s['op']=='ratio' for s in missing.values()),'Unexpected nonratio miss: verify census completeness/semantics'
    def dump(name,obj): (ROOT/'results'/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    dump('proposal_audit.json',out); dump('missing_specs.json',[missing[c] for c in sorted(missing)])
    dump('unique_attribution.json',dict(groups))
    summary={'raw':len(out),'cache_size':len(cached),'status_counts':dict(Counter(r['status'] for r in out)),'unique_compatible':len(groups),'unique_cached':len(groups)-len(missing),'unique_missing':len(missing),'by_model':{m:{**c,'unique_compatible':len(uniques[m])} for m,c in counts.items()},'assumption':'Legacy batch semantics are provisional until checked against the exact original prompt. Lag/roll excluded without semantic reinterpretation.'}
    dump('audit_summary.json',summary); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
