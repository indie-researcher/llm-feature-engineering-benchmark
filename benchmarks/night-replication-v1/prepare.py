import ast, hashlib, itertools, json, math, os, random, sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; BASE=Path(__file__).resolve().parent
K=('c0','c1','c2','c3','c4','h'); MODELS=('gpt-6.2-astra','claude-sonnet-5-5-default')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(s):return json.dumps(s,sort_keys=True,separators=(',',':'))
def fid(s):return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def dump(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def read(p):return json.loads(p.read_text())
def normalize(s):
    op=s['op']; assert op in ('count','nunique') and set(s)==({'op','keys','target'} if op=='nunique' else {'op','keys'})
    ks=s['keys']; assert 1<=len(ks)<=4 and len(set(ks))==len(ks) and set(ks)<=set(K)
    if op=='nunique':assert s['target'] in K and s['target'] not in ks
    return {**s,'keys':sorted(ks)}
def universe():
    for n in range(1,5):
        for keys in itertools.combinations(K,n):
            b={'keys':list(keys)}; yield normalize({**b,'op':'count'})
            for t in K:
                if t not in keys:yield normalize({**b,'op':'nunique','target':t})
def shape(s):return (s['op'],len(s['keys']),'h' in s['keys'],s.get('target')=='h')
def heuristic(s):
    ks=set(s['keys']); return {1:1,2:3,3:2,4:0}[len(ks)]+2-int('h' in ks)+3*('c0' in ks)+int('c1' in ks)+int('c4' in ks)+2*(s['op']=='nunique' and 'c0' in ks and s['target'] in ('c1','c4'))
def transfer_design(report):
    assert report['status']=='complete'; U={fid(s):s for s in universe()}; assert len(U)==236
    byshape=defaultdict(list)
    for i,s in sorted(U.items()):byshape[shape(s)].append(i)
    rng=random.Random(39124); arms=[]; groups=[]; selected_runs=[r for r in report['runs'] if r['arm']=='renamed_blind' and r['model'] in MODELS]
    assert len(selected_runs)==20 and {(r['model'],r['rep']) for r in selected_runs}==set(itertools.product(MODELS,range(10)))
    for j,r in enumerate(sorted(selected_runs,key=lambda x:(x['model'],x['rep']))):
        assert not r['errors'] and not r['missing_slots'] and r['unique']==30
        pool=sorted({fid(normalize(s)) for s in r['specs'] if s['op'] in ('count','nunique')}); assert len(pool)>=6 and set(pool)<=set(U)
        n=len(pool); counts=Counter(shape(U[i]) for i in pool); group=f'T{j+1:02d}'; a=[]
        def add(kind,ids):
            assert len(set(ids))==n; id=group+'-'+kind; a.append(id);arms.append(dict(id=id,group=group,kind=kind,pool=sorted(ids),model=r['model'],rep=r['rep']))
        add('llm',pool)
        for k in range(2):
            ids=[]
            for sh,c in sorted(counts.items()):ids.extend(rng.sample(byshape[sh],c))
            assert Counter(shape(U[i]) for i in ids)==counts;add(f'null{k}',ids)
        # Fixed semantic heuristic from the previous mapping protocol; no label-derived rankings.
        ids=sorted(U,key=lambda i:(-heuristic(U[i]),rng.random(),i))[:n];add('heuristic',ids)
        groups.append(dict(id=group,arms=a,budget=n))
    ids={i for a in arms for i in a['pool']}; return dict(arms=arms,groups=groups,specs={i:U[i] for i in sorted(ids)},k=6,universe=len(U))
def td_design(plan):
    by={a['id']:a for a in plan['arms']}; scores=plan['dev_scores']; specs=plan['specs']; arms=[]; groups=[]
    assert plan['stack_size']==10 and plan['train_seeds']==[0]
    for g in plan['groups']:
        if g['id'].startswith('H1-'):
            # Use first originally generated control, regardless of previous outcome. Pair re-evaluation.
            ids=[i for i in g['arms'] if i.endswith('-llm') or i.endswith('-null0')]; assert len(ids)==2
        elif g['id'].startswith('H2-'):ids=g['arms']
        else:raise ValueError(g['id'])
        groups.append(dict(id=g['id'],arms=ids))
        # For H1 use the same shortlisted count on both sides, preserving the original equal budgets.
        n=min(20,min(len(by[i]['candidates']) for i in ids)); assert n>=10
        for i in ids:
            a=by[i]; pool=sorted(a['candidates'],key=lambda i:(-scores[i],i))[:n]
            assert pool[:10]==a['selected'] and len(set(pool))==n
            arms.append(dict(id=i,group=g['id'],kind=a['kind'],pool=pool,top=a['selected']))
    assert len(arms)==32
    ids={i for a in arms for i in a['pool']}; assert all(not(specs[i]['op']=='lag' and specs[i]['mode']=='next') for i in ids)
    return dict(arms=arms,groups=groups,specs={i:specs[i] for i in sorted(ids)},scores={i:float(scores[i]) for i in sorted(ids)})
def strip_main(src):
    lines=src.splitlines(keepends=True)
    for n in reversed(ast.parse(src).body):
        if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test) and '__main__' in ast.unparse(n.test):del lines[n.lineno-1:n.end_lineno]
    return ''.join(lines)
def main():
    sources=['data/confirmation_plan.json','results/confirmation/report.json','results/census-mapping-v2/report.json','legacy/census_runner.py','legacy/kernel-metadata.json','scripts/worker.py']
    for name in sources:assert (ROOT/name).is_file(),f'Missing {name}; collect completed experiments first'
    t=read(ROOT/sources[0]); cr=read(ROOT/sources[1]); assert cr['plan_hash']==sha(ROOT/sources[0]) and cr['status']['full_done']==cr['status']['full_expected']==114
    td=td_design(t); tr=transfer_design(read(ROOT/sources[2])); hosts=int(os.environ.get('GPU_HOSTS','2'));assert hosts in (0,2)
    configs=[dict(job='td-dev',day='2017-11-09',**td),dict(job='td-nov7',day='2017-11-07',**td),dict(job='avazu',dataset='avazu',**tr),dict(job='ieee',dataset='ieee',**tr)]
    plan=dict(version=1,source_hashes={s:sha(ROOT/s) for s in sources},configs=configs,selection=dict(penalty=.5,td_shortlist=20,td_k=10,transfer_k=6,correlation_rows=20000),notes='TD both days seen, exploratory paired refits. Avazu/IEEE independent chronological validation and holdout; frozen transferred renamed-blind pools restricted to count/nunique; no new LLM calls. Full-day unlabeled sampled-batch aggregation, not online.',gpu_hosts=hosts)
    pp=BASE/'plan.json';dump(pp,plan); ph=sha(pp); meta=read(ROOT/sources[4]); user=os.environ.get('KUSER') or meta['id'].split('/')[0]; assert user
    src=strip_main((ROOT/sources[3]).read_text()); worker=strip_main((ROOT/sources[5]).read_text()); common=(BASE/'common.py').read_text();
    ks=[]; competitions={'td-dev':'talkingdata-adtracking-fraud-detection','td-nov7':'talkingdata-adtracking-fraud-detection','avazu':'avazu-ctr-prediction','ieee':'ieee-fraud-detection'}
    for j,c in enumerate(configs):
        job=c['job']; slug=f'blind-night-{ph[:8]}-{job}'; rel=f'kaggle/{slug}'; dest=ROOT/rel;dest.mkdir(parents=True,exist_ok=True)
        md={**meta,'id':f'{user}/{slug}','title':slug,'code_file':'run.py','language':'python','kernel_type':'script','is_private':True,'enable_gpu':bool(hosts and j>=2),'enable_tpu':False,'enable_internet':False,'competition_sources':[competitions[job]],'dataset_sources':[],'kernel_sources':[]}
        dump(dest/'kernel-metadata.json',md)
        text=(src+'\n'+worker+'\n' if job.startswith('td-') else '')+common+'\n'+(BASE/('td.py' if job.startswith('td-') else 'transfer.py')).read_text()+'\nCFG='+repr({**c,'plan_hash':ph})+'\nif __name__=="__main__": '+('td_main()' if job.startswith('td-') else 'transfer_main()')+'\n'
        compile(text,str(dest/'run.py'),'exec');(dest/'run.py').write_text(text)
        ks.append(dict(job=job,slug=slug,id=md['id'],path=rel,gpu=md['enable_gpu'],competition=competitions[job])); print(job,'features',len(c['specs']),'arms',len(c['arms']),'GPU host / CPU training' if md['enable_gpu'] else 'CPU host')
    dump(BASE/'kernels.json',ks)
    files=[BASE/n for n in ('prepare.py','common.py','td.py','transfer.py','analyze.py','PROTOCOL.md','plan.json','kernels.json')]+[ROOT/k['path']/n for k in ks for n in ('run.py','kernel-metadata.json')]
    dump(BASE/'integrity.json',{str(p.relative_to(ROOT)):sha(p) for p in files})
    print('Frozen plan',ph)
if __name__=='__main__':main()

