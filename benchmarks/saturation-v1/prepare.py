import json, hashlib, itertools, random, os
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; B=Path(__file__).resolve().parent
KEYS=[f'c{i}' for i in range(5)]
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def fid(s):return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def shape(s):return s['op'],len(s['keys'])
def design(report):
    common=[dict(op='count',keys=k) for k in [['c0'],['c0','c1'],['c0','c4'],['c1','c4']]]+[dict(op='nunique',keys=['c0'],target='c1')]
    u={}
    for n in range(1,5):
        for k in itertools.combinations(KEYS,n):
            for s in [dict(op='count',keys=list(k))]+[dict(op='nunique',keys=list(k),target=t) for t in KEYS if t not in k]:u[fid(s)]=s
    for s in common:del u[fid(s)]
    by=defaultdict(list)
    for i,s in sorted(u.items()):by[shape(s)].append(i)
    rng=random.Random(9317); groups=[];arms=[]
    runs=sorted([r for r in report['runs'] if r['arm']=='renamed_blind' and r['rep'] in (0,3,6,9)],key=lambda r:(r['model'],r['rep']))
    assert len(runs)==8 and len({(r['model'],r['rep']) for r in runs})==8
    for n,r in enumerate(runs):
        assert r['unique']==30 and not r['errors'] and not r['missing_slots']
        pool=[]
        for s in r['specs']:
            if s['op'] not in ('count','nunique'):continue
            s={**s,'keys':sorted(s['keys'])};i=fid(s)
            if i in u and i not in pool:pool.append(i)
        assert len(pool)>=10, (r['model'],r['rep'],len(pool));pool=pool[:10]; counts=Counter(shape(u[i]) for i in pool)
        group=f'G{n+1:02d}'; armids=[]
        def add(kind,ids):
            assert len(ids)==len(set(ids))==10 and Counter(shape(u[i]) for i in ids)==counts
            aid=group+'-'+kind;arms.append(dict(id=aid,group=group,kind=kind,pool=ids,model=r['model'],rep=r['rep']));armids.append(aid)
        add('llm',pool)
        for j in range(2):add(f'null{j}',[i for sh,c in sorted(counts.items()) for i in rng.sample(by[sh],c)])
        def score(i):
            s=u[i];k=s['keys'];return 3*('c0'in k)+2*('c1'in k)+('c4'in k)+2*(s.get('target') in ('c1','c4'))
        add('heuristic',[i for sh,c in sorted(counts.items()) for i in sorted(by[sh],key=lambda i:(-score(i),i))[:c]])
        groups.append(dict(id=group,arms=armids,shape={str(k):v for k,v in counts.items()},model=r['model'],rep=r['rep']))
    ids={i for a in arms for i in a['pool']};return dict(base_specs=common,specs={i:u[i] for i in sorted(ids)},groups=groups,arms=arms,universe=len(u),budget=10,k=3)
def main():
    prev=ROOT/'benchmarks/mechanism-v1'; report=ROOT/'results/mechanism-v1/report.json'; mapping=ROOT/'results/census-mapping-v2/report.json'; mp=ROOT/'benchmarks/census-mapping-v2/protocol.json'; meta=ROOT/'legacy/kernel-metadata.json'
    prior=read(report);assert prior['status']=='complete' and prior['plan_hash']==sha(prev/'plan.json')
    for p,h in read(prev/'integrity.json').items():assert sha(ROOT/p)==h,'Previous frozen file changed: '+p
    pr=read(mp)
    for p,h in [('reference/census_proxy.csv',pr['census_sha256']),('benchmarks/census-mapping-v2/task.py',pr['task_sha256']),('benchmarks/census-mapping-v2/analyze.py',pr['analyzer_sha256'])]:assert sha(ROOT/p)==h,'Mapping protocol mismatch: '+p
    r=read(mapping);assert r['status']=='complete';d=design(r)
    jobs={'td':'talkingdata-adtracking-fraud-detection','avazu':'avazu-ctr-prediction','ieee':'ieee-fraud-detection','criteo':'criteo-display-ad-challenge'}; hosts=int(os.environ.get('GPU_HOSTS','2'));assert hosts in (0,2)
    sources=[prev/'plan.json',prev/'integrity.json',report,mapping,mp,meta];audit={k:dict(previous_seed_means_identical=len({canon(vv) for vv in v['seed_means'].values()})==1,weak_single_advantage=v['single_diagnostics']['weak_single_advantage']['mean'],rich_single_advantage=v['single_diagnostics']['rich_single_advantage']['mean']) for k,v in prior['jobs'].items()}
    plan=dict(version=1,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in sources},**d,jobs=jobs,gpu_hosts=hosts,rounds=80,seeds=[9317,9329],caps=[100000,50000,90000],prior_audit=audit,primary='L3-L0 change in LLM-minus-matched-random mean held-out single AUC (L0-selected top3, fixed across levels)',practical_threshold_auc=.0002,protocol_sha=sha(B/'PROTOCOL.md'))
    dump(B/'plan.json',plan);ph=sha(B/'plan.json');ks=[];old=read(meta);user=os.environ.get('KUSER') or old['id'].split('/')[0]
    worker=(B/'worker.py').read_text()
    for j,(job,comp) in enumerate(jobs.items()):
        slug=f'blind-saturation-{ph[:8]}-{job}';rel=f'kaggle/{slug}';dst=ROOT/rel;dst.mkdir(parents=True,exist_ok=False)
        md={**old,'id':f'{user}/{slug}','title':slug,'code_file':'run.py','language':'python','kernel_type':'script','is_private':True,'enable_gpu':bool(hosts and j>=2),'enable_tpu':False,'enable_internet':False,'competition_sources':[comp],'dataset_sources':[],'kernel_sources':[]}
        dump(dst/'kernel-metadata.json',md);src=worker+'\nCFG='+repr({**d,'job':job,'hash':ph,'rounds':plan['rounds']})+'\nif __name__=="__main__":main()\n';compile(src,str(dst/'run.py'),'exec');(dst/'run.py').write_text(src);ks.append(dict(job=job,slug=slug,id=md['id'],path=rel,gpu=md['enable_gpu']))
    dump(B/'kernels.json',ks); paths=[B/x for x in ('worker.py','prepare.py','analyze.py','README_update.py','PROTOCOL.md','plan.json','kernels.json')]+[ROOT/k['path']/n for k in ks for n in ('run.py','kernel-metadata.json')];dump(B/'integrity.json',{str(p.relative_to(ROOT)):sha(p) for p in paths});print('Frozen',ph,'candidates',len(d['specs']),'groups',len(d['groups']),'arms',len(d['arms']))
if __name__=='__main__':main()
