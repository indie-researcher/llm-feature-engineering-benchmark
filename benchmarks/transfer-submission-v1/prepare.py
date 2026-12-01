import json, hashlib, os, sys
from collections import Counter
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
COMPS={'avazu':'avazu-ctr-prediction','ieee':'ieee-fraud-detection','criteo':'criteo-display-ad-challenge'}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def fid(s):return hashlib.sha256(json.dumps(s,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:20]
def design(plan,report,job):
    d=report['jobs'][job];roles=d['data']['roles']; mapping={f'c{i}':v for i,v in enumerate(roles)}; specs={};groups={};source={}
    for kind in ('llm','random','heuristic','consensus'):
        arms=[a for a in d['selected'] if kind=='consensus' or (kind=='random' and '-null' in a) or a.endswith('-'+kind)];votes=Counter(i for a in arms for i in d['selected'][a]['L3']);ids=[]
        for i in sorted(votes,key=lambda i:(-votes[i],i)):
            s=plan['specs'][i];assert s['op'] in ('count','nunique');t=dict(op=s['op'],keys=sorted(mapping[k] for k in s['keys']))
            if s['op']=='nunique':t['target']=mapping[s['target']]
            j=fid(t);specs[j]=t;source.setdefault(j,{'research_id':i,'research_spec':s,'votes':{}})['votes'][kind]=votes[i];ids.append(j)
            if len(ids)>=8:break
        if ids:groups[kind]=ids
    assert len(groups)>=3 and specs
    return dict(roles=roles,specs=specs,groups=groups,provenance=source)
def main():
    p=ROOT/'benchmarks/saturation-v1/plan.json';r=ROOT/'results/saturation-v1/report.json';plan=read(p);report=read(r);assert report['status']=='complete' and report['plan_hash']==sha(p),'Saturation report/plan mismatch';assert all(report['jobs'][j]['status']=='complete' for j in COMPS)
    user=os.getenv('KUSER') or read(ROOT/'legacy/kernel-metadata.json')['id'].split('/')[0];gpu=int(os.getenv('GPU_HOSTS','2'));assert gpu in (0,1,2)
    common=dict(source_hashes={str(q.relative_to(ROOT)):sha(q) for q in (p,r)},worker_sha=sha(B/'worker.py'),seed=20261201,notes=['Exploratory engineering; no new confirmatory scientific evidence. Same frozen dataset-specific L3 selection votes, translated into fixed earlier-history count/nunique features (not original streaming semantics).','Conventional baseline includes raw fields, historical count and smoothed label rates; reference labels come only from earliest disjoint time block. Reference not used as model training rows.','Large datasets uniformly sampled for training; full official test predictions where verified. Holdout is evaluated after selection; no claim of leaderboard competitiveness until scored.','Criteo uses original row ordinal and checksum-verified test.txt; if absent/mismatched, validation only.'])
    configs={}
    for j in COMPS:
        cap=int(os.getenv('TRAIN_CAP','3000000')) if j!='ieee' else 590540
        cfg=dict(**common,**design(plan,report,j),job=j,comp=COMPS[j],train_cap=cap,search_cap=int(os.getenv('SEARCH_CAP','500000')),valid_cap=int(os.getenv('VALID_CAP','150000')),rounds=int(os.getenv('ROUNDS','450')),threads=int(os.getenv('THREADS','4')),threshold=.0001,criteo_train_sha=report['jobs']['criteo']['data']['source_train_sha256'])
        assert 100000<=cap<=6000000 and 10000<=cfg['search_cap']<=1000000 and 10000<=cfg['valid_cap']<=300000 and 50<=cfg['rounds']<=1000 and 1<=cfg['threads']<=16
        configs[j]=cfg
    testmirror=os.getenv('CRITEO_TEST_DATASET','').strip();mirror='mrkmakr/criteo-dataset';sources=list(dict.fromkeys([mirror]+([testmirror] if testmirror else [])));assert all('/' in x for x in sources)
    planout=dict(configs=configs,gpu_hosts=gpu,criteo_sources=sources);dump(B/'plan.json',planout);ph=sha(B/'plan.json');kernels={};paths=[B/'worker.py',B/'prepare.py',B/'verify.py',B/'PROTOCOL.md',B/'plan.json']
    for j,cfg in configs.items():
        slug=f'blind-transfer-{ph[:8]}-{j}';path=ROOT/'kaggle'/slug;path.mkdir(parents=True,exist_ok=False);rel=str(path.relative_to(ROOT));gpu_on=j in (['avazu','criteo'] if gpu==2 else ['criteo'] if gpu==1 else [])
        md=dict(id=f'{user}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=gpu_on,enable_tpu=False,enable_internet=False,dataset_sources=sources if j=='criteo' else [],competition_sources=[] if j=='criteo' else [COMPS[j]],kernel_sources=[])
        dump(path/'kernel-metadata.json',md);text=(B/'worker.py').read_text()+'\nCFG='+repr({**cfg,'plan_hash':ph})+'\nif __name__=="__main__":main()\n';compile(text,str(path/'run.py'),'exec');(path/'run.py').write_text(text);kernels[j]=dict(id=md['id'],path=rel,comp=COMPS[j]);paths.extend([path/'run.py',path/'kernel-metadata.json'])
    dump(B/'kernels.json',kernels);paths.append(B/'kernels.json');dump(B/'integrity.json',{str(q.relative_to(ROOT)):sha(q) for q in paths});print('Frozen',ph,'kernels',kernels)
if __name__=='__main__':main()

