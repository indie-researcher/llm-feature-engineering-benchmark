import ast, hashlib, json, os, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; BASE=Path(__file__).resolve().parent
PRE=ROOT/'benchmarks/night-replication-v1'; OLD=ROOT/'results/night-replication-v1/report.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def read(p):return json.loads(p.read_text())
def strip(src):
    lines=src.splitlines(keepends=True)
    for n in reversed(ast.parse(src).body):
        if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test) and '__main__' in ast.unparse(n.test):del lines[n.lineno-1:n.end_lineno]
    return ''.join(lines)
def main():
    old=read(PRE/'plan.json'); report=read(OLD);assert report['status']=='complete' and report['plan_hash']==sha(PRE/'plan.json')
    for p,h in read(PRE/'integrity.json').items():assert sha(ROOT/p)==h, f'Previous frozen file changed: {p}'
    hosts=int(os.environ.get('GPU_HOSTS','2'));assert hosts in (0,2)
    configs=[]
    for c in old['configs']:
        td=c['job'].startswith('td-'); groups=[]; arms=[];by={a['id']:a for a in c['arms']}
        for g in c['groups']:
            if td and not g['id'].startswith('H1-'):continue
            if not td and by[g['arms'][0]]['rep'] not in (0,3,6,9):continue
            aa=[by[i] for i in g['arms']];assert len({len(a['pool']) for a in aa})==1 and len(aa[0]['pool'])>=8
            arms+=aa;groups.append(g)
        assert len(groups)==(12 if td else 8)
        ids={i for a in arms for i in a['pool']};specs={i:c['specs'][i] for i in sorted(ids)}
        def valid(s):
            if s['op']=='ratio':return valid(s['num']) and valid(s['den'])
            return not(s['op']=='lag' and s['mode']=='next')
        assert all(valid(s) for s in specs.values())
        configs.append(dict(job=c['job'],day=c.get('day'),specs=specs,arms=arms,groups=groups,rounds=80))
    source=[PRE/'plan.json',PRE/'integrity.json',OLD,ROOT/'legacy/census_runner.py',ROOT/'scripts/worker.py',ROOT/'legacy/kernel-metadata.json']
    plan=dict(version=1,source_hashes={str(p.relative_to(ROOT)):sha(p) for p in source},configs=configs,primary='rich_conditional minus rich_top in LLM-minus-mean-matched-control AUC; Avazu fresh test dates 28-30 Oct',secondary=['rich-vs-weak same stack attenuation','conditional single-score loss','top1 vs top4 incremental contribution','strong top vs heuristic','held-out seed stability'],seeds=[8451,8452],caps=[180000,90000,150000],k=4,shortlist=8,gpu_hosts=hosts)
    dump(BASE/'plan.json',plan);h=sha(BASE/'plan.json');meta=read(source[-1]);user=os.environ.get('KUSER') or meta['id'].split('/')[0];assert user
    legacy=strip(source[3].read_text())+'\n'+strip(source[4].read_text());worker=(BASE/'worker_next.py').read_text()
    comps={'td-dev':'talkingdata-adtracking-fraud-detection','td-nov7':'talkingdata-adtracking-fraud-detection','avazu':'avazu-ctr-prediction','ieee':'ieee-fraud-detection'};ks=[]
    for j,c in enumerate(configs):
        job=c['job'];slug=f'blind-mechanism-{h[:8]}-{job}';rel=f'kaggle/{slug}';dst=ROOT/rel;dst.mkdir(parents=True,exist_ok=False)
        md={**meta,'id':f'{user}/{slug}','title':slug,'code_file':'run.py','language':'python','kernel_type':'script','is_private':True,'enable_gpu':bool(hosts and j>=2),'enable_tpu':False,'enable_internet':False,'competition_sources':[comps[job]],'dataset_sources':[],'kernel_sources':[]}
        dump(dst/'kernel-metadata.json',md);txt=(legacy+'\n' if job.startswith('td-') else '')+worker+'\nCFG='+repr({**c,'hash':h})+'\nif __name__=="__main__":main_next()\n';compile(txt,str(dst/'run.py'),'exec');(dst/'run.py').write_text(txt)
        ks.append(dict(job=job,slug=slug,id=md['id'],path=rel,gpu=md['enable_gpu']))
        print(job,len(c['groups']),'groups',len(c['arms']),'arms',len(c['specs']),'features; fit upper bound',2+2*len(c['specs'])+7*len(c['arms'])+2*(2+5*len(c['arms'])))
    dump(BASE/'kernels.json',ks)
    paths=[BASE/n for n in ('worker_next.py','prepare.py','analyze.py','README_update.py','PROTOCOL.md','plan.json','kernels.json')]+[ROOT/k['path']/n for k in ks for n in ('run.py','kernel-metadata.json')]
    dump(BASE/'integrity.json',{str(p.relative_to(ROOT)):sha(p) for p in paths});print('Frozen plan',h)
if __name__=='__main__':main()
