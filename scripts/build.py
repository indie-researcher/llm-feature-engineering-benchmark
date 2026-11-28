import ast,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; p=ROOT/'data/manifest.json'; m=json.loads(p.read_text()); h=hashlib.sha256(p.read_bytes()).hexdigest()
source=(ROOT/'legacy/census_runner.py').read_text(); tree=ast.parse(source)
# Drop all top-level main entry points, preserve frozen evaluator source.
lines=source.splitlines(keepends=True)
for n in reversed(tree.body):
    if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test) and '__main__' in ast.unparse(n.test):
        del lines[n.lineno-1:n.end_lineno]
source=''.join(lines)
assert 'def census_main(' in source and 'class Lab:' in source
worker=(ROOT/'scripts/worker.py').read_text(); n=int(os.environ.get('WORKERS','4')); assert n in (2,4)
user=os.environ.get('KUSER') or json.loads((ROOT/'legacy/kernel-metadata.json').read_text())['id'].split('/')[0]
checks=list(m['cached'].values()); assert len(checks)>=2,'need cached controls for parity'; checks=[min(checks,key=lambda r:r['d_proxy']),max(checks,key=lambda r:r['d_proxy'])]
# Greedy balanced shards, heavier windows first.
def cost(j):
    s=j['spec'];return 2+(s.get('n',1)/12 if s['op']=='roll' else 1 if s['op'] in ('ratio','nunique') else 0)
shards=[[] for _ in range(n)];loads=[0.]*n
for j in sorted(m['jobs'],key=cost,reverse=True):
    i=min(range(n),key=lambda i:loads[i]);shards[i].append(j);loads[i]+=cost(j)
for i,jobs in enumerate(shards):
    slug=f'blind-discovery-{h[:8]}-{i+1}';d=ROOT/'kaggle'/slug;d.mkdir(parents=True,exist_ok=True)
    meta=json.loads((ROOT/'legacy/kernel-metadata.json').read_text());meta.update(id=f'{user}/{slug}',title=slug,enable_gpu=i>=2,code_file='run.py')
    # GPUs are optional capacity hosts; use the same CPU LightGBM fit on every worker.
    (d/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    text=source+'\n'+worker+'\nMANIFEST_HASH='+repr(h)+'\nCHECKS='+repr(checks)+'\nJOBS='+repr(jobs)+'\nif __name__=="__main__": run_worker()\n'
    compile(text,str(d/'run.py'),'exec');(d/'run.py').write_text(text)
    print(slug,len(jobs),'GPU host / CPU fit' if i>=2 else 'CPU host')
(ROOT/'data/kernels.json').write_text(json.dumps([f'blind-discovery-{h[:8]}-{i+1}' for i in range(n)],indent=2)+'\n')

