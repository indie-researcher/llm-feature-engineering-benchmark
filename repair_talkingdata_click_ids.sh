#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
base=benchmarks/td-submission-v1
out=results/td-submission-v1
[[ -f "$base/integrity.json" ]] || { echo 'Missing frozen submission plan'; exit 1; }
git diff --cached --quiet || { echo 'Unstage unrelated files first'; exit 1; }
python3 - <<'PY'
import ast, hashlib, json, subprocess, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
b=Path('benchmarks/td-submission-v1'); m=b/'integrity.json'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads(m.read_text()); plan=json.loads((b/'plan.json').read_text()); kernel=json.loads((b/'kernel.json').read_text()); ph=sha(b/'plan.json')
assert kernel['plan_hash']==ph,'Plan mismatch'
for p,h in {**manifest,**plan['source_hashes']}.items():
    if sha(Path(p))!=h:raise SystemExit('Integrity mismatch: '+p)
worker=b/'worker.py'; payload=Path(kernel['path'])/'run.py'; verifier=b/'verify_outputs.py'
original=worker.read_text(); existing=payload.read_text(); original_verify=verifier.read_text()
assert existing.startswith(original+'\nCFG='),'Actual Kaggle worker differs from template'
assert json.loads((payload.parent/'kernel-metadata.json').read_text())['id']==kernel['id']
# Preserve frozen CFG and plan bytes; only change ID handling and output validation.
if 'TD_CLICK_ID_FIX_V3' not in original:
    start=original.index('def inspect_test('); end=original.index('\ndef feature(',start)
    code='''def sample_index(ids):
    order=np.argsort(ids,kind='stable'); ordered=ids[order]
    if len(ordered)>1 and np.any(ordered[1:]==ordered[:-1]):raise ValueError('Duplicate sample click_id')
    return ordered,order

def locate_ids(ids,ordered,order,seen):
    i=np.searchsorted(ordered,ids)
    if np.any(i>=len(ordered)) or not np.array_equal(ordered[i],ids):raise ValueError('Unknown test click_id')
    p=order[i]
    if len(np.unique(p))!=len(p) or np.any(seen[p]):raise ValueError('Duplicate test click_id')
    seen[p]=True
    return p

def inspect_test(test,sample,expected):
    if list(pd.read_csv(sample,nrows=0).columns)!=['click_id','is_attributed']:raise ValueError('Unexpected submission schema')
    ids=pd.read_csv(sample,usecols=['click_id'],dtype={'click_id':'uint32'}).click_id.to_numpy(copy=True)
    if len(ids)!=expected:raise ValueError(f'Sample row count {len(ids)} != {expected}')
    ordered,order=sample_index(ids);seen=np.zeros(len(ids),dtype=bool)
    hours=set();n=0;last=None
    for x in pd.read_csv(test,usecols=['click_id','click_time'],dtype={'click_id':'uint32'},chunksize=CHUNK):
        guard();locate_ids(x.click_id.to_numpy(),ordered,order,seen);t=seconds(x.click_time)
        if len(t)==0:continue
        if (last is not None and t[0]<last) or np.any(t[1:]<t[:-1]):raise ValueError('Test not in chronological order')
        last=t[-1];hours.update(map(int,np.unique(t//3600%24)));n+=len(x)
    if n!=expected or not seen.all():raise ValueError(f'Incomplete test ID coverage {n}/{expected}')
    return hours,n,ids

def id_sha(ids):return hashlib.sha256(ids.astype('<u4',copy=False).tobytes()).hexdigest()
'''
    s=original[:start]+code+original[end:]
    def rep(a,z):
        global s
        if s.count(a)!=1:raise SystemExit('Unexpected source: '+a[:120])
        s=s.replace(a,z,1)
    rep('hours,n=inspect_test(test,sample,expected);','hours,n,sample_ids=inspect_test(test,sample,expected);r[\'sample_id_sha256\']=id_sha(sample_ids);r[\'submission_order\']=\'sample template\';')
    rep("    for p in tmp.values():p.write_text('click_id,is_attributed\\n')", "    ordered,order=sample_index(sample_ids);seen=np.zeros(n,dtype=bool);pred_out={k:np.empty(n,dtype='float64') for k in files}")
    rep("        for name,p in [('baseline',p0),('selected',p1)]:\n            assert len(p)==len(click) and np.all(np.isfinite(p)) and np.all((p>=0)&(p<=1));pd.DataFrame({'click_id':click,'is_attributed':p}).to_csv(tmp[name],mode='a',header=False,index=False,float_format='%.10g')", "        positions=locate_ids(click,ordered,order,seen)\n        for name,p in [('baseline',p0),('selected',p1)]:\n            assert len(p)==len(click) and np.all(np.isfinite(p)) and np.all((p>=0)&(p<=1));pred_out[name][positions]=p")
    rep("    if count!=n:raise ValueError(f'Incomplete test predictions: {count}/{n}')\n    r['files']={}","    if count!=n or not seen.all():raise ValueError(f'Incomplete test predictions: {count}/{n}')\n    del ordered,order,seen,sh,supp;gc.collect()\n    for k,p in tmp.items():\n        for a in range(0,n,CHUNK):\n            guard();z=slice(a,min(a+CHUNK,n));pd.DataFrame({'click_id':sample_ids[z],'is_attributed':pred_out[k][z]}).to_csv(p,mode='w' if a==0 else 'a',header=a==0,index=False,float_format='%.10g')\n    del pred_out,sample_ids;gc.collect()\n    r['files']={}")
    rep("log('TD_FINAL_V1',CFG['plan_hash']);", "log('TD_CLICK_ID_FIX_V3',CFG['plan_hash']);")
    v=original_verify.replace('import csv, hashlib, json, math, sys','import csv, hashlib, json, math, sys, struct',1)
    old="            # Official click_ids checked against sample on the worker; also require full unique 0..N-1 order.\n            assert int(x[0])==count, f'Unexpected click_id at row {count}: {x[0]}'"
    assert v.count(old)==1
    v=v.replace(old,"            # Verify exact template order certified by remote preflight.\n            digest.update(struct.pack('<I',int(x[0])))")
    assert v.count('count=0')==1
    v=v.replace('count=0','count=0;digest=hashlib.sha256()',1)
    v=v.replace("        assert count==n,f'Row count {count} != {n}'","        assert count==n,f'Row count {count} != {n}'\n        assert r['submission_order']=='sample template' and digest.hexdigest()==r['sample_id_sha256'],'Submission IDs differ from official template order'",1)
else:
    s=original;v=original_verify
    assert 'sample_id_sha256' in v and 'digest.update' in v
new_payload=s+existing[len(original):]
for p,src in [(worker,s),(payload,new_payload),(verifier,v)]:compile(src,str(p),'exec')
# Verify the actual payload's helper functions without launching training.
tree=ast.parse(new_payload); cfg=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CFG' for t in n.targets) and isinstance(n.value,ast.Dict) and any(isinstance(k,ast.Constant) and k.value=='plan_hash' for k in n.value.keys));assert cfg['plan_hash']==ph
names={'sample_index','locate_ids','inspect_test','id_sha','seconds'}
ns=dict(np=np,pd=pd,hashlib=hashlib,CHUNK=2,guard=lambda:None)
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'<actual worker helpers>','exec'),ns)
with tempfile.TemporaryDirectory() as z:
    t=Path(z)/'test.csv';q=Path(z)/'sample.csv';ids=np.array([9,2,17,5],dtype='uint32');sample=np.array([17,5,9,2],dtype='uint32')
    def write(a,b):
        pd.DataFrame({'click_id':a,'click_time':['2017-11-10 04:00:00']*len(a)}).to_csv(t,index=False)
        pd.DataFrame({'click_id':b,'is_attributed':0.}).to_csv(q,index=False)
    write(ids,sample);h,n,a=ns['inspect_test'](t,q,4);assert h=={4} and n==4 and np.array_equal(a,sample)
    ordered,order=ns['sample_index'](a);seen=np.zeros(4,dtype=bool);out=np.empty(4);out[ns['locate_ids'](ids[:2],ordered,order,seen)]=[.1,.2];out[ns['locate_ids'](ids[2:],ordered,order,seen)]=[.3,.4];np.testing.assert_allclose(out,[.3,.4,.1,.2]);assert seen.all()
    for aa,bb in [([9,2,9,5],sample),([9,2,17,99],sample),(ids,[17,5,9,9]),([9,2,17],sample)]:
        write(aa,bb)
        try:ns['inspect_test'](t,q,4)
        except ValueError:pass
        else:raise AssertionError('Invalid IDs accepted')
print('PASS: actual worker accepts shuffled/noncontiguous IDs and rejects duplicates, missing and unknown IDs')
for p,src in [(worker,s),(payload,new_payload),(verifier,v)]:
    if p.read_text()!=src:p.write_text(src)
    manifest[str(p)]=sha(p)
m.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
assert sha(b/'plan.json')==ph
print('Unchanged plan:',ph,'; corrected payload SHA:',sha(payload))
PY
path=$(python3 -c 'import json;print(json.load(open("benchmarks/td-submission-v1/kernel.json"))["path"])')
git add -f -- "$base/worker.py" "$base/verify_outputs.py" "$base/integrity.json" "$path/run.py"
if ! git diff --cached --quiet; then git commit -m 'Correct TalkingData test IDs and validate sample-order output' -- "$base/worker.py" "$base/verify_outputs.py" "$base/integrity.json" "$path/run.py"; fi
[[ ${1:-} != --patch-only ]] || exit 0
id=$(python3 -c 'import json;print(json.load(open("benchmarks/td-submission-v1/kernel.json"))["id"])')
s=$(kaggle kernels status "$id" 2>&1 || true);printf '%s\n' "$s"
if ! grep -qiE 'KernelWorkerStatus\.(ERROR|FAILED|CANCELLED|CANCELED|CANCEL_ACKNOWLEDGED)' <<< "$s";then echo 'Not a confirmed failed worker; skipping push';exit 0;fi
# Directly push the verified payload; do not regenerate from the old script.
mkdir -p "$out"
kaggle kernels push -p "$path" 2>&1 | tee "$out/push-click-id-v3.log"
grep -qi 'successfully pushed' "$out/push-click-id-v3.log"
