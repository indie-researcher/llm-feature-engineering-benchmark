#!/usr/bin/env bash
set -euo pipefail
if [[ ${SAT_REPAIR_LIMITED:-0} != 1 ]]; then
  export SAT_REPAIR_LIMITED=1
  exec timeout --kill-after=10s 110m bash "$(realpath "$0")" "$@"
fi
cd "$(git rev-parse --show-toplevel)"
git diff --cached --quiet || { echo 'Unstage unrelated files first.' >&2; exit 1; }
git rev-parse --verify refs/tags/saturation-v1-freeze >/dev/null
python3 - <<'PY'
import ast, hashlib, json, os, tempfile, subprocess
from pathlib import Path
b=Path('benchmarks/saturation-v1'); m=b/'integrity.json'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads(m.read_text()); plan=json.loads((b/'plan.json').read_text()); ph=sha(b/'plan.json')
freeze='saturation-v1-freeze'
assert subprocess.check_output(['git','show',f'{freeze}:{b}/plan.json'])==(b/'plan.json').read_bytes(), 'Plan differs from freeze'
for p,h in {**manifest,**plan['source_hashes']}.items():
    if sha(Path(p))!=h: raise SystemExit('Integrity mismatch: '+p+'; do not launch')
jobs=json.loads((b/'kernels.json').read_text()); assert len(jobs)==4 and {k['job'] for k in jobs}=={'td','avazu','ieee','criteo'}
old="k=(kind,id);r=dict(hash=CFG['hash'],job=CFG['job'],kind=kind,id=id,**v)"
fixed="""k=(kind,id);identity=dict(hash=CFG['hash'],job=CFG['job'],kind=kind,id=id)
        for field,value in identity.items():
            if field in v and v[field]!=value:raise ValueError('Journal metadata conflict: '+field)
        r={**v,**identity}"""
main="    tests();j=Journal('/kaggle/working/saturation.jsonl');evaluate(load(),j,CFG['rounds'])"
marked="    print('SATURATION_JOURNAL_FIX_V2',CFG['job'],CFG['hash'],flush=True)\n"+main
paths=[b/'worker.py']+[Path(k['path'])/'run.py' for k in jobs]+[Path('run_saturation_night.sh')]
patched={}
for p in paths:
    s=p.read_text()
    if s.count(old)==1: s=s.replace(old,fixed)
    elif s.count(fixed)!=1: raise SystemExit('Unexpected journal source: '+str(p))
    if s.count(marked)==0:
        assert s.count(main)==1, 'Unexpected main: '+str(p)
        s=s.replace(main,marked)
    assert old not in s and s.count(fixed)==1 and s.count(marked)==1
    if p.suffix=='.py':compile(s,str(p),'exec')
    patched[p]=s
# Verify exact generated payload, not just the generator template.
worker=patched[paths[0]]
for k,p in zip(jobs,paths[1:5]):
    assert patched[p].startswith(worker+'\nCFG='), 'Generated worker differs from template: '+str(p)
    md=json.loads((p.parent/'kernel-metadata.json').read_text());assert md['id']==k['id'] and md['code_file']=='run.py'
    tree=ast.parse(patched[p]); cfg=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CFG' for t in n.targets)); assert cfg['job']==k['job'] and cfg['hash']==ph
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Journal')
    ns=dict(Path=Path,os=os,json=json,canon=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False),CFG=cfg)
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(p),'exec'),ns)
    with tempfile.TemporaryDirectory() as t:
        f=Path(t)/'journal.jsonl';j=ns['Journal'](f);r=j.put('data','split',job=k['job'],fold_n=[1,2,3]);assert r['hash']==ph and r['job']==k['job'];assert ns['Journal'](f).rows[('data','split')]==r
        try:j.put('data','bad',job='wrong-job')
        except ValueError:pass
        else:raise AssertionError('Conflicting identity accepted')
    print('PAYLOAD REGRESSION PASS:',k['job'],flush=True)
for p,s in patched.items():
    if p.read_text()!=s:p.write_text(s)
    if str(p) in manifest:manifest[str(p)]=sha(p)
m.write_text(json.dumps(manifest,indent=2)+'\n')
assert sha(b/'plan.json')==ph
print('Unchanged plan:',ph)
PY
bash -n run_saturation_night.sh
mapfile -t workers < <(python3 - <<'PY'
import json
from pathlib import Path
for k in json.load(open('benchmarks/saturation-v1/kernels.json')):print(Path(k['path'])/'run.py')
PY
)
paths=(run_saturation_night.sh benchmarks/saturation-v1/worker.py benchmarks/saturation-v1/integrity.json "${workers[@]}")
git add -f -- "${paths[@]}"
if ! git diff --cached --quiet;then git commit -m 'Verify patched saturation payloads and mark worker startup' -- "${paths[@]}";fi
if [[ ${1:-} == --patch-only ]];then exit 0;fi
mkdir -p results/saturation-v1/launch
failed=0
while IFS=$'\t' read -r job id path;do
  echo "=== $job ==="
  stat=$(timeout 90s kaggle kernels status "$id" 2>&1) || true
  echo "$stat"
  if grep -Eiq 'KernelWorkerStatus\.(ERROR|FAILED|CANCEL_ACKNOWLEDGED|CANCELLED)' <<<"$stat";then :
  elif [[ ${RETRY_MISSING:-0} == 1 ]] && grep -Eiq 'Cannot access kernel|not found' <<<"$stat";then :
  else echo 'Skip: not a confirmed failed worker.';continue;fi
  # Recheck the exact bytes that are about to be sent.
  python3 - "$path/run.py" <<'PY'
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);s=p.read_bytes();h=hashlib.sha256(s).hexdigest();assert h==json.load(open('benchmarks/saturation-v1/integrity.json'))[str(p)];assert b'SATURATION_JOURNAL_FIX_V2' in s;assert b"r=dict(hash=CFG['hash'],job=CFG['job'],kind=kind,id=id,**v)" not in s
print('Submitting verified payload:',p,h)
PY
  log="results/saturation-v1/launch/$job.repair-v2.log"
  if timeout 15m kaggle kernels push -p "$path" 2>&1 | tee "$log" && grep -qi 'successfully pushed' "$log";then echo "Submitted $job";else echo "Submission unconfirmed: $job" >&2;failed=1;fi
done < <(python3 - <<'PY'
import json
for k in json.load(open('benchmarks/saturation-v1/kernels.json')):print(k['job'],k['id'],k['path'],sep='\t')
PY
)
exit "$failed"
