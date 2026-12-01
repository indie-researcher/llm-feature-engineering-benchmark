import csv, hashlib, json, math, sys, struct
from itertools import zip_longest
from pathlib import Path
ROOT=Path.cwd();B=ROOT/'benchmarks/td-submission-v1';OUT=ROOT/'results/td-submission-v1';K=json.loads((B/'kernel.json').read_text());R=OUT/'submission_report.json';N=18790469

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def validate(n=N):
    r=json.loads(R.read_text());assert r['status']=='complete' and r['plan_hash']==K['plan_hash'] and r['test_rows']==n,'Incomplete or wrong-run report'
    assert r['selection']['locked_before_holdout'] and set(r['files'])=={'baseline','selected'}
    fs=[]
    for key,name in [('baseline','submission_baseline.csv'),('selected','submission.csv')]:
        d=r['files'][key];p=OUT/name;assert d['name']==name and d['rows']==n and p.stat().st_size==d['bytes'] and sha(p)==d['sha256'],'Output hash/size mismatch: '+name;fs.append(p)
    # Full streamed schema, row count, row alignment and probability check.
    with fs[0].open(newline='') as a,fs[1].open(newline='') as b:
        aa,bb=csv.reader(a),csv.reader(b);assert next(aa)==next(bb)==['click_id','is_attributed'];count=0;digest=hashlib.sha256()
        for x,y in zip_longest(aa,bb):
            assert x is not None and y is not None and len(x)==len(y)==2 and x[0]==y[0],'CSV mismatch'
            # Verify exact template order certified by remote preflight.
            digest.update(struct.pack('<I',int(x[0])))
            for z in (x,y):
                p=float(z[1]);assert math.isfinite(p) and 0<=p<=1
            count+=1
        assert count==n,f'Row count {count} != {n}'
        assert r['submission_order']=='sample template' and digest.hexdigest()==r['sample_id_sha256'],'Submission IDs differ from official template order'
    print('VALIDATED',count,'rows in each submission');return r
if __name__=='__main__':
    r=validate();print('Validation AUC:')
    for k,v in sorted(r['validation'].items(),key=lambda kv:-kv[1]['auc']):print(f"  {k:20s} {v['auc']:.8f}  delta={r['validation_deltas'][k]:+.8f}")
    print('Selection:',r['selection']);print('Nov9 exploratory holdout:',r['holdout']);print('Test context:',r['test_context']);print('Files:',r['files'])
