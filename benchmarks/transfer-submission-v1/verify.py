import csv, hashlib, json, math, sys
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def verify(job,out):
    r=json.loads((out/'submission_report.json').read_text());assert r['job']==job and r['plan_hash']==sha(B/'plan.json') and r['selection_sealed'];assert r['status'] in ('complete','validation_only');assert 'holdout' in r['results']['baseline'] and 'holdout' in r['results'][r['selected']]
    if r['status']=='validation_only':assert job=='criteo' and not r['source']['test_verified'];print(job,'validation only; no competition submission');return r
    assert r['source']['test_verified'];expected={'avazu':(4577464,['id','click']),'ieee':(506691,['TransactionID','isFraud']),'criteo':(6042135,['Id','Predicted'])}[job]
    for arm in ('baseline','selected'):
        m=r['files'][arm];p=out/f'submission_{arm}.csv';assert m['name']==p.name and m['rows']==expected[0] and m['header']==expected[1] and sha(p)==m['sha256'];n=0
        with p.open(newline='') as f:
            rd=csv.reader(f);assert next(rd)==expected[1]
            for row in rd:
                assert len(row)==2 and row[0] and math.isfinite(float(row[1])) and 0<=float(row[1])<=1
                if job=='criteo':assert int(row[0])==60000000+n
                n+=1
        assert n==expected[0]
    print(job,'CSV checks OK; selected:',r['selected']);return r
if __name__=='__main__':verify(sys.argv[1],Path(sys.argv[2]))

