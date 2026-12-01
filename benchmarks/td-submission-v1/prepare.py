import csv, json, hashlib, os, sys
from pathlib import Path
from collections import Counter, defaultdict
B=Path(__file__).resolve().parent; ROOT=B.parents[1]
KEYS=set(f'c{i}' for i in range(5)); COMP='talkingdata-adtracking-fraud-detection'
def canon(s):return json.dumps(s,sort_keys=True,separators=(',',':'),allow_nan=False)
def fid(s):return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def norm(s,grammar):
    op=s.get('op'); k=sorted(s.get('keys',[])); t=s.get('target')
    if not k or len(set(k))!=len(k) or not set(k)<=KEYS:return None
    if op=='count':return dict(op='batch_count' if grammar=='legacy' else 'prior_count_time',keys=k)
    if op=='cumcount':return dict(op='prior_count_row',keys=k)
    if op=='nunique' and t in KEYS-set(k):return dict(op={'legacy':'batch_unique','confirmation':'prior_unique_row','saturation':'prior_unique_time'}[grammar],keys=k,target=t)
    if op=='lag' and grammar=='legacy' and s.get('dir') in ('prev','next') and s.get('k') in (1,2,3):return dict(op='gap',keys=k,n=int(s['k']),mode=s['dir'])
    if op=='lag' and grammar=='confirmation' and t in KEYS-set(k) and s.get('mode')=='prev' and isinstance(s.get('n'),int) and 1<=s['n']<=1000:return dict(op='shift',keys=k,target=t,n=s['n'],mode='prev')
    return None

def design(census,confirm,conf_report,sat,sat_report,full_census=()):
    base=[]
    def add(op,keys,**kw):base.append(dict(op=op,keys=sorted(keys.split()),**kw))
    for k in ['c0','c1','c4','c0 c1','c0 c4','c0 c2','c0 c3','c1 c4','c1 c3','c0 c1 c3','c0 c1 c2 c3']:add('batch_count',k)
    for k,t in [('c0','c1'),('c0','c3'),('c0','c4'),('c0','c2'),('c1','c4'),('c0 c1','c4'),('c0 c2','c1')]:add('batch_unique',k,target=t)
    for k in ['c0','c0 c1','c0 c4','c1 c4']:add('prior_count_row',k)
    for k in ['c0','c0 c1','c0 c4','c0 c1 c2 c3','c0 c2','c0 c3']:
        for mode in ('prev','next'):add('gap',k,n=1,mode=mode)
    allspec={fid(s):s for s in base}; baseids=list(allspec); provenance=defaultdict(list); groups={}; rejected=Counter(); omitted=[]
    def group(name,ranked,grammar,cap=8):
        ids=[]
        for s,src,score in ranked:
            n=norm(s,grammar)
            if n is None:rejected[name]+=1;continue
            i=fid(n)
            if i in baseids or i in ids:continue
            allspec[i]=n;ids.append(i);provenance[i].append(dict(group=name,source=src,source_spec=s,source_score=score))
            if len(ids)>=cap:break
        if not ids:omitted.append(name);return
        groups[name]=ids
    needle={'op':'lag','keys':['c0','c1','c3'],'k':1,'dir':'next'}
    rows=[(json.loads(r['canon']),'census_proxy',float(r['d_proxy'])) for r in census]
    rows.sort(key=lambda x:-x[2]);needle_row=next((x for x in rows if x[0]==needle),None)
    if needle_row is None:raise ValueError('Expected historical needle absent from census')
    full=sorted([(json.loads(r['spec']),'census_full_single',float(r['d_full_single'])) for r in full_census],key=lambda x:-x[2])
    needle_full=next((x for x in full if x[0]==needle),needle_row)
    group('census',[needle_full]+full+rows,'legacy')
    scores=conf_report['selected_single_replication']['scores'];dev=confirm['dev_scores']; specs=confirm['specs']
    for name,kinds in [('llm',{'llm'}),('mixed',{'mixed'}),('matched_random',{'control'})]:
        ids={i for a in confirm['arms'] if a['kind'] in kinds for i in a['selected']}
        ranked=sorted(ids,key=lambda i:(i not in scores,-scores.get(i,dev[i]),-dev[i],i))
        group(name,[(specs[i],'confirmation Nov7 selected-single proxy' if i in scores else 'confirmation DEV proxy fallback',scores.get(i,dev[i])) for i in ranked],'confirmation')
    # Preserve the strongest previously evaluated complete stacks, rather than only
    # re-ranking individual features. Both days have already been inspected.
    days=conf_report['days'];arms=[a for a in confirm['arms'] if all(a['id'] in v['stack_results'] for v in days.values())]
    def stack_score(a):return sum(float(v['stack_results'][a['id']]['delta']) for v in days.values())/len(days)
    ranked=sorted(arms,key=lambda a:(-stack_score(a),a['id']))
    group('replicated_stack',[(specs[i],f'confirmation mean two-day stack gain: {a["id"]}',stack_score(a)) for a in ranked for i in a['selected']],'confirmation',cap=10)
    # Votes from the validation-ranked L3 selections; all proposal sources included.
    td=sat_report['jobs']['td']; votes=Counter(i for a,v in td['selected'].items() for i in v['L3']);
    ranked=sorted(votes,key=lambda i:(-votes[i],i))
    group('rich_consensus',[(sat['specs'][i],'saturation TD L3 selection frequency',votes[i]) for i in ranked],'saturation')
    return dict(base=baseids,specs=allspec,groups=groups,provenance=dict(provenance),unsupported_skipped=dict(rejected),omitted_groups=omitted)

def confirmation_complete(report):
    status=report.get('status')
    if not isinstance(status,dict):return False
    return all(isinstance(status.get(k+'_expected'),int) and status[k+'_expected']>0 and status.get(k+'_done')==status[k+'_expected'] and status.get('missing_'+k)==[] for k in ('full','proxy')) and isinstance(report.get('selected_single_replication'),dict) and bool(report['selected_single_replication'].get('scores'))

def main():
    if (B/'plan.json').exists():raise SystemExit('Plan already exists; use status, collect or retry. New settings require a separate version.')
    paths=['reference/census_proxy.csv','data/confirmation_plan.json','results/confirmation/report.json','benchmarks/saturation-v1/plan.json','results/saturation-v1/report.json','legacy/kernel-metadata.json','reference/census_top_full.csv']
    files=[ROOT/p for p in paths]
    for p in files:
        if not p.is_file():raise SystemExit('Missing prior artifact: '+str(p))
    c,cr,s,sr,old=map(read,files[1:6])
    if not confirmation_complete(cr):raise SystemExit('Confirmation incomplete: '+str(cr.get('status')))
    if sr.get('status')!='complete' or not all(sr.get('jobs',{}).get(k,{}).get('status')=='complete' for k in ('td','avazu','ieee','criteo')):raise SystemExit('Saturation incomplete: '+str(sr.get('status')))
    for plan,report in ((files[1],cr),(files[3],sr)):
        if report.get('plan_hash')!=sha(plan):raise SystemExit('Plan/report hash mismatch: '+str(plan))
    with files[0].open() as f,files[6].open() as ff:d=design(list(csv.DictReader(f)),c,cr,s,sr,list(csv.DictReader(ff)))
    assert d['groups'].get('census') and len(d['groups'])>=2, 'Too few transferable candidate groups'
    if d['omitted_groups']:print('Omitted groups (no supported nonbaseline candidates):',d['omitted_groups'])
    rate=float(os.getenv('NEG_RATE','.10'));rounds=int(os.getenv('ROUNDS','450'));threads=int(os.getenv('THREADS','4')); assert .01<=rate<=.35 and 50<=rounds<=1500 and 1<=threads<=16
    d.update(version=1,negative_rate=rate,rounds=rounds,threads=threads,seed=20261201,source_hashes={p:sha(f) for p,f in zip(paths,files)},worker_sha=sha(B/'worker.py'),prepare_sha=sha(B/'prepare.py'),validation_threshold=.0002,comp=COMP,train_days=['2017-11-07','2017-11-08','2017-11-09'],notes=['Exploratory engineering on previously inspected dates; not a new scientific confirmation.','All engineered features reset each UTC hour and are computed before negative sampling. Batch counts and future gaps use unlabeled rows in that hour, not a causal deployment claim. Test supplement is used if available, with multiset key matching and duplicate averaging.','Historical source scores rank candidates, not marginal gains under this baseline. Numeric rolling IDs, ratios and h-based features excluded.','No pretrained baseline checkpoint assumed. Conventional baseline newly fitted.'])
    dump(B/'plan.json',d);ph=sha(B/'plan.json');user=os.getenv('KUSER') or old['id'].split('/')[0];slug='blind-td-submission-'+ph[:10];rel='kaggle/'+slug;dst=ROOT/rel;dst.mkdir(parents=True,exist_ok=False)
    md=dict(id=f'{user}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=False,dataset_sources=[],competition_sources=[COMP],kernel_sources=[])
    dump(dst/'kernel-metadata.json',md);source=(B/'worker.py').read_text()+'\nCFG='+repr({**d,'plan_hash':ph})+'\nif __name__=="__main__":main()\n';compile(source,str(dst/'run.py'),'exec');(dst/'run.py').write_text(source)
    dump(B/'kernel.json',dict(id=md['id'],path=rel,plan_hash=ph));paths2=[B/x for x in ['worker.py','prepare.py','verify_outputs.py','plan.json','kernel.json']]+[dst/x for x in ['run.py','kernel-metadata.json']];dump(B/'integrity.json',{str(p.relative_to(ROOT)):sha(p) for p in paths2});print('Baseline:',len(d['base']),'engineered features; candidate groups:',{k:len(v) for k,v in d['groups'].items()},'total engineered:',len(d['specs']),'kernel:',md['id'])
if __name__=='__main__':main()
