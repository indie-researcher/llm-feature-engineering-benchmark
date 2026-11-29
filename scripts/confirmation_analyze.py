import hashlib,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; p=ROOT/'data/confirmation_plan.json'; plan=json.loads(p.read_text()); h=hashlib.sha256(p.read_bytes()).hexdigest()
rows={}; errors=[]
for f in sorted((ROOT/'results/confirmation/workers').glob('*/confirmation.jsonl')):
    for line in f.read_text().splitlines():
        r=json.loads(line); assert r['hash']==h,'wrong frozen plan'; k=(r['day'],r['kind'],r['id'],r['seed'])
        if k in rows and abs(rows[k]['auc']-r['auc'])>1e-6: raise ValueError(f'Conflicting duplicate {k}')
        rows[k]=r
arms=plan['arms']; groups=plan['groups']; days=plan['days']; seeds=plan['train_seeds']; ids={i for a in arms for i in a['selected']}
expected={(d,'full_stack',a['id'],s) for d in days for a in arms for s in seeds}|{(d,'full_base','base',s) for d in days for s in seeds}
proxy_expected={('2017-11-07','proxy_single',i,0) for i in ids}|{('2017-11-07','proxy_base','base',0)}
missing=expected-set(rows); mp=proxy_expected-set(rows)
status=dict(full_done=len(expected)-len(missing),full_expected=len(expected),proxy_done=len(proxy_expected)-len(mp),proxy_expected=len(proxy_expected),missing_full=sorted(missing),missing_proxy=sorted(mp))
print(json.dumps({k:v for k,v in status.items() if not k.startswith('missing')},indent=2))
(ROOT/'results/confirmation/status.json').write_text(json.dumps(status,indent=2)+'\n')
if missing:raise SystemExit('Full stacks incomplete; no final comparison on selected subset.')

def mean(v):return st.mean(v)
def describe(v):return dict(mean=mean(v),median=st.median(v),min=min(v),max=max(v),wins=sum(x>0 for x in v),n=len(v))
byid={a['id']:a for a in arms}; report=dict(plan_hash=h,status=status,days={},dev_where_why=plan['dev_diagnostics'],notes=['DEV-selected fixed features, Nov7 unseen before this frozen run (assuming prior seal intact).','Within-day retraining with day-specific ID encoding; not cross-day transfer or leaderboard submission.','Full track retains historical negative subsampling; AUC differences are descriptive.','Only next lags excluded: numeric identifier rolls and full-day encoding remain; not an online deployment claim.','Run/control/model comparisons share features and data. No independent-replicate p-values.','Top10 stack selection uses individual proxy scores, not greedy conditional utility.','H2 four fixed balanced mixtures; secondary.'])
for d in days:
    s=seeds[0]; base=rows[d,'full_base','base',s]; vals={a['id']:rows[d,'full_stack',a['id'],s] for a in arms}; pairs=[]
    for g in groups:
        if not g['id'].startswith('H1'):continue
        l,*cs=g['arms']; la=vals[l]['auc']; ca=[vals[c]['auc'] for c in cs]; block=[]
        for k in range(12):
            v=[vals[c]['blocks'][k] for c in cs]; x=vals[l]['blocks'][k];block.append(x-mean(v) if x is not None and all(z is not None for z in v) else None)
        pairs.append(dict(group=g['id'],model=byid[l]['model'],run=byid[l]['run'],llm_auc=la,control_aucs=ca,llm_gain=la-base['auc'],control_gain=mean(ca)-base['auc'],advantage=la-mean(ca),block_advantages=block))
    w=[vals[a['id']]['auc'] for a in arms if a['kind']=='within']; x=[vals[a['id']]['auc'] for a in arms if a['kind']=='mixed']
    report['days'][d]=dict(baseline=base['auc'],eval_n=base['eval_n'],eval_pos=base['eval_pos'],H1_stack=describe([p['advantage'] for p in pairs]),llm_stack_gain=describe([p['llm_gain'] for p in pairs]),control_stack_gain=describe([p['control_gain'] for p in pairs]),pairs=pairs,H2_stack=dict(within=w,mixed=x,difference=mean(x)-mean(w)),stack_results=vals)
if not mp:
    fresh={i:rows['2017-11-07','proxy_single',i,0]['delta'] for i in ids}; dev=plan['dev_scores']; contrasts=[]
    for g in groups:
        if not g['id'].startswith('H1'):continue
        l,*cs=g['arms']
        def metric(a,score):return mean(score[i] for i in byid[a]['selected'])
        contrasts.append(dict(group=g['id'],dev=metric(l,dev)-mean(metric(c,dev) for c in cs),fresh=metric(l,fresh)-mean(metric(c,fresh) for c in cs)))
    from scipy.stats import spearmanr
    rho=float(spearmanr([dev[i] for i in sorted(ids)],[fresh[i] for i in sorted(ids)]).statistic)
    report['selected_single_replication']=dict(n=len(ids),spearman=rho if math.isfinite(rho) else None,dev_advantage=describe([r['dev'] for r in contrasts]),fresh_advantage=describe([r['fresh'] for r in contrasts]),pairs=contrasts,scores=fresh,scope='DEV-selected subset only; not an unbiased estimate of grammar-wide consensus or rarity.')
else:report['selected_single_replication']='Incomplete: no subset analysis.'
(ROOT/'results/confirmation/report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
for d,v in report['days'].items():print(d,json.dumps({k:v[k] for k in ('baseline','H1_stack','llm_stack_gain','control_stack_gain','H2_stack')},indent=2))
if mp:print('Full stack report ready; secondary individual replication incomplete.')
