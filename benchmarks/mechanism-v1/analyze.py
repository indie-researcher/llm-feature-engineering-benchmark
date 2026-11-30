import hashlib,json,statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; BASE=Path(__file__).resolve().parent; OUT=ROOT/'results/mechanism-v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x):return st.mean(x)
def desc(x):return dict(n=len(x),mean=mean(x),median=st.median(x),min=min(x),max=max(x),wins=sum(v>0 for v in x)) if x else None
RULES=['weak_top','rich_weak_top','rich_top','rich_conditional','rich_anchor']; SEEDS=[8451,8452]
def main():
    plan=read(BASE/'plan.json');ph=sha(BASE/'plan.json');out=dict(status='complete',plan_hash=ph,jobs={},notes=['Avazu dates 28-30 were not evaluated in the prior replication. TD and IEEE are exploratory reuse of inspected data.','Effects are descriptive, shared candidate pools and seeds are dependent. Temporal-block AUC contrasts are not a confidence interval for overall AUC.','Conditional selection uses seven extra pair fits per arm at fixed shortlist size eight; comparison with top selection is not equal-compute. LLM and matched random arms use equal candidate and conditional budgets.','Strong baseline is fuller raw schema plus fixed common counts, not a leaderboard baseline. Transfer uses sampled full-day unlabeled counts; no online claim.'])
    for c,k in zip(plan['configs'],read(BASE/'kernels.json')):
        p=OUT/'workers'/k['slug']/'mechanism.jsonl';rows={}
        if p.exists():
            for line in p.read_text().splitlines():
                r=json.loads(line);assert r['hash']==ph and r['job']==c['job'];key=(r['kind'],r['id']);assert key not in rows or rows[key]==r;rows[key]=r
        ids=[a['id'] for a in c['arms']]; exp={('selection',i) for i in ids}|{('single',i) for i in c['specs']}|{('stack',f'{i}/{r}/{s}') for i in ids for r in RULES for s in SEEDS}|{('baseline',f'{m}/{s}') for m in ['weak','rich'] for s in SEEDS}|{('sealed','all'),('data','split'),('complete','done')}
        missing=sorted(exp-set(rows));e=dict(status='partial' if missing else 'complete',done=len(exp)-len(missing),expected=len(exp),missing=missing);out['jobs'][c['job']]=e
        if missing:out['status']='partial';continue
        selected={i:rows['selection',i]['chosen'] for i in ids};assert hashlib.sha256(json.dumps(selected,sort_keys=True,separators=(',',':')).encode()).hexdigest()==rows['sealed','all']['digest']
        def stack(i,r,s):return rows['stack',f'{i}/{r}/{s}']
        def av(i,r,s,b=None):
            z=stack(i,r,s);return z['auc'] if b is None else z['blocks'].get(b)
        def contrast(g,s,b=None):
            l=next(i for i in g['arms'] if i.endswith('-llm'));null=[i for i in g['arms'] if '-null' in i];heu=[i for i in g['arms'] if i.endswith('-heuristic')];assert null
            if any(av(i,r,s,b) is None for i in [l]+null+heu for r in RULES):return None
            adv={r:av(l,r,s,b)-mean([av(i,r,s,b) for i in null]) for r in RULES}
            a={**adv,'conditional_did':adv['rich_conditional']-adv['rich_top'],'saturation_did':adv['rich_weak_top']-adv['weak_top'],'llm_conditional_gain':av(l,'rich_conditional',s,b)-av(l,'rich_top',s,b),'random_conditional_gain':mean([av(i,'rich_conditional',s,b)-av(i,'rich_top',s,b) for i in null]),'llm_top4_minus_anchor':av(l,'rich_top',s,b)-av(l,'rich_anchor',s,b),'random_top4_minus_anchor':mean([av(i,'rich_top',s,b)-av(i,'rich_anchor',s,b) for i in null]),'llm_conditional_top4_minus_anchor':av(l,'rich_conditional',s,b)-av(l,'rich_anchor',s,b)}
            if heu:a['rich_top_vs_heuristic']=av(l,'rich_top',s,b)-mean([av(i,'rich_top',s,b) for i in heu]);a['rich_conditional_vs_heuristic']=av(l,'rich_conditional',s,b)-mean([av(i,'rich_conditional',s,b) for i in heu])
            return a
        pairs=[];seed_rows={str(s):[] for s in SEEDS};diagnostics=[]
        for g in c['groups']:
            v=[contrast(g,s) for s in SEEDS];a={f:mean([z[f] for z in v]) for f in v[0]};pairs.append(dict(group=g['id'],**a))
            for s,z in zip(SEEDS,v):seed_rows[str(s)].append(z)
            l=next(i for i in g['arms'] if i.endswith('-llm'));null=[i for i in g['arms'] if '-null' in i]
            def top4(i,mode):return mean(sorted(rows['selection',i]['single_'+mode].values(),reverse=True)[:4])
            diagnostics.append(dict(group=g['id'],weak_single_advantage=top4(l,'weak')-mean([top4(i,'weak') for i in null]),rich_single_advantage=top4(l,'rich')-mean([top4(i,'rich') for i in null]),conditional_loss_difference=rows['selection',l]['conditional_minus_single']-mean([rows['selection',i]['conditional_minus_single'] for i in null])))
        e.update(data=rows['data','split'],baselines={m:{str(s):rows['baseline',f'{m}/{s}']['auc'] for s in SEEDS} for m in ['weak','rich']},contrasts={f:desc([z[f] for z in pairs]) for f in pairs[0] if f!='group'},pairs=pairs,seed_means={s:{f:mean([v[f] for v in rr]) for f in rr[0]} for s,rr in seed_rows.items()},single_diagnostics={f:desc([z[f] for z in diagnostics]) for f in diagnostics[0] if f!='group'},diagnostic_pairs=diagnostics)
        blocks=sorted(rows['baseline',f'rich/{SEEDS[0]}']['blocks'],key=int);bd={}
        for b in blocks:
            vv=[contrast(g,s,b) for g in c['groups'] for s in SEEDS]
            if all(v is not None for v in vv):bd[b]={f:mean([v[f] for v in vv]) for f in vv[0]}
        e['temporal_block_effects']=bd;e['actual_fits']=sum(key[0]=='fit' for key in rows);e['fit_seconds']=sum(v['seconds'] for key,v in rows.items() if key[0]=='fit');e['selections']={i:rows['selection',i] for i in ids};e['stacks']={f'{i}/{r}/{s}':stack(i,r,s) for i in ids for r in RULES for s in SEEDS}
        print(c['job'],e['baselines'],{f:round(v['mean'],7) for f,v in e['contrasts'].items()})
    OUT.mkdir(parents=True,exist_ok=True);dump=OUT/'report.json';dump.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(out['status'],{k:(v['done'],v['expected']) for k,v in out['jobs'].items()})
if __name__=='__main__':main()
