import json, statistics as st, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; BASE=Path(__file__).resolve().parent; OUT=ROOT/'results/night-replication-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(xs):return st.mean(xs)
def desc(xs):return dict(n=len(xs),mean=mean(xs),median=st.median(xs),min=min(xs),max=max(xs),wins=sum(x>0 for x in xs)) if xs else None

def main():
    plan=json.loads((BASE/'plan.json').read_text()); ph=sha(BASE/'plan.json'); kernels=json.loads((BASE/'kernels.json').read_text()); report=dict(plan_hash=ph,status='complete',jobs={},notes=['All effects descriptive. TD Nov7 and Nov9 have both been inspected before this follow-up; not fresh confirmation. New temporal test folds are fresh only if not previously explored.','Transfer is of fixed renamed-blind count/nunique proposals, not dataset-specific prompting; daily full-batch unlabeled statistics, not online.','Equal candidate budgets within each group; same scoring and training per arm. Proposal groups, datasets and time blocks are not independent model replicates. No significance claims.','Rank/missingness correlation is a proxy for redundancy, not conditional predictive dependence. MMR penalty fixed at 0.5. No leaderboard submissions.'])
    for c,k in zip(plan['configs'],kernels):
        job=c['job']; assert job==k['job']; p=OUT/'workers'/k['slug']/'night_results.jsonl'; rows={}; errors=[]
        if p.exists():
            for line in p.read_text().splitlines():
                r=json.loads(line);assert r['plan_hash']==ph and r['job']==job
                key=(r['kind'],r['id']);assert key not in rows or rows[key]==r;rows[key]=r
        by={a['id']:a for a in c['arms']}; expected={('stack',i+'/'+rule) for i in by for rule in ('top','mmr')}|{('selection',i) for i in by}
        basekind='baseline' if job.startswith('td-') else 'holdout_base'; expected.add((basekind,'base'));expected.add(('complete','done'))
        if not job.startswith('td-'):expected|={('single',i) for i in c['specs']}|{('dev_base','base'),('data','split')}
        missing=sorted(expected-set(rows)); entry=dict(status='partial' if missing else 'complete',done=len(expected)-len(missing),expected=len(expected),missing=missing)
        report['jobs'][job]=entry
        if missing:report['status']='partial';continue
        base=rows[basekind,'base']; entry['baseline']=base; pairs=[]
        def auc(i,rule):return rows['stack',i+'/'+rule]['auc']
        def gain(i):return auc(i,'mmr')-auc(i,'top')
        def di(i,rule):return rows['selection',i][rule+'_diag']['mean_abs_rank_or_missing_corr']
        def block(i,rule,b):return rows['stack',i+'/'+rule]['blocks'].get(b)
        for g in c['groups']:
            ids=g['arms']; llm=[i for i in ids if i.endswith('-llm')]
            if not llm:continue
            l=llm[0]; nulls=[i for i in ids if '-null' in i]; assert nulls
            top=auc(l,'top')-mean([auc(i,'top') for i in nulls]); mmr=auc(l,'mmr')-mean([auc(i,'mmr') for i in nulls]);
            pair=dict(group=g['id'],model=by[l].get('model'),top_advantage=top,mmr_advantage=mmr,difference_in_differences=mmr-top,llm_mmr_gain=gain(l),random_mmr_gain=mean([gain(i) for i in nulls]),llm_redundancy_change=di(l,'mmr')-di(l,'top'),random_redundancy_change=mean([di(i,'mmr')-di(i,'top') for i in nulls]),llm_top_gain=auc(l,'top')-base['auc'],llm_stack_gain=auc(l,'mmr')-base['auc'])
            heur=[i for i in ids if i.endswith('-heuristic')]
            if heur:
                h=heur[0];pair['top_vs_heuristic']=auc(l,'top')-auc(h,'top');pair['mmr_vs_heuristic']=auc(l,'mmr')-auc(h,'mmr')
            blocks={}
            for b in base['blocks']:
                vals=[block(i,rule,b) for i in [l]+nulls for rule in ('top','mmr')]
                if any(x is None for x in vals):continue
                blocks[b]=(block(l,'mmr',b)-block(l,'top',b))-mean([block(i,'mmr',b)-block(i,'top',b) for i in nulls])
            pair['block_did']=blocks;pairs.append(pair)
        keys=('top_advantage','mmr_advantage','difference_in_differences','llm_mmr_gain','random_mmr_gain','llm_redundancy_change','random_redundancy_change','llm_top_gain','llm_stack_gain','top_vs_heuristic','mmr_vs_heuristic')
        entry['contrasts']={f:desc([p[f] for p in pairs if f in p]) for f in keys if any(f in p for p in pairs)};entry['pairs']=pairs
        entry['block_mean_did']={b:mean([p['block_did'][b] for p in pairs if b in p['block_did']]) for b in sorted({b for p in pairs for b in p['block_did']},key=int)}
        if job.startswith('td-'):
            w=[i for i in by if i.startswith('H2-within')];m=[i for i in by if i.startswith('H2-mixed')]
            entry['H2_mixed_minus_within']={r:mean([auc(i,r) for i in m])-mean([auc(i,r) for i in w]) for r in ('top','mmr')}
        else:
            entry['data']=rows['data','split']; entry['dev_base']=rows['dev_base','base']; ds={i:rows['single',i]['delta'] for i in c['specs']}
            # Discovery efficiency on development scores; separate from held-out stacks.
            contrasts=[]
            for g in c['groups']:
                l,*rest=g['arms'];ns=[i for i in rest if '-null' in i]
                def top5(i):return mean(sorted((ds[j] for j in by[i]['pool']),reverse=True)[:5])
                contrasts.append(top5(l)-mean([top5(i) for i in ns]))
            entry['dev_top5_single_advantage']=desc(contrasts)
        entry['selections']={i:rows['selection',i] for i in by};entry['stacks']={i+'/'+r:rows['stack',i+'/'+r] for i in by for r in ('top','mmr')}
        print(job,json.dumps({f:round(v['mean'],7) for f,v in entry['contrasts'].items()},indent=2))
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{'status':v['status'],'done':v['done'],'expected':v['expected']} for k,v in report['jobs'].items()},indent=2))
if __name__=='__main__':main()

