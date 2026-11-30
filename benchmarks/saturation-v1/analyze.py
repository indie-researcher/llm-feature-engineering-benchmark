import json, hashlib, statistics as st
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];B=Path(__file__).resolve().parent;OUT=ROOT/'results/saturation-v1'
L=['L0','L1','L2','L3'];SEEDS=[9317,9329]
def read(p):return json.loads(p.read_text())
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def fid(s):return hashlib.sha256(canon(s).encode()).hexdigest()[:24]
def desc(x):return dict(mean=float(np.mean(x)),median=float(np.median(x)),min=float(np.min(x)),max=float(np.max(x)),wins=int(np.sum(np.asarray(x)>0)),n=len(x))
def main():
    plan=read(B/'plan.json');ph=hashlib.sha256((B/'plan.json').read_bytes()).hexdigest();out=dict(status='complete',plan_hash=ph,jobs={},primary=plan['primary'],practical_threshold_auc=plan['practical_threshold_auc'],prior_audit=plan['prior_audit'],notes=['Only Criteo is a new dataset in this repository; TD, Avazu and IEEE results exploratory. Criteo chronology is row ordinal, not timestamp.','Restricted transferred count/nunique structures are reinterpreted as strictly prior sampled-stream statistics, not an exact reproduction of original full-day features.','Paired temporal-cluster bootstrap is conditional on fitted models, shared pools and fixed tasks; serial dependence and small number of blocks limit interpretation. No pooled significance claim.','Costs are actual CPU fit times and logical per-arm fit times; inference price/token logs unavailable, feature computation time not attributed. No claim of dollar superiority.','Prespecified AUC materiality .0002 is a research threshold, not a business ROI estimate. No leaderboard claim.'])
    for k in read(B/'kernels.json'):
        job=k['job'];p=OUT/'workers'/k['slug']/'saturation.jsonl';rows={};order={}
        if p.exists():
            for n,line in enumerate(p.read_text().splitlines()):
                r=json.loads(line);assert r['hash']==ph and r['job']==job;key=(r['kind'],r['id']);assert key not in rows;rows[key]=r;order[key]=n
        e=dict(status='partial',records=len(rows));out['jobs'][job]=e
        if ('complete','done') not in rows:out['status']='partial';continue
        seal=rows['sealed','all'];sel=seal['selected'];assert seal['digest']==fid(sel);data=rows['data','split'];assert data['train_max_time']<data['valid_min_time']<=data['valid_max_time']<data['test_min_time']; assert not set(plan['specs'])&{fid(s) for s in plan['base_specs']}
        for key,r in rows.items():
            if key[0]=='fit' and r['fold']==2:assert order[key]>order['sealed','all']
        ids=[a['id'] for a in plan['arms']];pools={a['id']:a['pool'] for a in plan['arms']};assert set(sel)==set(ids)
        def ref(kind,id):return rows['fit',rows[kind,id]['ref']]
        for a in ids:
            assert set(sel[a])==set(L)
            for l in L:
                assert len(sel[a][l])==3 and len(set(sel[a][l]))==3 and set(sel[a][l])<=set(pools[a])
                vv=[rows['fit',fid([l,[i],1,SEEDS[0]])] for i in pools[a]];rank=sorted(vv,key=lambda v:(-v['auc'],v['ids'][0]));assert sel[a][l]==[r['ids'][0] for r in rank[:3]]
        sample=ref('baseline',f'L0/{SEEDS[0]}');pos=np.array(sample['pos'],float);neg=np.array(sample['neg'],float);n=len(pos);assert n==len(data['test_blocks'])
        rng=np.random.default_rng(3117);w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=500)]) if n>=5 else np.ones((1,n));den=(w@pos)*(w@neg);w=w[den>0];den=den[den>0]
        cache={}
        def aucv(r):
            if r['id'] not in cache:
                assert r['pos']==sample['pos'] and r['neg']==sample['neg'];v=np.einsum('bi,ij,bj->b',w,np.asarray(r['u']),w)/den;assert abs(v[0]-r['auc'])<1e-10;cache[r['id']]=v
            return cache[r['id']]
        def stack(a,l,rule):return np.mean([aucv(ref('stack',f'{a}/{l}/{rule}/{s}')) for s in SEEDS],axis=0)
        def single(a,l):return np.mean([aucv(ref('single',f'{a}/{l}/{i}')) for i in sel[a]['L0']],axis=0)
        def loss(a,l,rule):return st.mean(ref('stack',f'{a}/{l}/{rule}/{s}')['logloss'] for s in SEEDS)
        def baseline(l):return np.mean([aucv(ref('baseline',f'{l}/{s}')) for s in SEEDS],axis=0)
        def gain(a,l,rule):return stack(a,l,rule)-baseline(l)
        def avg(xs):return np.mean(xs,axis=0)
        pairs=[];vectors={l:defaultdict_list() for l in L}
        for g in plan['groups']:
            a=g['arms'];ll=a[0];rr=a[1:3];h=a[3];assert ll.endswith('-llm') and h.endswith('-heuristic');rec=dict(group=g['id'],model=g['model'],rep=g['rep'],levels={})
            for l in L:
                vec={'fixed_single_advantage':single(ll,l)-avg([single(i,l) for i in rr]),'fixed_stack_advantage':stack(ll,l,'fixed')-avg([stack(i,l,'fixed') for i in rr]),'reranked_stack_advantage':stack(ll,l,'reranked')-avg([stack(i,l,'reranked') for i in rr]),'reranked_vs_heuristic':stack(ll,l,'reranked')-stack(h,l,'reranked'),'llm_fixed_stack_gain':gain(ll,l,'fixed'),'llm_reranked_stack_gain':gain(ll,l,'reranked'),'random_reranked_stack_gain':avg([gain(i,l,'reranked') for i in rr]),'reranked_logloss_advantage':np.full(len(w),avg([loss(i,l,'reranked') for i in rr])-loss(ll,l,'reranked'))}
                rec['levels'][l]={f:float(v[0]) for f,v in vec.items()}
                for f,v in vec.items():vectors[l][f].append(v)
            pairs.append(rec)
        def summary(vs,ci=True):
            z=avg(vs);return dict(**desc([float(v[0]) for v in vs]),conditional_block_bootstrap_95=[float(x) for x in np.quantile(z[1:],[.025,.975])] if len(z)>1 and ci else None)
        primary=[a-b for a,b in zip(vectors['L3']['fixed_single_advantage'],vectors['L0']['fixed_single_advantage'])];summary_levels={l:{f:summary(vs,ci=f!='reranked_logloss_advantage') for f,vs in v.items()} for l,v in vectors.items()};base={l:dict(auc=float(baseline(l)[0]),logloss=st.mean(ref('baseline',f'{l}/{s}')['logloss'] for s in SEEDS),seed_predictions_differ=ref('baseline',f'{l}/{SEEDS[0]}')['prediction_sha']!=ref('baseline',f'{l}/{SEEDS[1]}')['prediction_sha']) for l in L}
        costs={}
        for l in L:
            costs[l]={}
            for kind in ['llm','null0','null1','heuristic']:
                aa=[a for a in plan['arms'] if a['kind']==kind];sec=[seal['validation_cost'][a['id']][l]['fit_seconds'] for a in aa];gains=[float(gain(a['id'],l,'reranked')[0]) for a in aa];costs[l][kind]=dict(logical_validation_fits=10,mean_validation_fit_seconds=float(np.mean(sec)),mean_reranked_gain_per_validation_cpu_fit_second=float(np.mean(gains)/np.mean(sec)) if np.mean(sec)>0 else None)
        e.update(status='complete',data=data,baseline=base,levels=summary_levels,primary_attenuation=summary(primary),pairs=pairs,search_cost=costs,actual_fits=sum(key[0]=='fit' for key in rows),actual_fit_seconds=sum(v['seconds'] for key,v in rows.items() if key[0]=='fit'),audit=dict(sealed_before_test=True,exact_baseline_overlap=0,all_baseline_seed_predictions_differ=all(v['seed_predictions_differ'] for v in base.values()),test_blocks=n,bootstrap_draws=len(w)-1),selected=sel)
        print(job,'primary attenuation',e['primary_attenuation'],'L3 reranked',e['levels']['L3']['reranked_stack_advantage'],flush=True)
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/'report.json';p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(out['status'],{k:v['status'] for k,v in out['jobs'].items()})
def defaultdict_list():
    from collections import defaultdict
    return defaultdict(list)
if __name__=='__main__':main()
