# This module is appended to the unchanged legacy runner and expanded-grammar worker.
import gc
def td_main():
    global WINDOW_DAY, DAY_START_ROW
    unit_tests(); assert not TEST, 'Unset AF_TEST'
    WINDOW_DAY=CFG['day']; assert WINDOW_DAY in ('2017-11-09','2017-11-07')
    if WINDOW_DAY=='2017-11-07': DAY_START_ROW=0
    journal=Journal(CFG['job'],CFG['plan_hash'])
    W=get_window(Path('/tmp/redundancy_windows')); guard()
    full=Track(W,F['neg_train'],F['neg_eval']); ids=sorted(CFG['specs']); scores=CFG['scores']
    # Rank-correlation estimation on unlabeled proxy events strictly before the training/ES boundary.
    # The rule is day-adaptive; DEV labels supply the same fixed score vector on both days.
    tr_end=int(np.searchsorted(W['t'],3600*F['hours_train'],'left')); tr_end-=int(F['es_frac']*tr_end)
    mask=(W['c0'][:tr_end]%F['proxy_mod']==0)
    P={k:v[:tr_end][mask] for k,v in W.items() if k!='y'}
    assert len(P['t'])>1000
    rng=np.random.default_rng(14021); ix=np.sort(rng.choice(len(P['t']),min(20000,len(P['t'])),replace=False)); vec={}
    for i in ids:
        guard(); a=new_compute(CFG['specs'][i],P); vec[i]=a[ix].copy(); del a
    C,index=corrmat(vec,ids); del vec,P; gc.collect()
    # All choices are made before evaluating new stack labels, including the already-seen Nov7.
    selections={}
    for arm in CFG['arms']:
        pool=arm['pool']; top=arm['top']; mmr=select(pool,scores,C,index,10)
        assert top==sorted(pool,key=lambda i:(-scores[i],i))[:10]
        selections[arm['id']]={'top':top,'mmr':mmr}
        journal.put('selection',arm['id'],top=top,mmr=mmr,top_diag=diagnostics(top,scores,C,index),mmr_diag=diagnostics(mmr,scores,C,index),replaced=10-len(set(top)&set(mmr)))
    # Full-track paired refits, not mixed historical/current fits. Disk cache bounded by used features.
    cache=Path('/tmp')/('night_cols_'+CFG['plan_hash'][:10]); cache.mkdir(exist_ok=True)
    def col(i):
        p=cache/(i+'.npz')
        if not p.exists():
            guard(); a=new_compute(CFG['specs'][i],W); c=full.col(a); del a
            tmp=p.with_suffix('.tmp.npz'); np.savez(tmp,*c); os.replace(tmp,p); del c
        with np.load(p) as z: return tuple(z[f'arr_{j}'] for j in range(3))
    yy=full.yev; bb=np.minimum(11,np.arange(len(yy))*12//len(yy)); fitted={}
    def fit(ids):
        # Identical selected sets use identical canonical column order.
        key=tuple(sorted(ids))
        if key not in fitted:
            guard(); x=[col(i) for i in key]; r=full.fit(x,0); del x
            fitted[key]=dict(auc=float(r['auc']),blocks=block_auc(yy,r['pred'],bb),iters=int(r['iters'])); del r; gc.collect()
        return fitted[key]
    b=fit([]); journal.put('baseline','base',**b,eval_n=len(yy),eval_pos=int(yy.sum()))
    # Evaluate H1 before H2, interleave top/MMR and matched controls.
    for arm in CFG['arms']:
        for rule,sel in selections[arm['id']].items():
            key=('stack',arm['id']+'/'+rule)
            if key in journal.done: continue
            r=fit(sel); journal.put(*key,**r,delta=r['auc']-b['auc'])
    journal.put('complete','done',n_arms=len(CFG['arms']))

