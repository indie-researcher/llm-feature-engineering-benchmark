# Uses unchanged historical Track and the expanded-grammar new_compute.
import gc, hashlib, json, os, time
from pathlib import Path

def confirmation_worker():
    global WINDOW_DAY, DAY_START_ROW
    unit_tests(); assert not TEST, 'AF_TEST must be unset'
    WINDOW_DAY=CONF['day']; assert WINDOW_DAY in ('2017-11-09','2017-11-07')
    # For Nov7 scan from beginning; never guess the day offset.
    if WINDOW_DAY=='2017-11-07': DAY_START_ROW=0
    work=Path('/kaggle/working'); work.mkdir(parents=True,exist_ok=True)
    out=work/'confirmation.jsonl'; start=time.monotonic(); done={}
    if out.exists():
        for line in out.read_text().splitlines():
            r=json.loads(line); assert r['hash']==CONF['hash'] and r['day']==WINDOW_DAY
            done[r['kind'],r['id'],r['seed']]=r
    def emit(kind,id,seed,**vals):
        r=dict(hash=CONF['hash'],day=WINDOW_DAY,kind=kind,id=id,seed=seed,**vals)
        with out.open('a') as f: f.write(json.dumps(r,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
        done[kind,id,seed]=r; print(json.dumps(r),flush=True)
    def guard():
        if (time.monotonic()-start)>8.5*3600:
            print('TIME_GUARD: clean stop; partial output only',flush=True); raise SystemExit(0)
    W=get_window(Path('/tmp/blind_confirmation_windows')); full=Track(W,F['neg_train'],F['neg_eval'])
    cache=Path('/tmp')/('confirm_cols_'+CONF['hash'][:12]+'_'+WINDOW_DAY); cache.mkdir(exist_ok=True)
    def cols(i,track,window,tag):
        p=cache/(tag+'_'+i+'.npz')
        if not p.exists():
            guard(); a=new_compute(CONF['specs'][i],window); c=track.col(a); del a
            tmp=p.with_suffix('.tmp.npz');np.savez(tmp,*c);os.replace(tmp,p);del c
        with np.load(p) as z:return tuple(z[f'arr_{k}'] for k in range(3))
    def blocks(y,p):
        ans=[]
        for ix in np.array_split(np.arange(len(y)),12):
            yy=y[ix];ans.append(float(roc_auc_score(yy,p[ix])) if len(yy) and yy.min()!=yy.max() else None)
        return ans
    # Primary full-track stacks first, so secondary proxy fits cannot delay the core result.
    for seed in CONF['train_seeds']:
        guard(); b=full.fit([],seed); ba=float(b['auc']); bb=blocks(full.yev,b['pred']); del b
        old=done.get(('full_base','base',seed))
        if old: assert abs(old['auc']-ba)<1e-6
        else: emit('full_base','base',seed,auc=ba,blocks=bb,eval_n=len(full.yev),eval_pos=int(full.yev.sum()))
        for a in CONF['arms']:
            if ('full_stack',a['id'],seed) in done: continue
            guard(); t=time.monotonic(); x=[cols(i,full,W,'full') for i in a['selected']]; r=full.fit(x,seed); del x
            ab=blocks(full.yev,r['pred']); emit('full_stack',a['id'],seed,auc=float(r['auc']),delta=float(r['auc']-ba),blocks=ab,seconds=time.monotonic()-t,iters=int(r['iters'])); del r;gc.collect()
    # Secondary replication: fixed DEV-selected individual features, never re-rank on Nov7.
    if CONF['replicate_proxy']:
        Wp={k:v[W['c0']%F['proxy_mod']==0] for k,v in W.items()}; del W,full;gc.collect()
        prox=Track(Wp,F['proxy_neg_train'],1.0); seed=0;guard(); b=prox.fit([],seed);ba=float(b['auc']);del b
        old=done.get(('proxy_base','base',seed))
        if old: assert abs(old['auc']-ba)<1e-6
        else:emit('proxy_base','base',seed,auc=ba,eval_n=len(prox.yev),eval_pos=int(prox.yev.sum()))
        for i,s in sorted(CONF['specs'].items()):
            if ('proxy_single',i,seed) in done:continue
            guard(); t=time.monotonic(); a=new_compute(s,Wp); r=prox.fit([prox.col(a)],seed);del a
            emit('proxy_single',i,seed,auc=float(r['auc']),delta=float(r['auc']-ba),seconds=time.monotonic()-t);del r
    print('CONFIRMATION_DONE',flush=True)
