#!/usr/bin/env bash
set -euo pipefail
SELF=$(realpath "$0")
if [[ ${FINAL_AUDIT_LIMITED:-0} != 1 ]]; then
 export FINAL_AUDIT_LIMITED=1
 exec timeout --kill-after=15s 110m bash "$SELF" "$@"
fi
cd "$(git rev-parse --show-toplevel)"
[[ -f results/saturation-v1/report.json && -f data/confirmation_plan.json ]] || { echo 'Run from blind-feature-discovery repository.' >&2; exit 1; }
case ${1:-audit} in
 collect-td) bash run_talkingdata_submission_v2.sh collect; exit;;
 submit-td) bash run_talkingdata_submission_v2.sh submit-all; exit;;
 audit|offline|diagnose-criteo|diagnostic-status|diagnostic-collect) ;;
 *) echo "Usage: $0 {audit|offline|collect-td|submit-td|diagnose-criteo|diagnostic-status|diagnostic-collect}";exit 2;;
esac
python3 - "${1:-audit}" <<'PY'
import ast,csv,hashlib,io,json,math,os,re,subprocess,sys,datetime,collections
from pathlib import Path
R=Path.cwd(); O=R/'results/final-audit-v1'; O.mkdir(parents=True,exist_ok=True)
mode=sys.argv[1]; checks=[]; sources={}; errors=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):
 p=Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n');q.replace(p)
def cmd(args,timeout=90):
 try:
  p=subprocess.run(args,text=True,capture_output=True,timeout=timeout);return p.returncode,p.stdout,p.stderr
 except (OSError,subprocess.TimeoutExpired) as e:return 1,'',str(e)
def check(name,ok,detail='',critical=True):
 checks.append(dict(check=name,status='PASS' if ok else ('BLOCKED' if critical else 'REVIEW'),detail=str(detail)))
def require(name,fn,critical=True):
 try:return fn()
 except Exception as e:check(name,False,f'{type(e).__name__}: {e}',critical);return None
def load(p):
 p=Path(p);r=read(p);sources[str(p.relative_to(R) if p.is_absolute() else p)]=sha(p);return r
def eq(a,b):return abs(a-b)<1e-10
S=Path('benchmarks/saturation-v1'); sat=read('results/saturation-v1/report.json'); ph=sha(S/'plan.json')
JOBS=('td','avazu','ieee','criteo')
# Targeted follow-up. Separate notebook, same verified Criteo loader, only validation predictions.
D=O/'diagnostic'; meta_path=D/'diagnostic.json'
if mode.startswith('diagnostic-') or mode=='diagnose-criteo':
 if mode=='diagnose-criteo':
  if meta_path.exists():print('Diagnostic already prepared; no duplicate push. Use diagnostic-status/diagnostic-collect.');sys.exit(0)
  assert sat['status']=='complete' and sat['plan_hash']==ph
  for p,h in read(S/'integrity.json').items():assert sha(Path(p))==h,p
  k=next(x for x in read(S/'kernels.json') if x['job']=='criteo');src=Path(k['path'])/'run.py';s=src.read_text();tree=ast.parse(s)
  cfg=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CFG' for t in n.targets));assert cfg['hash']==ph and cfg['job']=='criteo';assert 'CRITEO_MIRROR_V4' in s
  # Reuse actual patched payload; remove only its final entry point.
  last=tree.body[-1];assert isinstance(last,ast.If) and 'main()' in ast.get_source_segment(s,last)
  s='\n'.join(s.splitlines()[:last.lineno-1])+'\n'
  # Three deterministic IDs from the already sealed L0 LLM selections, no new holdout selection.
  chosen=sorted({i for a,v in sat['jobs']['criteo']['selected'].items() if a.endswith('-llm') for i in v['L0']})[:3];assert len(chosen)==3 and set(chosen)<=set(cfg['specs'])
  s+='\nAUDIT_IDS='+repr(chosen)+'\nEXPECTED_SOURCE='+repr(sat['jobs']['criteo']['data']['source_train_sha256'])+'\n'
  s+=r'''
def diagnostic():
    tests();y,b,idx,small,ii,weak,wc,rich,rc,extra,meta=load();assert meta['source_train_sha256']==EXPECTED_SOURCE
    a=len(idx[0]);z=a+len(idx[1]);tr=slice(0,a);va=slice(a,z)
    common=[prior(small,s)[ii] for s in CFG['base_specs']];more=[gap(small,k)[ii] for k in [[x] for x in KEYS]+[['c0','c1'],['c0','c4'],['c1','c4']]]+extra
    base={'L1':rich,'L2':np.column_stack([rich]+common),'L3':np.column_stack([rich]+common+more)}
    cols={}; stats={}
    for i,sp in sorted(CFG['specs'].items()):
        x=prior(small,sp)[ii];cols[i]=x;v=x[tr];stats[i]=dict(spec=sp,train_unique=int(np.unique(v).size),zero_fraction=float(np.mean(v==0)),column_sha=hashlib.sha256(v.tobytes()).hexdigest())
    del small;gc.collect()
    r=dict(status='running',plan_hash=CFG['hash'],source_train_sha256=meta['source_train_sha256'],chosen=AUDIT_IDS,features=stats,fits=[],scope='Exploratory validation-only; fixed pre-existing pools, no new test metrics; feature_fraction sensitivity, not causal proof')
    out=Path('/kaggle/working/criteo_utilization.json');out.write_text(json.dumps(r,indent=2))
    for l,x in base.items():
        for frac in (.85,1.):
            for ids in [[],*[[i] for i in AUDIT_IDS],AUDIT_IDS]:
                guard();mat=np.ascontiguousarray(np.column_stack([x]+[cols[i] for i in ids]) if ids else x,dtype='float32');seed=9317
                params=dict(objective='binary',metric='auc',learning_rate=.08,num_leaves=31,min_data_in_leaf=80,max_bin=63,lambda_l2=5.,verbosity=-1,num_threads=min(4,os.cpu_count() or 2),seed=seed,bagging_seed=seed,feature_fraction_seed=seed,data_random_seed=seed,bagging_fraction=.85,bagging_freq=1,feature_fraction=frac,deterministic=True,force_col_wise=True)
                ds=lgb.Dataset(mat[tr],label=y[tr],categorical_feature=rc,free_raw_data=True);m=lgb.train(params,ds,num_boost_round=CFG['rounds']);p=m.predict(mat[va],num_threads=params['num_threads']);spl=m.feature_importance('split');gain=m.feature_importance('gain')
                r['fits'].append(dict(level=l,feature_fraction=frac,ids=ids,auc=float(roc_auc_score(y[va],p)),prediction_sha=hashlib.sha256(p.tobytes()).hexdigest(),candidate_splits={i:int(spl[x.shape[1]+j]) for j,i in enumerate(ids)},candidate_gain={i:float(gain[x.shape[1]+j]) for j,i in enumerate(ids)}));del mat,m,ds;gc.collect()
                out.write_text(json.dumps(r,indent=2));print('DIAGNOSTIC',l,frac,ids,r['fits'][-1]['candidate_splits'],flush=True)
    r['status']='complete';out.write_text(json.dumps(r,indent=2));print('DIAGNOSTIC_COMPLETE',flush=True)
if __name__=='__main__':diagnostic()
'''
  compile(s,'diagnostic.py','exec');slug='blind-criteo-utilization-'+ph[:8];md=read(src.parent/'kernel-metadata.json');owner=md['id'].split('/')[0];md.update(id=owner+'/'+slug,title=slug,enable_gpu=False,enable_tpu=False,enable_internet=False)
  D.mkdir(parents=True,exist_ok=True);(D/'run.py').write_text(s);dump(D/'kernel-metadata.json',md);dump(meta_path,dict(id=md['id'],plan_hash=ph,source_payload_sha=sha(src),payload_sha=sha(D/'run.py'),metadata_sha=sha(D/'kernel-metadata.json')))
  # Attempt recorded before sending. No automatic retries or submissions.
  rc,stdout,stderr=cmd(['kaggle','kernels','push','-p',str(D)],900);(D/'push.log').write_text(stdout+stderr);print(stdout+stderr);sys.exit(0 if rc==0 and 'successfully pushed' in stdout.lower() else 1)
 m=read(meta_path);assert m['plan_hash']==ph and sha(D/'run.py')==m['payload_sha'] and sha(D/'kernel-metadata.json')==m['metadata_sha']
 rc,s,e=cmd(['kaggle','kernels','status',m['id']]);print(s+e)
 if mode=='diagnostic-status':sys.exit(rc)
 if rc or 'KernelWorkerStatus.COMPLETE' not in s+e:sys.exit('Diagnostic not complete.')
 # Download diagnostic only (no model predictions or CSVs).
 rc,s,e=cmd(['kaggle','kernels','output',m['id'],'-p',str(D)],600);print(s+e);assert rc==0
 dr=read(D/'criteo_utilization.json');assert dr['status']=='complete' and dr['plan_hash']==ph and dr['source_train_sha256']==sat['jobs']['criteo']['data']['source_train_sha256'] and len(dr['fits'])==30
 print('Diagnostic validated. Run audit again.');sys.exit(0)

# Audit existing study artifacts. Missing or changed evidence is never silently accepted.
report_paths={'discovery':'results/report.json','confirmation':'results/confirmation/report.json','pilot':'results/census-pilot-v1/report.json','mapping':'results/census-mapping-v2/report.json','synthetic':'results/synthetic-transfer-v1/report.json','replication':'results/night-replication-v1/report.json','mechanism':'results/mechanism-v1/report.json','saturation':'results/saturation-v1/report.json'}
reports={}
for name,p in report_paths.items():
 r=require(name+' report',lambda p=p:load(p))
 if r is None:continue
 reports[name]=r;st=r.get('status')
 if name=='confirmation':ok=isinstance(st,dict) and st.get('full_done')==st.get('full_expected')==114 and st.get('proxy_done')==st.get('proxy_expected')==176 and not st.get('missing_full') and not st.get('missing_proxy')
 elif name=='discovery':ok=all(k in r for k in ('H1_H6_means','H2','H3','H5'))
 else:ok=st=='complete' and not r.get('missing')
 check(name+' completeness',ok,st if name!='discovery' else 'Expected analysis fields (not an execution manifest)')
plans={'confirmation':'data/confirmation_plan.json','replication':'benchmarks/night-replication-v1/plan.json','mechanism':'benchmarks/mechanism-v1/plan.json','saturation':str(S/'plan.json')}
for name,p in plans.items():
 if name in reports:require(name+' plan',lambda:check(name+' plan/report match',reports[name]['plan_hash']==sha(Path(p)),p))
for base in ('night-replication-v1','mechanism-v1','saturation-v1','td-submission-v1','transfer-submission-v1'):
 b=Path('benchmarks')/base
 def integrity(b=b):
  p=load(b/'plan.json');m=load(b/'integrity.json');bad=[]
  assert isinstance(m,dict) and m, 'Missing integrity manifest'
  if 'source_hashes' in p:
   deps=[p['source_hashes']]
  else:
   configs=p.get('configs',{})
   assert isinstance(configs,(dict,list)), 'Unknown config schema'
   deps=[c['source_hashes'] for c in (configs.values() if isinstance(configs,dict) else configs) if 'source_hashes' in c]
  assert deps and all(isinstance(d,dict) and d for d in deps), 'Missing source hash manifest'
  expected={}
  for manifest in [m,*deps]:
   for f,h in manifest.items():
    if f in expected and expected[f]!=h:bad.append(f+' (conflicting expected hashes)')
    expected[f]=h
    q=Path(f)
    if not q.is_file() or sha(q)!=h:bad.append(f)
  check(str(b)+' manifest',not bad,', '.join(sorted(set(bad))) if bad else f'{len(expected)} current files match')
 require(str(b)+' integrity',integrity)
for name in ('census-pilot-v1','census-mapping-v2'):
 def census(name=name):
  b=Path('benchmarks')/name;p=load(b/'protocol.json');bad=[]
  for key,f in [('census_sha256',Path('reference/census_proxy.csv')),('task_sha256',b/'task.py'),('analyzer_sha256',b/'analyze.py')]:
   if key not in p or not f.exists() or sha(f)!=p[key]:bad.append(key)
  check(name+' protocol hashes',not bad,bad)
 require(name+' protocol',census)
for tag,p in [('blind-confirmation-freeze','data/confirmation_plan.json'),('mechanism-v1-freeze','benchmarks/mechanism-v1/plan.json'),('saturation-v1-freeze',str(S/'plan.json'))]:
 rc,s,e=cmd(['git','show',f'{tag}:{p}']);check(tag+' frozen plan',rc==0 and hashlib.sha256(s.encode()).hexdigest()==sha(Path(p)) if Path(p).exists() else False,e.strip() or p)
# Scan original journal records: verify the seal precedes test fits, counts, referenced predictions and split order.
util={};satrows=[]
for j in JOBS:
 def audit_job(j=j):
  v=sat['jobs'][j];d=v['data'];check(j+' chronological split',d['train_max_time']<d['valid_min_time']<=d['valid_max_time']<d['test_min_time'],d['split_description']);check(j+' recorded seed/selection audit',v['status']=='complete' and v['audit']['sealed_before_test'] and v['audit']['exact_baseline_overlap']==0 and v['audit']['all_baseline_seed_predictions_differ'],v['audit']);
  k=next(k for k in read(S/'kernels.json') if k['job']==j);p=Path('results/saturation-v1/workers')/k['slug']/'saturation.jsonl';rr=[json.loads(line) for line in p.read_text().splitlines() if line.strip()];sources[str(p)]=sha(p)
  assert all(r['hash']==ph and r['job']==j for r in rr);assert len(rr)==v['records'] and len({(r['kind'],r['id']) for r in rr})==len(rr)
  seal=next(i for i,r in enumerate(rr) if r['kind']=='sealed');fits={r['id']:r for r in rr if r['kind']=='fit'};assert len(fits)==v['actual_fits'];assert all(i>seal for i,r in enumerate(rr) if r['kind']=='fit' and r['fold']==2);assert rr[-1]['kind']=='complete';assert rr[seal]['selected']==v['selected']
  for r in rr:
   if r['kind'] in ('baseline','stack','single'):assert r['ref'] in fits and fits[r['ref']]['fold']==2
  check(j+' journal seal/references',True,f'{len(rr)} records, {len(fits)} fits')
  u={}
  for l in ('L0','L1','L2','L3'):
   f=[x for x in fits.values() if x['level']==l and x['fold']==1 and x['seed']==9317];single=[x for x in f if len(x['ids'])==1];bas=[x for x in f if not x['ids']];assert len(single)==d['candidate_n'] and len(bas)==1
   g=collections.Counter(x['prediction_sha'] for x in single);u[l]=dict(candidates=len(single),unique_single_predictions=len(g),largest_identical_group=max(g.values()),exact_baseline_predictions=sum(x['prediction_sha']==bas[0]['prediction_sha'] for x in single),single_auc_min=min(x['auc'] for x in single),single_auc_max=max(x['auc'] for x in single))
   # Reconstruct each validation rank from raw fits and frozen arm pools, using the original tie-break.
   plan=read(S/'plan.json'); # actual CFG is authoritative for pool membership
   src=Path(k['path'])/'run.py';cfg=next(ast.literal_eval(n.value) for n in ast.parse(src.read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CFG' for t in n.targets));assert cfg['hash']==ph
   ss={x['ids'][0]:x['auc'] for x in single}
   for arm in cfg['arms']:assert sorted(arm['pool'],key=lambda i:(-ss[i],i))[:3]==v['selected'][arm['id']][l]
  util[j]=u;check(j+' validation selection replay',True,'Reconstructed all top-3 selections from original fit records')
 require(j+' raw journal',audit_job)
 v=sat['jobs'][j];a=v['levels'];satrows.append(dict(dataset=j,baseline_L0=v['baseline']['L0']['auc'],baseline_L3=v['baseline']['L3']['auc'],single_L0=a['L0']['fixed_single_advantage']['mean'],single_L3=a['L3']['fixed_single_advantage']['mean'],stack_L3=a['L3']['reranked_stack_advantage']['mean'],attenuation=v['primary_attenuation']['mean'],attenuation_interval=v['primary_attenuation']['conditional_block_bootstrap_95'],stack_L3_interval=a['L3']['reranked_stack_advantage']['conditional_block_bootstrap_95'],fits=v['actual_fits'],fit_seconds=v['actual_fit_seconds']))
check('Criteo L1-L3 prediction diversity',all(util.get('criteo',{}).get(l,{}).get('unique_single_predictions',0)>=32 for l in ('L1','L2','L3')),'Flag if fewer than half of 64 candidates produce distinct validation predictions; heuristic diagnostic only.',False)
# The optional diagnostic records actual tree splits; it does not change primary results.
diag=None
if (D/'criteo_utilization.json').exists():
 def diagnostic_check():
  dr=load(D/'criteo_utilization.json');assert dr['status']=='complete' and dr['plan_hash']==ph and dr['source_train_sha256']==sat['jobs']['criteo']['data']['source_train_sha256'] and len(dr['fits'])==30
  return dict(features=len(dr['features']),constant_training_columns=sum(x['train_unique']==1 for x in dr['features'].values()),unique_training_columns=len({x['column_sha'] for x in dr['features'].values()}),fits=dr['fits'],scope=dr['scope'])
 diag=require('Criteo diagnostic',diagnostic_check)
check('Criteo model utilization diagnostic',diag is not None,'Optional validation-only follow-up: diagnose-criteo, diagnostic-collect; otherwise explicitly leave mechanism unresolved',False)
# No training or Kaggle mutation in audit. Match score rows to exact recorded description and file name.
comps={'td':'talkingdata-adtracking-fraud-detection','avazu':'avazu-ctr-prediction','ieee':'ieee-fraud-detection','criteo':'criteo-display-ad-challenge'}
engineering={}
def get_scores(job):
 p=O/(job+'-scores.csv');status='cached'
 if mode!='offline':
  rc,s,e=cmd(['kaggle','competitions','submissions',comps[job],'-v']);(O/(job+'-scores-command.log')).write_text(e)
  if rc==0:
   # Ignore version warnings, require genuine header; do not overwrite good cache on CLI errors.
   lines=s.splitlines();start=next((i for i,l in enumerate(lines) if 'ref' in l.lower() and 'filename' in l.lower() and ',' in l),None)
   if start is not None:p.write_text('\n'.join(lines[start:])+'\n');status='live'
   elif 'No submissions found' in s+e:status='no submissions';return [],status
   else:status='unparsed live response'
  else:status='live query failed'
 if not p.exists():return [],status
 return list(csv.DictReader(p.open(newline=''))),status
for j in JOBS:
 b=Path('benchmarks/td-submission-v1' if j=='td' else 'benchmarks/transfer-submission-v1');o=Path('results/td-submission-v1' if j=='td' else 'results/transfer-submission-v1/'+j)
 rows,score_status=get_scores(j);r=require(j+' submission report',lambda:load(o/'submission_report.json'))
 if r is None:continue
 def eng(j=j,b=b,o=o,r=r,rows=rows,score_status=score_status):
  assert r['plan_hash']==sha(b/'plan.json');assert r['status']=='complete';metric='auc' if j in ('td','ieee') else 'logloss';sign=1 if metric=='auc' else -1
  if j=='td':
   assert r['selection']['locked_before_holdout'];selected='+'.join(r['selection']['arms']);validation=r['validation'];holdout=r['holdout'];vsel=r.get('validation_blend_auc') if len(r['selection']['arms'])>1 else validation[r['selection']['arms'][0]][metric];vbase=validation['baseline'][metric]
  else:
   assert r['selection_sealed'] and r['source']['test_verified'];rr=r['results'];selected=r['selected'];validation={k:v['validation'] for k,v in rr.items()};vsel=validation[selected][metric];vbase=validation['baseline'][metric];holdout={a:rr[k]['holdout'] for a,k in [('baseline','baseline'),('selected',selected)]};f=r['fold_ranges'];assert all(x[1]<y[0] for x,y in zip(f,f[1:]))
  info=dict(metric=metric,selected=selected,validation=validation,validation_improvement=sign*(vsel-vbase),holdout=holdout,holdout_improvement=sign*(holdout['selected'][metric]-holdout['baseline'][metric]),scores_source=score_status,files=r['files'],scores={})
  same=r['files']['baseline']['sha256']==r['files']['selected']['sha256'];info['identical_submission_files']=same
  for arm,m in r['files'].items():
   p=o/m['name'];assert p.is_file() and sha(p)==m['sha256'],f'Missing/mismatched {p}';sources[str(p)]=m['sha256']
   if j=='td':description=('Conventional TalkingData LightGBM baseline' if arm=='baseline' else 'Research-informed chronological validation selected LightGBM')+' '+r['plan_hash'][:10]
   else:description=f'Research transfer {j} {arm} '+m['sha256'][:10]
   matches=[x for x in rows if x.get('description','').strip()==description and x.get('fileName',x.get('filename','')).strip()==m['name']]
   if len(matches)==1:
    x=matches[0];info['scores'][arm]=dict(ref=x.get('ref'),status=x.get('status'),public=x.get('publicScore'),private=x.get('privateScore'),description=description)
   elif len(matches)>1:check(j+' '+arm+' leaderboard identity',False,'Ambiguous same description; reconcile refs manually')
  if same and 'baseline' in info['scores'] and 'selected' not in info['scores']:info['scores']['selected']=dict(info['scores']['baseline'],note='Identical file; not separately submitted')
  def numeric(x):
   try:v=float(x);return v if math.isfinite(v) else None
   except (ValueError,TypeError):return None
  complete=all(a in info['scores'] and str(info['scores'][a]['status']).upper().split('.')[-1]=='COMPLETE' and numeric(info['scores'][a]['private']) is not None for a in ('baseline','selected'))
  check(j+' submission manifest and selection',True,selected);check(j+' leaderboard evidence',complete,score_status)
  if complete and not same:info['private_improvement']=sign*(numeric(info['scores']['selected']['private'])-numeric(info['scores']['baseline']['private']))
  else:info['private_improvement']=None
  return info
 v=require(j+' engineering checks',eng)
 if v:engineering[j]=v
# Compact evidence ledger: do not infer universal effects from repeated fits or inspected tasks.
ledger=[]
def add(h,verdict,evidence,limit):ledger.append(dict(hypothesis=h,verdict=verdict,evidence=evidence,limitations=limit))
if 'confirmation' in reports:
 c=reports['confirmation'];q=c['selected_single_replication'];fresh=c['days']['2017-11-07'];add('Individual LLM selection beats structure-matched random','Supported in TalkingData',f"Nov7 selected-single AUC advantage {q['fresh_advantage']['mean']:+.6f}; {q['fresh_advantage']['wins']}/{q['fresh_advantage']['n']} paired groups; Spearman {q['spearman']:.3f}",'Shared features and data; selected subset; within-day retraining, not independent tasks.')
 add('Individual advantage translates into stacks','Not supported on TalkingData',f"Nov7 stack advantage {fresh['H1_stack']['mean']:+.6f}; {fresh['H1_stack']['wins']}/{fresh['H1_stack']['n']} wins",'Top-ranked stacks, not all adaptive search methods.')
 add('Cross-model pooling improves stacks','Suggestive',f"Nov7 mixed minus within {fresh['H2_stack']['difference']:+.6f}",'Four fixed mixtures, dependent pools.')
if 'mapping' in reports:
 q=reports['mapping']['contrasts']['semantic_effect'];add('Semantic names improve blind discovery','Supported on DEV census only',f"Hit-rate difference {q['mean_complete_block_difference']:+.3f}; descriptive interval {q['descriptive_block_bootstrap_95_interval']}",'Two fixed models, one census, repeated semantic proposals; no deployment gain implied.')
if 'synthetic' in reports:
 q=reports['synthetic']['primary_estimate'];add('Semantic effect generalizes','Inconclusive',f"Synthetic task mean {q['mean']:+.3f}; descriptive interval {q['task_bootstrap_descriptive_95_interval']}",'Eight synthetic tasks, not population-level evidence.')
add('Richer baselines attenuate individual advantage','Mixed; supported most clearly on IEEE','See all four paired contrasts in saturation table.','TD baseline AUC falls; Avazu attenuation reverses; Criteo effect near zero; conditional bootstrap, not independent significance.')
add('Consensus is universally superior','Not established','Consensus outcomes and comparison with random vary; IEEE selected consensus lost on private leaderboard.','Engineering uses adapted features and different baselines; baseline-selected tasks do not test candidate leaderboard counterfactuals.')
add('LLM improves practical leaderboard performance','Evaluate actual scored pairs only','See engineering score table.','No causal attribution to LLM if selected arm combines sources. No comparison for unsubmitted alternatives.')
# Publication gates deliberately require human review, never a self-certification.
manual=[('Leakage review','Trace target exclusion, time windows, label-independent sampling, per-fold encodings; historical full-window counts/next gaps are transductive; TD engineering uses unlabeled supplementary rows. Check target-derived raw IEEE fields and competition rules.'),('Criteo source provenance','Verify training mirror and row order against publisher or disclose uncertainty; original test checksum does not authenticate training order.'),('Methodological comparability','Document changing grammars, proxies, baseline feature widths vs actual AUC, repeated holdouts, sampled streams, feature budgets and model versions. No universal model rank or reasoning-effort claim.'),('Cost and statistics','Record fit seconds separately from unobserved LLM token cost, feature computation and queue time. No pooled p-values or independence claims.'),('Literature review','Compare prior automated feature engineering and LLM search studies; establish novelty without claiming first-ever.'),('Release hygiene','Review tracked paths for credentials, raw competition datasets, predictions, restricted data and private identifiers. Add license and reproducibility instructions; retain failure/repair notes.'),('Editorial review','Review figures/tables and final claims; update README only after the above; commit evidence and tag release manually.')]
report=dict(status='review_required',generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),git_head=cmd(['git','rev-parse','HEAD'])[1].strip(),checks=checks,sources=sources,saturation=satrows,prediction_utilization=util,criteo_diagnostic=diag,engineering=engineering,hypotheses=ledger,manual_tasks=[dict(task=a,detail=b) for a,b in manual]);dump(O/'audit.json',report)
def fmt(v):return 'n/a' if v is None else f'{v:+.6f}'
def esc(s):return str(s).replace('|','\\|').replace('\n',' ')
lines=['# Final project audit','',f"Generated {report['generated_utc']}; Git {report['git_head']}",'','**Research expansion stopped. Publication requires manual review.**','','## Saturation (held-out AUC contrasts)','', '| Dataset | L0 baseline | L3 baseline | L0 single advantage | L3 single advantage | L3 stack advantage | L3-L0 attenuation | Conditional interval |','|---|---:|---:|---:|---:|---:|---:|---|']
for v in satrows:lines.append('| '+ ' | '.join([v['dataset'],f"{v['baseline_L0']:.6f}",f"{v['baseline_L3']:.6f}",fmt(v['single_L0']),fmt(v['single_L3']),fmt(v['stack_L3']),fmt(v['attenuation']),str(v['attenuation_interval'])])+' |')
lines+=['',f"Actual fit count: {sum(v['fits'] for v in satrows)}; recorded fit seconds: {sum(v['fit_seconds'] for v in satrows):.1f}. Excludes LLM inference and feature computation.",'','## Prediction diversity (validation single-feature fits)','', '| Dataset | Level | Candidates | Unique prediction hashes | Largest identical group | Exact baseline matches |','|---|---|---:|---:|---:|---:|']
for j,levels in util.items():
 for l,v in levels.items():lines.append(f"| {j} | {l} | {v['candidates']} | {v['unique_single_predictions']} | {v['largest_identical_group']} | {v['exact_baseline_predictions']} |")
if diag:
 lines+=['','### Criteo utilization follow-up','',f"Distinct candidate training columns: {diag['unique_training_columns']}/{diag['features']}; constant columns: {diag['constant_training_columns']}.",'','| Level | Column fraction | Single candidates used / tested | Candidate splits in 3-feature fit |','|---|---:|---:|---:|']
 for l in ('L1','L2','L3'):
  for frac in (.85,1.):
   ff=[f for f in diag['fits'] if f['level']==l and f['feature_fraction']==frac];singles=[f for f in ff if len(f['ids'])==1];stacks=[f for f in ff if len(f['ids'])==3]
   used=sum(sum(f['candidate_splits'].values())>0 for f in singles);st=sum(sum(f['candidate_splits'].values()) for f in stacks)
   lines.append(f'| {l} | {frac:.2f} | {used}/{len(singles)} | {st} |')
 lines+=['','Only three selected candidate features were tested for actual tree splits; all 64 were checked for training-column diversity. Validation-only follow-up, not a new held-out result. Retain the diversity flag for interpretation.']
lines+=['','Identical prediction vectors cannot alone distinguish redundant columns from non-use by the fitted model. The optional diagnostic reports actual split counts with and without column subsampling.','','## Engineering outcomes (positive improvement = better)','', '| Dataset | Metric | Selected | Validation improvement | Holdout improvement | Private baseline | Private selected | Private improvement |','|---|---|---|---:|---:|---:|---:|---:|']
for j,v in engineering.items():
 b=v['scores'].get('baseline',{}).get('private','pending');s=v['scores'].get('selected',{}).get('private','pending');lines.append(f"| {j} | {v['metric']} | {v['selected']} | {fmt(v['validation_improvement'])} | {fmt(v['holdout_improvement'])} | {b} | {s} | {fmt(v['private_improvement'])} |")
lines+=['','Identical files are not separate submissions. Unsubmitted candidates have unknown leaderboard performance.','','## Claim ledger','', '| Hypothesis | Assessment | Evidence | Limitation |','|---|---|---|---|']
for h in ledger:lines.append('| '+' | '.join(esc(h[k]) for k in ('hypothesis','verdict','evidence','limitations'))+' |')
lines+=['','## Automated checks','', '| Check | Status | Detail |','|---|---|---|']
for c in checks:lines.append('| '+' | '.join(esc(c[k]) for k in ('check','status','detail'))+' |')
lines+=['','## Manual closure checklist','']+[f'- [ ] **{a}:** {b}' for a,b in manual]
lines+=['','## Approved scope for draft conclusion','','LLM-proposed features can outperform structure-matched random candidates individually in some settings. This does not reliably translate into better stacks or stronger competition models. Baseline richness is a plausible moderator, not a universal or established causal mechanism.','']
# Export publication inputs without a plotting-library dependency. No README mutation.
with (O/'saturation_summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(satrows[0]));w.writeheader();w.writerows(satrows)
# Minimal vector plot, all four datasets; descriptive intervals on the primary contrast.
from xml.sax.saxutils import escape
W,H=850,325;left,right=235,795;lo=min([-.0002]+[v['attenuation_interval'][0] if v['attenuation_interval'] else v['attenuation'] for v in satrows]);hi=max([.0002]+[v['attenuation_interval'][1] if v['attenuation_interval'] else v['attenuation'] for v in satrows]);pad=(hi-lo)*.1;lo-=pad;hi+=pad
xx=lambda v:left+(right-left)*(v-lo)/(hi-lo)
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<g font-family="Arial,sans-serif" font-size="13" fill="#202020">','<text x="24" y="30" font-size="19" font-weight="bold">Change in individual LLM advantage (L3 − L0)</text>','<text x="24" y="52">Held-out AUC; paired conditional block intervals where available</text>',f'<line x1="{xx(0):.2f}" y1="70" x2="{xx(0):.2f}" y2="255" stroke="#888" stroke-dasharray="4 4"/>']
for i,v in enumerate(satrows):
 y=88+43*i;svg.append(f'<text x="24" y="{y+4}">{escape(v["dataset"])}  {v["attenuation"]:+.6f}</text>');ci=v['attenuation_interval']
 if ci:svg.append(f'<line x1="{xx(ci[0]):.2f}" y1="{y}" x2="{xx(ci[1]):.2f}" y2="{y}" stroke="#315d83" stroke-width="2"/>')
 svg.append(f'<circle cx="{xx(v["attenuation"]):.2f}" cy="{y}" r="5" fill="#315d83"/>')
svg.extend([f'<line x1="{left}" y1="255" x2="{right}" y2="255" stroke="#333"/>',f'<text x="{left}" y="276">{lo:+.4f}</text>',f'<text x="{xx(0):.2f}" y="276" text-anchor="middle">0</text>',f'<text x="{right}" y="276" text-anchor="end">{hi:+.4f}</text>','<text x="24" y="305" font-size="12">Avazu: no interval (three temporal blocks). Conditional on fitted models, not across tasks.</text>','</g></svg>']);(O/'attenuation.svg').write_text('\n'.join(svg))
(O/'FINAL_REVIEW.md').write_text('\n'.join(lines));print('Audit:' ,O/'audit.json');print('Review:',O/'FINAL_REVIEW.md');print('Blocked:',sum(c['status']=='BLOCKED' for c in checks),'review:',sum(c['status']=='REVIEW' for c in checks));print('README and Git untouched.');sys.exit(1 if any(c['status']=='BLOCKED' for c in checks) else 0)
PY
