#!/usr/bin/env bash
set -euo pipefail
# Offline, read-only with respect to existing research, Git and README.
cd "${REPO:-$HOME/AAA_GHUB/blind-feature-discovery}"
python3 - "$@" <<'PY'
import csv, hashlib, html, io, json, os, re, subprocess, sys
from pathlib import Path
from collections import Counter
root=Path.cwd(); audit=root/'results/final-audit-v1/audit.json'; out=root/'results/publication-review-v1'
if not audit.is_file(): sys.exit('Missing final audit. Run bash run_final_audit_v2.sh audit first.')
a=json.loads(audit.read_text()); checks=Counter(x['status'] for x in a['checks'])
if checks['BLOCKED']: sys.exit('Final audit still has blocked checks; resolve these first.')
if set(a['engineering'])!={'td','avazu','ieee','criteo'}: sys.exit('Missing competition results')
for j,e in a['engineering'].items():
    for arm in ('baseline','selected'):
        s=e['scores'][arm]
        if not s.get('private') or not s.get('status','').endswith('COMPLETE'): sys.exit(f'Incomplete score: {j}/{arm}')
if not a.get('criteo_diagnostic'): sys.exit('Missing diagnostic')
out.mkdir(parents=True,exist_ok=True)
def write(name,s):
    p=out/name; t=p.with_suffix(p.suffix+'.tmp');t.write_text(s,encoding='utf-8');t.replace(p)
def dump(name,obj): write(name,json.dumps(obj,indent=2,sort_keys=True)+'\n')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def git(*args):
    return subprocess.check_output(['git',*args],cwd=root).decode('utf-8',errors='replace')
def table(headers,rows):
    def cell(x):return str(x).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(cell,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(cell,r))+' |' for r in rows])+'\n'
def fmt(v): return 'n/a' if v is None else f'{v:+.6f}'
def f6(v):return f'{float(v):.6f}'
order=['td','avazu','ieee','criteo']; names={'td':'TalkingData','avazu':'Avazu','ieee':'IEEE-CIS','criteo':'Criteo'}
# Revalidate exact audited sources, including predictions. Do not copy raw files.
source_rows=[]
for path,expected in sorted(a['sources'].items()):
    p=(root/path).resolve()
    if not p.is_relative_to(root): sys.exit('Unsafe path in audit')
    actual=sha(p) if p.is_file() else None
    source_rows.append(dict(path=path,status='MATCH' if actual==expected else 'MISSING' if actual is None else 'CHANGED',expected_sha256=expected,actual_sha256=actual))
dump('source_verification.json',source_rows)
# Read-only Git hygiene: list paths, never print suspected secret values or remotes.
tracked=git('ls-files','-z').split('\0'); tracked=[p for p in tracked if p]
head=git('rev-parse','HEAD').strip(); dirty=bool(git('status','--porcelain','--untracked-files=no').strip())
risks=[]
for rel in tracked:
    p=root/rel; low=rel.lower(); name=p.name.lower(); reasons=[]
    if re.search(r'(^|/)(\.env(?:\..*)?|kaggle\.json|credentials?\.json|id_rsa|id_ed25519|\.netrc|.*\.(?:pem|key|p12))$',low) and not name.endswith(('.example','.sample')): reasons.append('credential-like filename')
    if re.search(r'(^|/)(submission[^/]*\.csv(?:\.gz)?|train(?:_transaction|_identity)?\.(?:csv|txt|gz|parquet|zip)|test(?:_transaction|_identity|_supplement)?\.(?:csv|txt|gz|parquet|zip)|.*\.parquet)$',low):reasons.append('possible competition data/predictions')
    if p.is_file() and p.stat().st_size>10*1024*1024:reasons.append('tracked file >10 MiB')
    if p.is_file() and not p.is_symlink() and p.stat().st_size<2*1024*1024 and p.suffix.lower() in {'.py','.sh','.json','.md','.txt','.yaml','.yml','.toml','.ini','.cfg'}:
        try: lines=p.read_text(errors='replace').splitlines()
        except OSError:lines=[]
        patterns=[r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',r'\b(?:ghp_|github_pat_|sk-proj-|AKIA)[A-Za-z0-9_\-]{20,}',r'(?i)\b(?:api[_-]?key|access[_-]?token|password|secret[_-]?key)\s*[:=]\s*[\"\'][A-Za-z0-9_\-]{20,}[\"\']']
        for i,line in enumerate(lines,1):
            if any(re.search(pat,line) for pat in patterns):reasons.append(f'possible secret at line {i}; value omitted')
    if reasons:risks.append(dict(path=rel,reasons=reasons))
dump('release_hygiene.json',dict(git_head=head,tracked_dirty=dirty,tracked_count=len(tracked),flags=risks,scope='Current tracked working-tree files only. Not a history scan or a guarantee of no credentials. Untracked files must be reviewed before staging.'))
# Relevant implementation locations; no source is changed and no worker is imported.
patterns={
 'saturation-v1':r'^def (prior|gap|sample_read|load|evaluate)\(|d\.pop\([\"\'](?:is_attributed|isFraud|click)[\"\']\)|small=d\[KEYS|sealed|source_train_sha256',
 'td-submission-v1':r'^def (load_train|make_matrix|compute|workflow|metrics)\(|is_attributed|selection.*locked_before_holdout|test_context|supplement_audit',
 'transfer-submission-v1':r'^def (read_train|indices|fit_map|apply_map|workflow|preflight)\(|ref=fold\[0\]|ix=np.concatenate\(fold\[1:\]\)|d\.pop\(target\)|selection_sealed|criteo_train_sha|test_verified',
 'mechanism-v1':r'^def (load|compute|fit|prior|evaluate)\(|isFraud|is_attributed|holdout|case.control',
 'night-replication-v1':r'^def (load|compute|fit|prior|evaluate)\(|isFraud|is_attributed|holdout',
}
loc=[]
for phase,pattern in patterns.items():
    b=root/'benchmarks'/phase
    files=sorted(p for p in b.glob('worker*.py') if p.is_file())
    for p in files:
        matches=[i for i,line in enumerate(p.read_text(errors='replace').splitlines(),1) if re.search(pattern,line)]
        loc.append((str(p.relative_to(root)),sha(p),', '.join(map(str,matches[:100])) or 'none found'))
# Findings derived from supplied audit and inspection of the supplied worker generators.
leak='''# Leakage and provenance review (pre-publication)

Status: preliminary code review; manual sign-off required. Passing hashes, split checks and selection replay do not establish that the datasets are free of unavailable predictors. This document distinguishes observed controls from residual risks.

| Scope | Observed design | Residual risk / required disclosure |
|---|---|---|
| Historical TalkingData census | Full-window count/distinct and next-event time gaps | Batch/transductive features, not online features. Do not combine numerical results with changed grammars as if identical. |
| Blind discovery and confirmation | Prior counts and shifted identifiers in the expanded grammar; next lags excluded in confirmation | Full-day identifier codebook, numeric ID rolls, historical negative subsampling; within-day retraining. Nov7 fresh only at original opening. |
| Saturation | Target separated from feature matrix; label-blind sampling; ordered events; strict prior counts, distinct counts, previous distinct-time gaps; same-time ties excluded; frozen selection replay | Features use sampled event streams, not complete production history. Full-file label-free coding and unknown raw-field provenance remain limitations. TD, Avazu and IEEE holdouts were previously inspected. |
| IEEE | Left-joined identity and transaction fields; explicit `isFraud` and transaction-ID exclusion in saturation | Raw engineered V/D/C and identity fields have unknown point-in-time semantics. Cannot independently certify raw-feature provenance. No production causality claim. |
| Transfer engineering | Earlier disjoint reference block for frequency/distinct maps and smoothed label rates; subsequent train/validation/holdout blocks; selection on validation | Different feature semantics from controlled experiments; hashing collisions, distribution drift and unknown raw-feature availability. No leaderboard counterfactual for unsubmitted arms. |
| TalkingData engineering | Hour-reset aggregation before negative subsampling; validation-locked choice; optional unlabeled test-supplement multiset matching | Full-hour counts and future gaps are transductive; supplementary input is not a real-time deployment setting. Check actual competition rules for permitted inputs. |
| Criteo | Row-position split because timestamps are absent; training mirror hash checked across phases | Publisher equivalence and original chronological row order not independently established. Refer to ordered-row splits, not verified chronological splits. |

## Required human checks

- Inspect the executed worker sources and repair notes against the frozen manifest, not just the generator scripts.
- Confirm target exclusion and timestamp availability for each dataset; inspect IEEE raw field descriptions and allowed test-supplement usage.
- Verify original Criteo training bytes/order against the publisher if obtainable; otherwise retain the explicit uncertainty. Test checksum is not evidence of training provenance.
- Confirm all previously inspected holdouts are labeled exploratory in the article. No new experiment is required by this checklist unless a material defect is found.

## Code navigation (line numbers in current local files)

'''+table(['File','SHA-256','Relevant lines (navigation only)'],loc)
# Retrieve actual provenance metadata if present; never expose absolute paths or IDs.
crp=root/'results/transfer-submission-v1/criteo/submission_report.json'
prov={}
if crp.is_file():
    src=json.loads(crp.read_text()).get('source',{})
    prov={k:v for k,v in src.items() if isinstance(v,(str,bool,int)) and ('sha' in k.lower() or 'md5' in k.lower() or 'verified' in k.lower())}
leak+='\n## Recorded Criteo source metadata\n\n'+('```json\n'+json.dumps(prov,indent=2)+'\n```\n' if prov else 'No source checksum metadata extracted; consult the submission report.\n')
write('LEAKAGE_AND_PROVENANCE.md',leak)
write('RELATED_WORK.md','''# Related work: initial literature review

Checked 2026-12-01. This is a focused review of relevant primary publication pages and abstracts, not a systematic review or full-text replication. Do not claim first-ever results. Read the papers in full before submitting to a journal.

| Work | What it studies | Relationship to this project |
|---|---|---|
| Katz, Shin & Song (2016), [ExploreKit](https://dblp.org/rec/conf/icdm/KatzSS16.html) | Automated construction and learned selection of feature candidates. | Classical precedent for separating proposal and selection. |
| Zhang et al. (2023), [OpenFE](https://proceedings.mlr.press/v202/zhang23ay.html) | Feature boosting and two-stage pruning for incremental feature utility. | Important comparator for conditional utility and redundancy. Not implemented head-to-head here. |
| Hollmann et al. (2023), [CAAFE](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8c2df4c35cdbee764ebb9e9d0acd5197-Abstract-Conference.html) | LLM-generated, context-aware feature code with iterative evaluation. | Semantic prompting is already established; this study examines blinded, grammar-constrained selection and a semantic-name contrast. |
| Han et al. (2024), [FeatLLM](https://proceedings.mlr.press/v235/han24f.html) | LLM-created features for few-shot tabular prediction. | Different data regime and feature family; not a direct benchmark comparison. |
| Lim & Yoon (2025), [Multi-level Diagnosis and Evaluation for Robust Tabular Feature Engineering with Large Language Models](https://aclanthology.org/2025.findings-emnlp.249/) | Evaluates variability and robustness of generated features across datasets. | Directly relevant to reliability; avoid claiming robustness evaluation itself is novel. |
| Abhyankar et al. (2026), [LLM-FE](https://openreview.net/forum?id=qvI35hkpOO), [project](https://scientific-discovery.github.io/llm-fe/) | Evolutionary program search with LLM proposals and data-driven feedback. | Our fixed-pool study does not test the full power of adaptive program search. |
| Barlier & Škrli (2026), [LLMs as Feature Engineers for Text-and-Tabular Prediction](https://arxiv.org/abs/2609.21894) (preprint) | Feedback-guided semantic feature extraction from text and tabular data. | Broader search and different modalities; does not establish a like-for-like comparison. |

## Defensible positioning

An empirical stress test of whether individual feature-selection advantages survive joint model fitting, baseline expansion, and practical validation gates, using fixed proposal pools and structure-matched random controls. The exact combination of anonymization, a constrained feature census, selection replay and baseline ladders is the contribution to emphasize, without asserting priority or state-of-the-art performance.

## Remaining literature task

Read the full texts, compare evaluation budgets and baseline definitions, and search for studies on random-search controls, marginal vs conditional feature utility, feature-selection bias, and benchmark contamination. The present study does not directly compare against OpenFE, CAAFE, FeatLLM or LLM-FE implementations; literature results are not comparable scores.
''')
rows=[];validrows=[]
for j in order:
    e=a['engineering'][j]; b=e['scores']['baseline']; s=e['scores']['selected'];rows.append([names[j],e['metric'],e['selected'],b['public'],b['private'],s['private'] if not e['identical_submission_files'] else 'not separately submitted',fmt(e['private_improvement'])]);
    base=e['validation']['baseline'][e['metric']];higher=e['metric']=='auc';
    alt=[(k,v[e['metric']]) for k,v in e['validation'].items() if k not in ('raw','baseline')]; k,v=max(alt,key=lambda kv:kv[1] if higher else -kv[1]);validrows.append([names[j],k,fmt(v-base if higher else base-v),e['selected']])
sat=a['saturation']; satrows=[[names[r['dataset']],f6(r['baseline_L0']),f6(r['baseline_L3']),fmt(r['single_L0']),fmt(r['single_L3']),fmt(r['stack_L3']),fmt(r['attenuation']),str(r['attenuation_interval'])] for r in sat]
fitn=sum(r['fits'] for r in sat);seconds=sum(r['fit_seconds'] for r in sat)
summary='''# Publication evidence summary

**Proposed title:** When Better Features Fail to Build Better Models: A Stress Test of LLM-Guided Feature Engineering

**Main conclusion:** Within the tested grammar and fixed proposal pools, LLMs sometimes outperform structure-matched random search in individual feature selection. The advantage does not consistently survive joint fitting, richer feature sets or practical selection gates. This is not a claim that LLMs universally fail at feature engineering.

## Controlled experiment: saturation

Positive contrasts favor LLM over structure-matched random search. L0/L3 individual scores use the fixed L0-selected top three; L3 stack is reranked. Intervals are conditional block-bootstrap intervals for the attenuation contrast, not independent task-level confidence intervals.

'''+table(['Dataset','L0 baseline AUC','L3 baseline AUC','L0 single','L3 single','L3 stack','L3-L0','Conditional interval'],satrows)+f'''\n{fitn:,} saturation fits, {seconds:,.1f} recorded fit seconds ({seconds/3600:.2f} summed fit hours). This excludes feature computation, data transfer, LLM inference and queue time. Not a dollar-cost or speedup claim.\n\n## Hypothesis ledger\n\n'''+table(['Hypothesis','Verdict','Evidence','Limitation'],[[h['hypothesis'],h['verdict'],h['evidence'],h['limitations']] for h in a['hypotheses']])+'''\n## Engineering evaluation (separate from controlled research)\n\n'''+table(['Dataset','Metric','Selected','Baseline public','Baseline private','Selected private','Private improvement'],rows)+'''\nPrivate improvement is signed so positive is better. Baseline-only submissions do not establish how unsubmitted alternatives would score. IEEE consensus is not necessarily a pure LLM arm.\n\n### Best alternative on validation, before the selection gate\n\n'''+table(['Dataset','Best alternative','Validation gain','Final selection'],validrows)+'''\nThis distinguishes a subthreshold positive validation result from a genuinely negative one. Do not infer the best alternative's private score.\n\n## Interpretation of Criteo\n\n61/64 candidate columns were distinct; no columns were constant. Three tested candidates produced zero splits individually or jointly at L1-L3, with feature_fraction 0.85 and 1.0. At fraction 1.0 the tested candidates reproduce baseline predictions. With subsampling enabled, unused columns can still change baseline feature sampling and hence predictions. The diagnostic is validation-only; it does not demonstrate that all 64 candidates are irrelevant.\n\n## Statistical scope\n\nEight proposal groups and four datasets do not provide thousands of independent replications. Reused pools and holdouts, different task families, conditional uncertainty and limited grammar prevent general population-level inference. L3 is richer in columns but not always stronger in AUC (especially TalkingData). IEEE provides the clearest attenuation evidence; Avazu reverses the pattern and Criteo is near zero. No equivalence or causal mechanism is established.\n'''
write('EVIDENCE_SUMMARY.md',summary)
# CSV with underlying numbers for independently reproducible figures.
buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=['dataset','baseline_L0','baseline_L3','single_L0','single_L3','stack_L3','attenuation','interval_low','interval_high','fits','fit_seconds']);w.writeheader()
for r in sat:
    z={k:r[k] for k in w.fieldnames if k in r}; iv=r['attenuation_interval'] or [None,None];z.update(interval_low=iv[0],interval_high=iv[1]);w.writerow(z)
write('saturation.csv',buf.getvalue())
# SVG charts: no plotting dependency, shared zero line, explicit units.
def svg_plot(name,title,subtitle,series,keys,interval=False):
    W,H=1000,400; left,right=155,965; top=106; bottom=310
    vals=[r[k] for r in sat for k in keys]+[0.]
    if interval: vals += [v for r in sat for v in (r['attenuation_interval'] or [])]
    bound=max(abs(min(vals)),abs(max(vals)))*1.12; x=lambda v:left+(v+bound)/(2*bound)*(right-left)
    E=lambda s:html.escape(str(s)); colors=['#3569a4','#bd6731','#2c8979']; parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>','<g font-family="Arial,sans-serif" fill="#192d40">',f'<text x="24" y="32" font-size="24" font-weight="bold">{E(title)}</text>',f'<text x="24" y="57" font-size="14">{E(subtitle)}</text>']
    for i,(label,k) in enumerate(zip(series,keys)):
        xx=28+i*305;parts +=[f'<rect x="{xx}" y="73" width="14" height="14" fill="{colors[i]}"/>',f'<text x="{xx+20}" y="85" font-size="13">{E(label)}</text>']
    for i in range(-2,3):
        val=bound*i/2; xx=x(val);parts +=[f'<line x1="{xx}" y1="{top}" x2="{xx}" y2="{bottom+8}" stroke="{"#566577" if i==0 else "#e4e9ef"}"/>',f'<text x="{xx}" y="{bottom+30}" font-size="12" text-anchor="middle">{val:+.4f}</text>']
    for row,r in enumerate(sat):
        y=top+26+row*48;parts.append(f'<text x="24" y="{y+4}" font-size="15">{E(names[r["dataset"]])}</text>')
        for i,k in enumerate(keys):
            yy=y+(i-(len(keys)-1)/2)*12; v=r[k];xx=x(v)
            if interval:
                iv=r['attenuation_interval'];
                if iv:
                    parts.append(f'<line x1="{x(iv[0])}" y1="{yy}" x2="{x(iv[1])}" y2="{yy}" stroke="{colors[i]}" stroke-width="2"/>')
                    for end in iv:parts.append(f'<line x1="{x(end)}" y1="{yy-5}" x2="{x(end)}" y2="{yy+5}" stroke="{colors[i]}"/>')
                parts.append(f'<circle cx="{xx}" cy="{yy}" r="5" fill="{colors[i]}"/>')
                if not iv:parts.append(f'<text x="{xx+10}" y="{yy-8}" font-size="11">interval unavailable</text>')
            else:parts.append(f'<rect x="{min(x(0),xx)}" y="{yy-4}" width="{max(1,abs(xx-x(0)))}" height="8" fill="{colors[i]}"/>')
    parts +=[f'<text x="{(left+right)/2}" y="{bottom+53}" font-size="14" text-anchor="middle">AUC difference (LLM minus matched random)</text>','<text x="24" y="390" font-size="11">Conditional on fixed proposal pools, dataset splits and fitted models. No pooled significance claim.</text>','</g></svg>'];write(name,'\n'.join(parts)+'\n')
svg_plot('feature_vs_stack.svg','Individual feature gains do not reliably survive stacking','Held-out saturation results; higher values favor LLM proposals',['L0 fixed singles','L3 fixed singles','L3 reranked stack'],['single_L0','single_L3','stack_L3'])
svg_plot('attenuation.svg','Baseline expansion has heterogeneous effects','L3 minus L0 change in fixed-single advantage; conditional 95% intervals where available',['Attenuation contrast'],['attenuation'],True)
write('REPRODUCIBILITY.md','''# Reproducibility and release instructions

The results are frozen; do not rerun searches to select a favorable outcome. The audited source files are identified by `source_verification.json`. The final audit and stage protocols are the source of truth.

1. Clone the repository and obtain each competition's data via its authorized source. Do not redistribute raw competition data or submission files.
2. Record Python, Kaggle CLI, LightGBM, pandas and NumPy versions; use the versions in worker journals where recorded. No exact dependency lock was verified by this script.
3. Review the frozen protocols under `benchmarks/`, including the confirmation, mapping, mechanism and saturation plans. Original LLM inference may not be reproducible bit-for-bit because hosted models can change; frozen proposal pools allow downstream replay.
4. From the project root, run `bash run_final_audit_v2.sh audit` to regenerate the audit (queries Kaggle scores), then `bash run_publication_review.sh` to regenerate these notes, tables and figures without new remote execution.
5. Review the final report, source checksums, repaired worker versions, tracked-file flags and the manual review checklist. Do not blindly stage all files.
6. Choose a license only for code you have rights to publish; verify competition terms and third-party licenses separately. Use an explicit allowlist to stage reviewed artifacts; tag only after review.

No new fitting, Kaggle pushes, submissions, or Git mutations are performed by the publication-review script.
''')
# Never mark manual items as passed or overwrite a user's sign-off file.
checklist='''# Final manual sign-off (before README)

Automated audit: '''+str(dict(checks))+f'''. Source snapshot: {sum(r['status']=='MATCH' for r in source_rows)}/{len(source_rows)} matches. Tracked working tree dirty: {dirty}. Git HEAD matches audited HEAD: {head==a['git_head']}. Hygiene flags: {len(risks)} (heuristic; manually review).

'''+ '\n'.join(f'- [ ] **{t["task"]}:** {t["detail"]}' for t in a['manual_tasks'])+'''\n\n- [ ] Review Criteo non-use interpretation (three tested features only), and distinguish baseline-selected submissions from failed leaderboard comparisons.\n- [ ] Check `source_verification.json`, `release_hygiene.json`, `LEAKAGE_AND_PROVENANCE.md`, `RELATED_WORK.md`, `EVIDENCE_SUMMARY.md`, both SVG figures and `REPRODUCIBILITY.md`.\n- [ ] Verify source code and data release permissions; no secrets or restricted datasets in Git history or newly staged files.\n\nReviewer: ______\nDate: ______\nUnresolved limitations accepted for publication: ______\n'''
write('REVIEW_CHECKLIST.md',checklist)
if not (out/'SIGNOFF.md').exists():write('SIGNOFF.md',checklist)
print('Publication pack:',out)
print('Audit:',dict(checks),'Source mismatches:',sum(r['status']!='MATCH' for r in source_rows),'Hygiene flags:',len(risks))
print('README, Git and research results unchanged. Review SIGNOFF.md manually.')
if any(r['status']!='MATCH' for r in source_rows):sys.exit('Source verification incomplete; inspect source_verification.json before release.')
PY
