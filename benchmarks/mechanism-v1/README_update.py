import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; P=ROOT/'README.md'; OLD=ROOT/'results/night-replication-v1/report.json'; NEW=ROOT/'results/mechanism-v1/report.json'
start='<!-- mechanism-v1:start -->';end='<!-- mechanism-v1:end -->'
mode=sys.argv[1];old=json.loads(OLD.read_text());assert old['status']=='complete';x=[start,'## Evidence ledger and mechanism follow-up','', 'Results below compare LLM candidate pools with equal-size structure-matched random pools. Effects are descriptive held-out AUC differences, not independent repeated experiments.','', '| Dataset | Top-ranked stack advantage | MMR stack advantage |','|---|---:|---:|']
for k,v in old['jobs'].items():
    c=v['contrasts'];x.append(f"| {k} | {c['top_advantage']['mean']:+.6f} | {c['mmr_advantage']['mean']:+.6f} |")
x+=['','Correlation-based redundancy reduction did not recover the relative LLM advantage. The transfer experiment used restricted schemas, and its baselines were not competitive leaderboard models. Both TalkingData days and the IEEE test fold are previously inspected. The synthetic experiments establish no general causal mechanism.','','Next protocol: [baseline saturation and conditional utility](benchmarks/mechanism-v1/PROTOCOL.md).']
if mode=='results':
    r=json.loads(NEW.read_text());assert r['status']=='complete';x+=['','### Mechanism follow-up (frozen protocol)','', '| Dataset | Weak base | Rich base | Rich top LLM advantage | Rich conditional LLM advantage | Conditional difference-in-differences |','|---|---:|---:|---:|---:|---:|']
    for k,v in r['jobs'].items():
        b=v['baselines'];c=v['contrasts'];x.append(f"| {k} | {sum(b['weak'].values())/2:.6f} | {sum(b['rich'].values())/2:.6f} | {c['rich_top']['mean']:+.6f} | {c['rich_conditional']['mean']:+.6f} | {c['conditional_did']['mean']:+.6f} |")
    x+=['','Avazu Oct28-30 is newly evaluated in this project, assuming no earlier inspection elsewhere. TD/IEEE reuse inspected folds. Two seeds are sensitivity only; conditional selection uses extra fits. See [complete report](results/mechanism-v1/report.json) for negative findings, baseline saturation, time-block diagnostics and fit costs. No claim of statistical significance or leaderboard superiority.']
else:assert mode=='plan';x+=['','Status: planned; no outcomes yet.']
x.append(end);text=P.read_text();section='\n'.join(x)+'\n'
if start in text:
    assert text.count(start)==text.count(end)==1;a=text.index(start);b=text.index(end,a)+len(end);text=text[:a]+section.rstrip('\n')+text[b:]
else:text=text.rstrip()+'\n\n'+section
P.write_text(text)
