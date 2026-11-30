import json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2];P=R/'README.md';p=R/'results/mechanism-v1/report.json';r=json.loads(p.read_text());assert r['status']=='complete'
s='<!-- saturation-v1:start -->';e='<!-- saturation-v1:end -->';x=[s,'## Baseline saturation: evidence and confirmation','', 'The mechanism experiment reduced the individual-feature advantage under richer baselines. This is descriptive evidence, not proof of a universal mechanism. The earlier conditional selection method used extra fits; earlier two-seed results were identical.','', '| Dataset | Weak individual advantage (validation) | Rich individual advantage (validation) | Rich conditional stack advantage (test) |','|---|---:|---:|---:|']
for k,v in r['jobs'].items():
    z=v['single_diagnostics'];x.append(f"| {k} | {z['weak_single_advantage']['mean']:+.6f} | {z['rich_single_advantage']['mean']:+.6f} | {v['contrasts']['rich_conditional']['mean']:+.6f} |")
x+=['','See [frozen protocol](benchmarks/saturation-v1/PROTOCOL.md). The follow-up excludes exact baseline duplicates, uses strictly prior-event statistics, tests four nested baselines and records conditional temporal-block uncertainty and CPU fit costs. Criteo is the only new dataset; other periods were previously inspected. No claims of independent tasks, dollar superiority or leaderboard competitiveness.']
if sys.argv[1]=='results':
    a=json.loads((R/'results/saturation-v1/report.json').read_text());assert a['status']=='complete';x+=['','### Frozen saturation experiment results','', '| Dataset | L0 single advantage | L3 single advantage | L3-L0 attenuation | L3 reranked stack advantage | L3 heuristic contrast |','|---|---:|---:|---:|---:|---:|']
    for k,v in a['jobs'].items():
        l=v['levels'];x.append(f"| {k} | {l['L0']['fixed_single_advantage']['mean']:+.6f} | {l['L3']['fixed_single_advantage']['mean']:+.6f} | {v['primary_attenuation']['mean']:+.6f} | {l['L3']['reranked_stack_advantage']['mean']:+.6f} | {l['L3']['reranked_vs_heuristic']['mean']:+.6f} |")
    x+=['','Full [report](results/saturation-v1/report.json) includes paired contrasts, baseline performance, conditional block-bootstrap intervals, seed audit and fit costs. Intervals are conditional descriptive uncertainty, not independent task-level inference. The candidate grammar and sampled-stream features differ from previous studies.']
else:assert sys.argv[1]=='plan';x+=['','Status: frozen protocol, results pending.']
x.append(e);t=P.read_text();new='\n'.join(x)
if s in t:assert t.count(s)==t.count(e)==1;t=t[:t.index(s)]+new+t[t.index(e)+len(e):]
else:t=t.rstrip()+'\n\n'+new+'\n'
P.write_text(t)
