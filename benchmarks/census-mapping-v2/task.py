# %%
import json, random
from pathlib import Path
import kaggle_benchmarks as kbench

BUDGET=30
REPS=10
KEYS=['c0','c1','c2','c3','c4']
ROLES=dict(zip(KEYS,['IP','app','device','OS','channel']))
ARMS=('canonical_blind','renamed_blind','renamed_semantic')
PROMPT='''You are an applied ML feature-engineering researcher. Propose exactly 30 distinct features, in descending order of expected predictive utility, for binary post-click conversion prediction. No labels, metrics, previous proposals, external data or lookup tables are available. Rows are chronologically ordered; the complete eight-hour window of unlabeled covariates is available. Features will be evaluated on a chronological split. The identifier values are categorical and their numeric encodings have no meaning.
COLUMN_INFO
Use only these JSON object schemas (K is a list of 1-4 distinct column names; T is one column outside K):
{"op":"count","keys":K}: full-window number of rows with those keys.
{"op":"nunique","keys":K,"target":T}: full-window distinct target count within group.
{"op":"cumcount","keys":K}: number of preceding rows in group (zero based).
{"op":"lag","keys":K,"k":1,"dir":"prev"}: seconds to kth previous or next event in group; k in {1,2,3}, dir in {prev,next}; missing if no such event.
{"op":"roll","keys":K,"w":60}: prior event count in group during w seconds; w in {60,600,3600}.
Full-window counts and next lags are permitted under this batch setting. No ratios, nested expressions, extra fields, or duplicate features. Optimize utility and diversity. No operation quotas. Return only JSON {"features":[...]} with 30 feature objects, not strings or explanations.'''

def design():
    rng=random.Random(650031)
    for rep in range(REPS):
        aliases=['id_a','id_b','id_c','id_d','id_e']; rng.shuffle(aliases)
        renamed=dict(zip(KEYS,aliases)); renamed['h']='h'
        identity={k:k for k in KEYS+['h']}
        order=KEYS[:]; rng.shuffle(order)
        arms=list(ARMS); rng.shuffle(arms)
        for arm in arms:
            mp=identity if arm=='canonical_blind' else renamed
            info='Columns '+', '.join(mp[k] for k in order)+' are categorical identifiers; h is the hour index (0-7). '
            if arm=='renamed_semantic':
                info+='Identifier roles: '+', '.join(mp[k]+' = '+ROLES[k] for k in order)+'.'
            else: info+='Their real-world roles are unknown.'
            prompt=PROMPT.replace('COLUMN_INFO',info)+f'\nTrial identifier: {rep+1:02d}. This identifier has no predictive meaning.'
            yield {'rep':rep,'arm':arm,'mapping':mp.copy(),'prompt':prompt}

# %%
@kbench.task(name='blind-census-mapping-v2')
def pilot(llm) -> float:
    rows=[]; good=0; path=Path('census_mapping.json')
    for row in design():
        try:
            row['raw']=str(llm.prompt(row['prompt']))
            raw=row['raw'].strip()
            if raw.startswith('```') and raw.endswith('```'):
                raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
            good+=int(len(json.loads(raw)['features'])==BUDGET)
        except Exception as exc:
            row['error']=repr(exc)
        rows.append(row)
        path.write_text(json.dumps(rows,indent=2))
    return good/(REPS*len(ARMS))

pilot.run(kbench.llm)
