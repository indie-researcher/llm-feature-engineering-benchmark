# %%
import json, random
from pathlib import Path
import kaggle_benchmarks as kbench

BUDGET = 30
REPS = 3
MODELS = ['gpt-6.2-astra', 'claude-sonnet-5-5-default']
KEYS = ['c0','c1','c2','c3','c4','h']
PROMPT = '''You are an applied ML feature-engineering researcher. Propose exactly 30 distinct features, in descending order of expected predictive utility, for binary post-click conversion prediction. No labels, metrics, previous proposals, external data or lookup tables are available. Rows are chronologically ordered; the complete eight-hour window of unlabeled covariates is available. Features will be evaluated on a chronological split. The identifier values are categorical and their numeric encodings have no meaning.
COLUMN_INFO
Use only these JSON object schemas (K is a list of 1-4 distinct column names; T is one column outside K):
{"op":"count","keys":K}: full-window number of rows with those keys.
{"op":"nunique","keys":K,"target":T}: full-window distinct target count within group.
{"op":"cumcount","keys":K}: number of preceding rows in group (zero based).
{"op":"lag","keys":K,"k":1,"dir":"prev"}: seconds to kth previous or next event in group; k in {1,2,3}, dir in {prev,next}; missing if no such event.
{"op":"roll","keys":K,"w":60}: prior event count in group during w seconds; w in {60,600,3600}.
Full-window counts and next lags are permitted under this batch setting. No ratios, nested expressions, extra fields, or duplicate features. Optimize utility and diversity. No operation quotas. Return only JSON {"features":[...]} with 30 feature objects, not strings or explanations.'''
INFO = {'blind':'Columns c0, c1, c2, c3, c4 are anonymous categorical identifiers; h is the hour index (0-7). Their real-world roles are unknown.', 'semantic':'Columns c0, c1, c2, c3, c4 are categorical identifiers for IP, app, device, OS, channel, respectively; h is the hour index (0-7).'}

def parse(raw):
    raw=raw.strip()
    if raw.startswith('```') and raw.endswith('```'):
        raw=raw.split('\n',1)[1].rsplit('```',1)[0].strip()
    obj=json.loads(raw)
    if not isinstance(obj,dict) or set(obj)!={'features'} or not isinstance(obj['features'],list):
        raise ValueError('bad envelope')
    return obj['features']

# %%
@kbench.task(name='blind-census-pilot-v1')
def pilot(llm) -> float:
    rng=random.Random(4618)
    rows=[]
    path=Path('census_pilot.json')
    for rep in range(REPS):
        order=['blind','semantic']; rng.shuffle(order)
        for arm in order:
            prompt=PROMPT.replace('COLUMN_INFO',INFO[arm])
            row={'rep':rep,'arm':arm,'prompt':prompt}
            try:
                row['raw']=str(llm.prompt(prompt))
            except Exception as exc:
                row['api_error']=repr(exc)
            rows.append(row)
            path.write_text(json.dumps(rows,indent=2))
    # Hosted score is only a format check. True utility is scored offline.
    good=0
    for row in rows:
        try: good += len(parse(row['raw'])) == BUDGET
        except (ValueError,KeyError,TypeError,IndexError): pass
    return good/(REPS*2)

pilot.run(kbench.llm)
