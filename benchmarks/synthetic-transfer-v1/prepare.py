import hashlib, itertools, json, random, sys
from pathlib import Path
B=Path(__file__).resolve().parent
K=[f'c{i}' for i in range(5)]+['h']
# Role order is internal only; random aliases differ for every task.
# Each row: domain, goal, roles, planted operation, group role indexes, extra params.
SCENARIOS=[
 ('Marketplace','Predict whether a browsing interaction leads to a purchase.','visitor listing client region referral', 'count',[0,1],{}),
 ('Support','Predict whether a support interaction is escalated.','customer topic interface office queue','nunique',[0],{'target':1}),
 ('Media','Predict whether a playback interaction is completed.','viewer title player market source','cumcount',[0],{}),
 ('Payments','Predict whether a payment interaction is flagged for review.','account merchant terminal country gateway','lag',[0,1],{'k':1,'dir':'prev'}),
 ('Telemetry','Predict whether a device event triggers an alert.','sensor signal firmware site collector','roll',[0],{'w':600}),
 ('Logistics','Predict whether a tracking event requires intervention.','parcel route scanner depot carrier','count',[1,4],{}),
 ('Reservations','Predict whether an appointment interaction is cancelled.','customer slot interface clinic referral','lag',[0,2],{'k':1,'dir':'next'}),
 ('Subscriptions','Predict whether a subscription interaction results in renewal.','subscriber plan client territory campaign','nunique',[1],{'target':0}),
]
PROMPT='''You are an applied ML feature-engineering researcher. Propose exactly 30 distinct features in descending expected predictive utility. TASK\nRows are chronologically ordered; the complete eight-hour window of unlabeled covariates is available at feature-computation time. Categorical numeric encodings have no meaning. No labels, metrics, prior proposals, external data, or feedback. COLUMN_INFO\nUse only these JSON object schemas (K is a list of 1-4 distinct column names; T is a column outside K):\n{"op":"count","keys":K}: full-window number of rows with those keys.\n{"op":"nunique","keys":K,"target":T}: full-window distinct target count in group.\n{"op":"cumcount","keys":K}: preceding rows in group (zero based).\n{"op":"lag","keys":K,"k":1,"dir":"prev"}: seconds to kth previous or next event in group; k in {1,2,3}, dir in {prev,next}; missing if absent.\n{"op":"roll","keys":K,"w":60}: prior event count in group during w seconds; w in {60,600,3600}.\nFull-window counts and next lags are permitted in this batch setting. No ratios, nesting, extra fields, or duplicates. Return only JSON {"features":[...]} with 30 feature objects. No explanations.'''
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
 rng=random.Random(920117); private=[]; public=[]
 for i,(name,goal,roles,op,keys,extra) in enumerate(SCENARIOS):
  aliases=K[:-1].copy();rng.shuffle(aliases);roles=roles.split();order=aliases.copy();rng.shuffle(order)
  # c columns are aliases for latent roles, h always remains the hour.
  spec={'op':op,'keys':sorted(aliases[k] for k in keys),**extra}
  if 'target' in spec:spec['target']=aliases[spec['target']]
  private.append({'id':i,'name':name,'aliases':aliases,'roles':roles,'planted':spec,'seed':81000+100*i})
  arms=['blind','semantic'];rng.shuffle(arms)
  for arm in arms:
   info='Columns '+', '.join(order)+' are categorical identifiers; h is hour index 0-7. '
   if arm=='semantic':info+='Identifier roles: '+', '.join(a+' = '+roles[aliases.index(a)] for a in order)+'.'
   else:info+='Their real-world roles are unknown.'
   public.append({'id':i,'arm':arm,'prompt':PROMPT.replace('TASK',goal).replace('COLUMN_INFO',info)})
 write(B/'private_design.json',private)
 # Hosted file contains only public prompts; no data, truth, or feature scores.
 (B/'task.py').write_text('''# %%\nimport json\nfrom pathlib import Path\nimport kaggle_benchmarks as kbench\nROWS = '''+repr(public)+'''\n\n# %%\n@kbench.task(name="blind-synthetic-transfer-v1")\ndef run(llm) -> float:\n    rows=[];good=0\n    for entry in ROWS:\n        row=dict(entry)\n        try:\n            row["raw"]=str(llm.prompt(entry["prompt"]))\n            s=row["raw"].strip()\n            if s.startswith("```") and s.endswith("```"):\n                s=s.split("\\n",1)[1].rsplit("```",1)[0].strip()\n            good+=int(len(json.loads(s)["features"])==30)\n        except Exception as exc:\n            row["error"]=repr(exc)\n        rows.append(row)\n        Path("synthetic_responses.json").write_text(json.dumps(rows,indent=2))\n    return good/len(ROWS)\n\nrun.run(kbench.llm)\n''')
if __name__=='__main__':main()

