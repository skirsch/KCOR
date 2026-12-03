"""Expected-count m185 sensitivity with known effect-free fit windows.

Oracle window labels are supplied by the simulator; do not infer these from
observed mortality or treat them as validated labels for Czech cohorts.
"""
import json
import numpy as np
import pandas as pd
from test_pr6_fix import previous,arrays,prfit,OUT

t=np.arange(104)
effects={'null':np.ones(104),'early_transient_harm':np.where(t<12,1.5,1.),
    'late_transient_harm':np.where((t>=24)&(t<36),1.5,1.),
    'late_transient_benefit':np.where((t>=24)&(t<36),.5,1.),
    'delayed_sustained_harm':np.where(t>=24,1.5,1.)}
rows=[]
for name,effect in effects.items():
    probs,truth,_=previous.population(effect)
    h,dead,risk=arrays(probs*1e6)
    quiet=effect==1
    raw,params=prfit(h,dead,risk,quiet)
    rows.append(dict(scenario=name,truth=float(truth[-1]),early=float(raw[-1]/raw[3]),
        fitted=float(raw[-1]/(params[1]['k']/params[0]['k'])),quiet_weeks=int(quiet.sum()),params=params))
(OUT/'known_clean_windows.json').write_text(json.dumps(rows,indent=2))
print(pd.DataFrame([{k:v for k,v in r.items() if k!='params'} for r in rows]).to_string(index=False))
