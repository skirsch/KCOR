"""Check paired output completeness and summarize contrasts; no re-fitting."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE/'out'
manifest=json.loads((OUT/'manifest_all.json').read_text())
assert hashlib.sha256((HERE/'run_comparison.py').read_bytes()).hexdigest()==manifest['script_sha256']
assert hashlib.sha256((HERE.parents[1]/'code/KCOR.py').read_bytes()).hexdigest()==manifest['source_sha256']
methods=['A_current','B_anchor_only','C_refit_only','D_refit_and_anchor','E_current_own_k','F_exact_refit_and_anchor']
contrasts=[('anchor_only','B_anchor_only','A_current'),
           ('refit_same_early_rule','C_refit_only','A_current'),
           ('refit_same_fitted_divisor','D_refit_and_anchor','B_anchor_only'),
           ('anchor_after_refit','D_refit_and_anchor','C_refit_only')]
rows=[]
for scope,group,reps,groups in [('simulation','scenario',manifest['parameters']['reps'],7),
                               ('empirical','enrollment',manifest['parameters']['bootstrap'],2)]:
    df=pd.read_csv(OUT/f'{scope}_estimates.csv',keep_default_na=False)
    assert len(df)==groups*(reps+1)*len(methods)
    assert np.isfinite(df.value).all()
    assert not df.duplicated([group,'repetition','method']).any()
    for label,g in df.groupby(group):
        pivot=g.pivot(index='repetition',columns='method',values='value')
        assert set(pivot.index)==set(range(-1,reps))
        for contrast,after,before in contrasts:
            delta=pivot[after]-pivot[before]
            draws=delta.loc[delta.index>=0]
            rows.append(dict(scope=scope,group=label,contrast=contrast,point_difference=delta.loc[-1],
                mean_difference=draws.mean(),difference_p025=draws.quantile(.025),difference_p975=draws.quantile(.975)))
    params=pd.read_csv(OUT/f'{scope}_fit_diagnostics.csv',keep_default_na=False)
    assert len(params)==groups*(reps+1)*3*2
    params['theta_near_lower_bound']=params.theta<1e-6
    params['theta_near_upper_bound']=params.theta>99.99
    params.groupby([group,'estimator'])[['success','flagged','theta_near_lower_bound','theta_near_upper_bound']].mean().to_csv(OUT/f'{scope}_diagnostic_rates.csv')
pd.DataFrame(rows).to_csv(OUT/'paired_contrasts.csv',index=False)
sim=pd.read_csv(OUT/'simulation_summary.csv',keep_default_na=False)
exact_null=sim[(sim.scenario=='null')&(sim.method=='F_exact_refit_and_anchor')].expected_counts.iloc[0]
assert abs(exact_null-1)<1e-7
checks=pd.read_csv(OUT/'empirical_input_checks.csv')
assert (checks.risk_set_recurrence_error==0).all()
emp=pd.read_csv(OUT/'empirical_curves.csv')
fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
for ax,(enrollment,g) in zip(axs,emp.groupby('enrollment')):
    for method,label in zip(methods[:4],['Current','Anchor only','Refit only','Refit + anchor']):
        s=g[g.method==method]
        ax.plot(pd.to_datetime(s.date),s.value,label=label)
    ax.axhline(1,color='gray',linewidth=.7)
    ax.set_title(enrollment.replace('_','-W'))
    ax.set_ylabel('Normalized cumulative hazard ratio')
    ax.tick_params(axis='x',rotation=30)
axs[1].legend()
fig.suptitle('Independent Czech audit: dose 2 / dose 0, birth years 1950-1959\nNPH off; fitting ends January 1, 2023; not a screenshot reproduction')
fig.tight_layout()
fig.savefig(OUT/'empirical_comparison.png',dpi=160)
plt.close(fig)
audit=dict(status='passed',simulation_scenarios=7,simulation_sampled_datasets=7*manifest['parameters']['reps'],
    empirical_enrollments=2,empirical_bootstrap_datasets=2*manifest['parameters']['bootstrap'],
    checks=['source and script hashes match executed manifest','all paired estimates present and finite',
            'no duplicate result keys','original/expected-count estimates excluded from resamples',
            'exact discrete fitted null recovers one','empirical risk sets close exactly'],
    limitations=['No bootstrap coverage claim','Numerical convergence is not model validity',
                 'Lower-bound theta frequencies reported separately from production warning flags'])
(OUT/'audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
