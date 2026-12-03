"""PR6 m185 replay and independent pre-treatment calibration experiment."""
from pathlib import Path
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import numpy as np
import pandas as pd
import run_comparison as previous

HERE=Path(__file__).resolve().parent
OUT=HERE/'pr6_out'
SOURCE=HERE/'pr6_source/code/KCOR.py'
spec=importlib.util.spec_from_file_location('kcor_m185',SOURCE)
P=importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(P)
    P._load_dataset_dose_pairs_config()
G=previous.GAMMA


def arrays(counts):
    dead=counts[:,:-1]
    risk=counts.sum(axis=1)[:,None]-np.c_[np.zeros(2),np.cumsum(dead,axis=1)[:,:-1]]
    return -np.log1p(-dead/risk),dead,risk


def prfit(h,dead,risk,quiet,t=None):
    if t is None:t=np.arange(h.shape[1],dtype=float)
    params=[]
    curves=[]
    for d in range(2):
        with contextlib.redirect_stdout(io.StringIO()):
            (k,th),diag=P.fit_theta0_gompertz(h[d],t,quiet,4,G,deaths_arr=dead[d],risk_arr=risk[d])
        effective=th if diag.get('success') and np.isfinite(th) and th>=0 else 0.
        effective=P._apply_theta_degenerate_guard(effective,P.get_theta_degenerate_fit_config())[0]
        curves.append(P.invert_gamma_frailty(np.cumsum(h[d]),effective))
        params.append(dict(k=float(k),theta=float(effective),success=bool(diag.get('success')),
            status=diag.get('status'),sampling_flag=bool(diag.get('sampling_flag',False))))
    raw=curves[1]/curves[0]
    return raw,params


def calibration_population(effect,L=104):
    """Same target-start k/theta as earlier experiment, plus genuine untreated history.

    Gamma selection over calibration changes its mean, not standardized shape.
    Choose pre-period scale so conditional target-start baseline equals known k.
    The calibration people are the same initial cohort, not future-survivor-only rows.
    """
    theta=np.array([4.,.5]); target_k=np.array([.001,.0005])
    t=np.arange(-L,len(effect))
    sum_pre=np.exp(G*t[:L]).sum()
    unconditioned_k=target_k/(1-theta*target_k*sum_pre)
    inc=unconditioned_k[:,None]*np.exp(G*t)[None,:]
    inc[1,L:]*=effect
    H=np.cumsum(inc,axis=1)
    surv=np.exp(-np.log1p(theta[:,None]*H)/theta[:,None])
    probs=np.c_[np.c_[np.ones(2),surv[:,:-1]]-surv,surv[:,-1]]
    return probs


def calibrated_estimate(counts,L=104):
    h,dead,risk=arrays(counts)
    params=[previous.joint(h[d,:L],np.ones(L,bool),exact=True) for d in range(2)]
    target_k=[];curves=[]
    for d,p in enumerate(params):
        # Transport baseline through modeled selection during the untreated history.
        Hpre=p['k']*np.exp(G*np.arange(L)).sum()
        k0=p['k']*np.exp(G*L)/(1+p['theta']*Hpre)
        target_k.append(k0)
        curves.append(P.invert_gamma_frailty(np.cumsum(h[d,L:]),p['theta']))
    curve=curves[1]/curves[0]/(target_k[1]/target_k[0])
    return curve,params,target_k


def simulations(reps):
    rng=np.random.default_rng(20261202)
    n=104;t=np.arange(n)
    effects={'null':np.ones(n),'early_transient_harm':np.where(t<12,1.5,1.),
        'late_transient_harm':np.where((t>=24)&(t<36),1.5,1.),
        'late_transient_benefit':np.where((t>=24)&(t<36),.5,1.),
        'sustained_from_start_harm':np.full(n,1.5),
        'sustained_from_start_benefit':np.full(n,.7),
        'delayed_sustained_harm':np.where(t>=24,1.5,1.)}
    rows=[];diagnostics=[]
    for name,effect in effects.items():
        probs,truth,earlytruth=previous.population(effect)
        preprobs=calibration_population(effect)
        for rep in range(-1,reps):
            counts=probs*1e6 if rep==-1 else np.array([rng.multinomial(1_000_000,p) for p in probs])
            h,dead,risk=arrays(counts)
            raw,params=prfit(h,dead,risk,np.ones(n,bool))
            pr_early=raw/raw[3]
            pr_fitted=raw/(params[1]['k']/params[0]['k'])
            pre_counts=preprobs*1e6 if rep==-1 else np.array([rng.multinomial(1_000_000,p) for p in preprobs])
            calibrated,preparams,kk=calibrated_estimate(pre_counts)
            if rep==-1:
                np.testing.assert_allclose(calibrated,truth,rtol=1e-6,atol=1e-8)
                np.testing.assert_allclose(kk,[.001,.0005],rtol=1e-6)
            for method,curve in [('m185_early',pr_early),('m185_fitted',pr_fitted),('frozen_pre_treatment',calibrated)]:
                rows.append(dict(scenario=name,repetition=rep,method=method,value=float(curve[-1]),truth=float(truth[-1]),early_truth=float(earlytruth[-1])))
            for method,pp in [('m185',params),('pre_treatment',preparams)]:
                diagnostics.extend(dict(scenario=name,repetition=rep,method=method,arm=d,**p) for d,p in enumerate(pp))
        pd.DataFrame(rows).to_csv(OUT/'simulation_estimates.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
        print('finished',name,flush=True)
    frame=pd.DataFrame(rows);summary=[]
    for (scenario,method),g in frame.groupby(['scenario','method']):
        draws=g[g.repetition>=0].value
        summary.append(dict(scenario=scenario,method=method,truth=g.truth.iloc[0],early_truth=g.early_truth.iloc[0],
            expected_counts=g[g.repetition==-1].value.iloc[0],sample_mean=draws.mean(),
            sampling_low=draws.quantile(.025),sampling_high=draws.quantile(.975),
            bias=draws.mean()-g.truth.iloc[0],rmse=np.sqrt(np.mean((draws-g.truth.iloc[0])**2))))
    pd.DataFrame(summary).to_csv(OUT/'simulation_summary.csv',index=False)


def replay():
    cache=OUT/'empirical_full_input.csv'
    if not cache.exists():
        chunks=[]
        for week in [20,24]:
            d=pd.read_excel(previous.ROOT/'data/Czech/KCOR_CMR.xlsx',sheet_name=f'2021_{week}',
                usecols=['DateDied','YearOfBirth','Dose','Alive','Dead'])
            d=d[d.YearOfBirth.between(1950,1959)&d.Dose.isin([0,2])].copy()
            d['DateDied']=pd.to_datetime(d.DateDied)
            d=d[d.DateDied>=pd.Timestamp.fromisocalendar(2021,week,1)]
            d=d.groupby(['Dose','DateDied'],as_index=False)[['Alive','Dead']].sum()
            d['week']=week;chunks.append(d)
        pd.concat(chunks).to_csv(cache,index=False)
    df=pd.read_csv(cache,parse_dates=['DateDied'])
    archived=pd.read_csv(HERE/'pr6_source/archived_1950.csv')
    rows=[]
    for week,g in df.groupby('week'):
        arms=[g[g.Dose==dose].sort_values('DateDied') for dose in [0,2]]
        dates=pd.DatetimeIndex(arms[0].DateDied)
        assert np.array_equal(dates,arms[1].DateDied)
        risk=np.array([a.Alive.to_numpy(float) for a in arms]);dead=np.array([a.Dead.to_numpy(float) for a in arms])
        np.testing.assert_array_equal(risk[:,:-1]-dead[:,:-1],risk[:,1:])
        t=np.arange(len(dates),dtype=float)
        h=np.where(t>=2,-np.log1p(-dead/risk),0.)
        quiet=P._build_theta_quiet_mask(dates.strftime('%G%V').astype(int).to_numpy(),t)[0]
        with np.errstate(invalid='ignore',divide='ignore'):
            raw,params=prfit(h,dead,risk,quiet,t-2)
        endpoint=dates.get_loc(pd.Timestamp('2022-12-26'))
        early=raw[endpoint]/raw[5];fitted=raw[endpoint]/(params[1]['k']/params[0]['k'])
        saved=archived[archived.enrollment_week==week].iloc[0]
        np.testing.assert_allclose([early,fitted],[saved.kcor,saved.fitted_reference_kcor],rtol=1e-7,atol=1e-10)
        rows.append(dict(week=int(week),early=early,fitted=fitted,archived_early=saved.kcor,archived_fitted=saved.fitted_reference_kcor,
            fit_end=str(dates[-1].date()),fit_weeks=len(dates),parameters=params,
            archived_flagged_draws=int(saved.residual_flagged_draws),archived_draws=int(saved.kcor_valid_draws)))
        print('replayed W',week,early,fitted,flush=True)
    (OUT/'empirical_replay.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--reps',type=int,default=100)
    parser.add_argument('--mode',choices=['all','simulation','replay'],default='all');args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    manifest=dict(commit='24040b00d2a1b6779f6d4bbbdb02c9f74d23b598',source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),reps=args.reps,seed=20261202,
        calibration_weeks=104,calibration_people_per_arm=1_000_000,mode=args.mode,
        caveat='Pre-treatment experiment adds information not available in original post-treatment-only experiment; independent sampled datasets for designs, not paired designs.')
    (OUT/f'manifest_{args.mode}.json').write_text(json.dumps(manifest,indent=2))
    if args.mode in ['all','simulation']:simulations(args.reps)
    if args.mode in ['all','replay']:replay()
