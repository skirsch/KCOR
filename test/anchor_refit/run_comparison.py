"""Independent anchor/refit audit; never modifies production functions or YAML.

Run from repository root. Outputs are small CSV/JSON/PNG artifacts in out/.
The all-week refit is an explicit sensitivity estimator, not Jasmin's unknown code.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'out'
os.environ['DATASET'] = 'Czech'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'code'))
with contextlib.redirect_stdout(io.StringIO()):
    import KCOR as K
    K._load_dataset_dose_pairs_config()
CFG = K.get_gompertz_theta_fit_config()
GAMMA = CFG['gamma_per_week']
FLAGS = ('identifiability_flag', 'insufficient_signal', 'insufficient_deaths',
         'bad_fit', 'theta_hit_bound', 'delta_negative_clamped')
METHODS = ['A_current', 'B_anchor_only', 'C_refit_only', 'D_refit_and_anchor',
           'E_current_own_k', 'F_exact_refit_and_anchor']


def hazards(counts):
    dead = counts[:, :-1]
    alive = counts.sum(axis=1)[:, None] - np.c_[np.zeros(2), np.cumsum(dead, axis=1)[:, :-1]]
    return -np.log1p(-dead / alive), dead


def joint(h, mask, exact=False):
    """Joint unweighted hazard least squares, same gamma; all supplied weeks.

    Main model matches production's within-week start-hazard approximation.
    Exact discrete model is a separate numerical-discretization sensitivity.
    No effect terms or wave offsets are supplied to either joint model.
    """
    shape = np.exp(GAMMA * np.arange(len(h)))
    def model(k, theta):
        inc = k * shape
        before = np.r_[0., np.cumsum(inc)[:-1]]
        if exact:
            # Stable exact log-survival increment, including theta -> zero.
            x = theta * inc / (1 + theta * before)
            return inc / (1 + theta * before) * np.divide(
                np.log1p(x), x, out=np.ones_like(x), where=x != 0)
        return inc / (1 + theta * before)
    scale = max(float(np.mean(h)), 1e-8)
    results = []
    for th0 in (0.1, 4., 30.):
        fit = least_squares(lambda p: (model(p[0]*scale, p[1])[mask]-h[mask])/scale,
                            [1., th0], bounds=([1e-5, 0.], [100., 100.]),
                            ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=500)
        results.append(fit)
    fit = min(results, key=lambda x: float(np.sum(x.fun**2)))
    return dict(k=float(fit.x[0]*scale), theta=float(fit.x[1]), success=bool(fit.success),
                status=str(fit.message), flagged=bool(fit.x[1] > 99.99),
                relative_rmse=float(np.sqrt(np.mean(fit.fun**2))))


def evaluate(h, dead, quiet):
    """Input starts at first accumulating week; anchor index 3 = four weeks."""
    n = h.shape[1]
    allmask = np.ones(n, bool)
    fits = {'current': [], 'joint': [], 'exact': []}
    for d in range(2):
        with contextlib.redirect_stdout(io.StringIO()):
            (kh, th), diag = K.fit_theta0_gompertz(h[d], np.arange(n, dtype=float),
                quiet, 4, GAMMA, deaths_arr=dead[d])
        success = bool(diag.get('success', False)) and np.isfinite(th)
        effective = float(th) if success else 0.
        effective, degenerate, _ = K._apply_theta_degenerate_guard(effective, K.get_theta_degenerate_fit_config())
        fits['current'].append(dict(k=float(kh), theta=effective, success=success,
            status=str(diag.get('status')), flagged=degenerate or any(bool(diag.get(f,False)) for f in FLAGS)))
        fits['joint'].append(joint(h[d], allmask))
        fits['exact'].append(joint(h[d], allmask, exact=True))
    H = np.cumsum(h, axis=1)
    curves = {}
    raw = {}
    for key, params in fits.items():
        adjusted = np.array([K.invert_gamma_frailty(H[d], params[d]['theta']) for d in range(2)])
        raw[key] = adjusted[1]/adjusted[0]
    anchor_fit = fits['joint'][1]['k']/fits['joint'][0]['k']
    curves['A_current'] = raw['current']/raw['current'][3]
    curves['B_anchor_only'] = raw['current']/anchor_fit
    curves['C_refit_only'] = raw['joint']/raw['joint'][3]
    curves['D_refit_and_anchor'] = raw['joint']/anchor_fit
    curves['E_current_own_k'] = raw['current']/(fits['current'][1]['k']/fits['current'][0]['k'])
    curves['F_exact_refit_and_anchor'] = raw['exact']/(fits['exact'][1]['k']/fits['exact'][0]['k'])
    # Anchor-only operations must rescale every point by exactly one constant.
    np.testing.assert_allclose(curves['B_anchor_only']/curves['A_current'],
                               raw['current'][3]/anchor_fit, rtol=1e-12)
    np.testing.assert_allclose(curves['D_refit_and_anchor']/curves['C_refit_only'],
                               raw['joint'][3]/anchor_fit, rtol=1e-12)
    return curves, fits, dict(current_raw=float(raw['current'][-1]),
        refit_raw=float(raw['joint'][-1]), current_early_anchor=float(raw['current'][3]),
        refit_early_anchor=float(raw['joint'][3]), fitted_anchor=float(anchor_fit))


def population(effect, theta=(4., .5), k=(.001, .0005)):
    t = np.arange(len(effect))
    increments = np.array([k[0]*np.exp(GAMMA*t), k[1]*np.exp(GAMMA*t)*effect])
    H = np.cumsum(increments, axis=1)
    survival = np.array([np.exp(-np.log1p(theta[d]*H[d])/theta[d]) for d in range(2)])
    probs = np.c_[np.c_[np.ones(2), survival[:, :-1]]-survival, survival[:, -1]]
    ratio = (H[1]/H[0])/(k[1]/k[0])
    return probs, ratio, ratio/ratio[3]


def simulation(reps, seed):
    n = 104
    t = np.arange(n)
    scenarios = {'null': np.ones(n),
        'early_transient_harm': np.where(t<12, 1.5, 1.),
        'late_transient_harm': np.where((t>=24)&(t<36), 1.5, 1.),
        'late_transient_benefit': np.where((t>=24)&(t<36), .5, 1.),
        'sustained_from_start_harm': np.full(n, 1.5),
        'sustained_from_start_benefit': np.full(n, .7),
        'delayed_sustained_harm': np.where(t>=24, 1.5, 1.)}
    rows, trajectories, diagnostics = [], [], []
    rng = np.random.default_rng(seed)
    for name, effect in scenarios.items():
        probs, truth, truth_early = population(effect)
        # Exact survival/inversion identity checks at known generating theta.
        h, _ = hazards(probs*1e6)
        oracle = K.invert_gamma_frailty(np.cumsum(h[1]), .5)/K.invert_gamma_frailty(np.cumsum(h[0]), 4.)/.5
        np.testing.assert_allclose(oracle, truth, rtol=1e-9)
        for rep in range(-1, reps):
            counts = probs*1e6 if rep == -1 else np.array([rng.multinomial(1_000_000, p) for p in probs])
            h, dead = hazards(counts)
            # All weeks quiet in the synthetic no-epidemic setting: effect overlap is intentional.
            curves, fits, anchors = evaluate(h, dead, np.ones(n, bool))
            for method, curve in curves.items():
                rows.append(dict(scenario=name, repetition=rep, method=method,
                    value=float(curve[-1]), truth=float(truth[-1]),
                    early_relative_truth=float(truth_early[-1])))
                if rep == -1:
                    trajectories.extend(dict(scenario=name, method=method, week=int(w), value=float(v),
                        truth=float(truth[w]), early_relative_truth=float(truth_early[w])) for w,v in enumerate(curve))
            for estimator, params in fits.items():
                diagnostics.extend(dict(scenario=name, repetition=rep, estimator=estimator, arm=d, **p) for d,p in enumerate(params))
        print('simulation completed:', name, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'simulation_estimates.csv', index=False)
    pd.DataFrame(trajectories).to_csv(OUT/'simulation_curves.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'simulation_fit_diagnostics.csv', index=False)
    summary = []
    for (scenario, method), g in frame.groupby(['scenario','method']):
        draws = g[g.repetition>=0].value.to_numpy()
        truth = g.truth.iloc[0]
        summary.append(dict(scenario=scenario, method=method, truth=truth,
            early_relative_truth=g.early_relative_truth.iloc[0],
            expected_counts=g[g.repetition==-1].value.iloc[0], mean=draws.mean(),
            bias=draws.mean()-truth, rmse=np.sqrt(np.mean((draws-truth)**2)),
            sampling_p025=np.quantile(draws,.025), sampling_p975=np.quantile(draws,.975),
            sign_reversal_fraction=np.mean((draws-1)*(truth-1)<0) if abs(truth-1)>1e-10 else np.nan))
    pd.DataFrame(summary).to_csv(OUT/'simulation_summary.csv', index=False)
    plot_simulations(pd.DataFrame(trajectories))


def plot_simulations(df):
    names = list(df.scenario.unique())
    fig, axs = plt.subplots(2,4, figsize=(16,8), sharex=True)
    labels = ['Current', 'Anchor only', 'Refit only', 'Refit + anchor']
    for ax, name in zip(axs.flat, names):
        s = df[df.scenario==name]
        for method,label in zip(METHODS[:4], labels):
            d=s[s.method==method]
            ax.plot(d.week+1,d.value,label=label,linewidth=1.5)
        d=s[s.method==METHODS[0]]
        ax.plot(d.week+1,d.truth,'k--',label='Known baseline-relative truth',linewidth=2)
        ax.plot(d.week+1,d.early_relative_truth,':',color='gray',label='Known early-relative truth')
        ax.axhline(1,color='gray',linewidth=.6)
        ax.set_title(name.replace('_',' '),fontsize=10)
        ax.set_xlabel('Weeks from accumulation start')
        ax.set_ylabel('Normalized cumulative hazard ratio')
    axs.flat[-1].axis('off')
    handles,labels=axs.flat[0].get_legend_handles_labels()
    axs.flat[-1].legend(handles,labels,loc='center',fontsize=10)
    fig.suptitle('Anchor vs parameter refit: exact expected-count simulations\nAll-weeks fit; optional NPH correction off',fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT/'simulation_comparison.png',dpi=160)
    plt.close(fig)


def empirical(bootstrap, seed):
    path=ROOT/'data/Czech/KCOR_CMR.xlsx'
    cache=OUT/'empirical_input.csv'
    if not cache.exists():
        selected=[]
        for sheet in ('2021_20','2021_24'):
            df=pd.read_excel(path,sheet_name=sheet)
            df=df[df.YearOfBirth.between(1950,1959)&df.Dose.isin([0,2])].copy()
            df['DateDied']=pd.to_datetime(df.DateDied)
            start=pd.Timestamp.fromisocalendar(2021,int(sheet[-2:]),1)+pd.Timedelta(weeks=2)
            df=df[(df.DateDied>=start)&(df.DateDied<pd.Timestamp('2023-01-02'))]
            df=df.groupby(['Dose','DateDied'],as_index=False)[['Alive','Dead']].sum()
            df['enrollment']=sheet
            selected.append(df)
            print('extracted',sheet,len(df),flush=True)
        pd.concat(selected).to_csv(cache,index=False)
    df=pd.read_csv(cache,parse_dates=['DateDied'])
    rows, params, trajectories, checks=[],[],[],[]
    rng=np.random.default_rng(seed+1)
    for sheet,g in df.groupby('enrollment'):
        arms=[g[g.Dose==d].sort_values('DateDied') for d in (0,2)]
        dates=arms[0].DateDied.to_numpy()
        assert np.array_equal(dates,arms[1].DateDied.to_numpy())
        assert np.all(np.diff(dates)==np.timedelta64(7,'D'))
        counts=[]
        for a in arms:
            alive=a.Alive.to_numpy(float); dead=a.Dead.to_numpy(float)
            err=float(np.max(np.abs(alive[1:]-(alive[:-1]-dead[:-1]))))
            checks.append(dict(enrollment=sheet,dose=int(a.Dose.iloc[0]),risk_set_recurrence_error=err,
                initial_alive=float(alive[0]),weeks=len(alive)))
            assert err < 1e-6, 'Need censoring-aware bootstrap for non-closed risk sets'
            counts.append(np.r_[dead,alive[-1]-dead[-1]])
        counts=np.array(counts)
        iso=np.array([int(pd.Timestamp(d).strftime('%G%V')) for d in dates])
        quiet,_,_=K._build_theta_quiet_mask(iso,np.arange(len(dates))+2)
        for rep in range(-1,bootstrap):
            sample=counts if rep==-1 else np.array([rng.multinomial(int(c.sum()),c/c.sum()) for c in counts])
            h,dead=hazards(sample)
            curves,fits,anchors=evaluate(h,dead,quiet)
            for method,curve in curves.items():
                rows.append(dict(enrollment=sheet,repetition=rep,method=method,value=float(curve[-1]),**anchors))
                if rep==-1:
                    trajectories.extend(dict(enrollment=sheet,method=method,date=str(pd.Timestamp(dt).date()),value=float(v)) for dt,v in zip(dates,curve))
            for estimator,pp in fits.items():
                params.extend(dict(enrollment=sheet,repetition=rep,estimator=estimator,dose=(0,2)[d],**p) for d,p in enumerate(pp))
        print('empirical completed:',sheet,flush=True)
    pd.DataFrame(checks).to_csv(OUT/'empirical_input_checks.csv',index=False)
    pd.DataFrame(params).to_csv(OUT/'empirical_fit_diagnostics.csv',index=False)
    pd.DataFrame(trajectories).to_csv(OUT/'empirical_curves.csv',index=False)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'empirical_estimates.csv',index=False)
    summary=[]
    for (sheet,method),g in frame.groupby(['enrollment','method']):
        point=g[g.repetition==-1].value.iloc[0]
        draws=g[g.repetition>=0].value.to_numpy()
        summary.append(dict(enrollment=sheet,method=method,point=point,
            bootstrap_mean=draws.mean(),percentile_low=np.quantile(draws,.025),percentile_high=np.quantile(draws,.975),
            basic_low=2*point-np.quantile(draws,.975),basic_high=2*point-np.quantile(draws,.025)))
    pd.DataFrame(summary).to_csv(OUT/'empirical_summary.csv',index=False)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--reps',type=int,default=100)
    ap.add_argument('--bootstrap',type=int,default=200)
    ap.add_argument('--seed',type=int,default=20261201)
    ap.add_argument('--mode',choices=['all','simulation','empirical'],default='all')
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256=hashlib.sha256((ROOT/'code/KCOR.py').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        parameters=vars(args),gamma_per_week=GAMMA,simulation_weeks=104,people_per_arm=1_000_000,
        theta=[4.,.5],baseline_k=[.001,.0005],nph_correction=False,
        empirical_source=str(ROOT/'data/Czech/KCOR_CMR.xlsx'),
        empirical_source_size=(ROOT/'data/Czech/KCOR_CMR.xlsx').stat().st_size,
        empirical_source_mtime=(ROOT/'data/Czech/KCOR_CMR.xlsx').stat().st_mtime,
        empirical_fit_cutoff='2023-01-01',empirical_skip_weeks=2,
        anchor='four accumulating weeks, index 3',
        warning='Independent sensitivity audit; not reproduction of coauthor script. No CI coverage claim.')
    (OUT/f'manifest_{args.mode}.json').write_text(json.dumps(manifest,indent=2))
    if args.mode in ('all','simulation'): simulation(args.reps,args.seed)
    if args.mode in ('all','empirical'): empirical(args.bootstrap,args.seed)


if __name__=='__main__': main()
