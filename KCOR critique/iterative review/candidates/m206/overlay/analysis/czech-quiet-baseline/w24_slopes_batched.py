"""Batched solution of the same fixed-rate scalar objectives, with production cross-checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import w24_slopes_by_age as slow
import numpy as np
import pandas as pd
from scipy.stats import binom

OUT = slow.HERE
BOOT_COLUMNS = ["group", "draw", *slow.FIELDS]


def minimizer(observed, starting, increment, ceiling):
    """Bracket the zero of the derivative of the unweighted squared hazard error."""
    def gradient(values):
        th = values[:, None]
        den = 1.0 + th * starting
        u = increment / den
        x = th * u
        log = np.log1p(x)
        L = np.divide(log, x, out=np.ones_like(x), where=x != 0)
        small = x < .001
        deriv = -.5 + x*(2/3 + x*(-.75 + x*(.8 - 5*x/6)))
        np.divide(x/(1+x)-log, x*x, out=deriv, where=~small)
        predicted = u * L
        dp = u * (u * deriv - starting * L) / den
        return np.sum((predicted - observed) * dp, axis=1)
    a = np.zeros(len(observed))
    b = np.full(len(observed), ceiling)
    below = gradient(a) >= 0
    above = gradient(b) <= 0
    idx = np.flatnonzero(~(below | above))
    value = np.where(below, 0., ceiling)
    if not len(idx):
        return value
    observed, starting, increment = observed[idx], starting[idx], increment[idx]
    a, b = a[idx], b[idx]
    for _ in range(40):
        mid = (a+b)/2
        lower = gradient(mid) < 0
        a = np.where(lower, mid, a)
        b = np.where(lower, b, mid)
    value[idx] = (a+b)/2
    return value


def fit_group(task):
    name, values = task
    K, t, quiet = slow.K, slow.rebased, slow.quiet
    risk, death = values[:,0,:], values[:,1,:]
    times = np.flatnonzero(quiet)
    reentry = times[1:][np.diff(times)>1]
    first_end = np.flatnonzero(np.diff(times)>1)[0]+1
    gamma = slow.cfg["gamma_per_week"]
    base = np.expm1(gamma * t) / gamma
    step = np.exp(gamma * t) * np.expm1(gamma) / gamma
    h = np.where(t >= 0, K.hazard_from_mr(np.divide(death,risk,out=np.zeros_like(risk,dtype=float),where=risk>0)), 0.)
    anchor = (t>=0) & (t<slow.cfg["k_anchor_weeks"])
    assert not (anchor & ~quiet).any()
    k = np.average(h[:,anchor]/step[anchor],axis=1)
    valid = (k>K.EPS) & (death[:,quiet].sum(axis=1)>=slow.guard["min_quiet_deaths"]) & (risk[:,quiet]>0).all(axis=1)
    k_col = k[:,None]
    H_open = np.cumsum(h,axis=1)-h
    b = (k_col*step)[:,quiet]
    a = (k_col*base)[:,quiet]
    observed = h[:,quiet]
    ceiling = float(slow.guard["theta0_max"])
    idx = np.arange(len(values))
    th = minimizer(observed[:,:first_end], a[:,:first_end], b[:,:first_end], ceiling)
    converged = np.zeros(len(values),dtype=bool)

    def effective_base(index, theta):
        column = theta[:,None]
        H = H_open[index][:,reentry]
        norm = np.divide(np.expm1(column*H),column,out=H.copy(),where=column!=0)
        excess = np.maximum.accumulate(np.maximum(norm-k_col[index]*base[reentry],0),axis=1)
        gap_index = np.searchsorted(reentry,times,side="right")
        return a[index]+np.c_[np.zeros(len(index)),excess][:,gap_index]

    active = idx[valid]
    for _ in range(slow.cfg["max_iterations"]):
        if not len(active):
            break
        old = th[active]
        new = minimizer(observed[active],effective_base(active,old),b[active],ceiling)
        th[active] = new
        done = np.abs(new-old) < slow.cfg["convergence_tol"]
        converged[active[done]] = True
        active = active[~done]
    final = effective_base(idx,th)
    th_col = th[:,None]
    increment = b/(1+th_col*final)
    predicted = np.divide(np.log1p(th_col*increment),th_col,out=increment.copy(),where=th_col!=0)
    d, n = death[:,quiet], risk[:,quiet]
    p = -np.expm1(-predicted)
    tail = 2*np.minimum(binom.cdf(d,n,p),binom.sf(d-1,n,p))
    flags = (tail < .05/len(times)).any(axis=1)
    status = np.where(final[:,-1]-final[:,0]<1e-4,"weak_identifiability","ok")
    status = np.where(th>=ceiling*.999,"theta_upper_bound",status)
    status = np.where((k<=1e-8*1.001) & (status=="ok"),"baseline_rate_bound",status)
    status = np.where(converged,status,"error")
    low_counts = (d.sum(axis=1)<slow.guard["min_quiet_deaths"]) & (k>K.EPS)
    status = np.where(low_counts,"insufficient_deaths",status)
    status = np.where(k<=K.EPS,"insufficient_data",status)
    integrated = np.divide(np.expm1(th_col*observed),th_col,out=observed.copy(),where=th_col!=0)*np.exp(th_col*H_open[:,quiet])
    exposure = n*np.exp(-th_col*H_open[:,quiet])
    np.divide(d,integrated,out=exposure,where=integrated>0.)
    slope = np.log(integrated,where=integrated>0.,out=np.zeros_like(integrated)) @ slow.projection
    slope[(integrated<=0.).any(axis=1)] = np.nan
    count_slopes = np.full(len(values),np.nan)
    for j in idx[valid & converged]:
        count_slopes[j] = slow.count_slope(d[j],exposure[j])
    slope[~(valid & converged)] = np.nan
    th[~(valid & converged)] = np.nan
    flags[~(valid & converged)] = False
    frame = pd.DataFrame(dict(group=name,draw=idx,log_hazard_slope=slope,event_time_slope=count_slopes,
                              k=k,theta=th,fit_status=status,residual_flag=flags))
    # Verify the numerical solution, curve slope and residual flag against the ordinary fitter.
    points = [0,1,19,99,199,399,699,999]
    standard = pd.DataFrame([slow.estimate(values[j]) for j in points], columns=slow.FIELDS)
    cols = ["log_hazard_slope","event_time_slope","k","theta"]
    fast = frame.loc[points].reset_index(drop=True)
    diff = np.abs(fast[cols].to_numpy()-standard[cols].to_numpy())
    compare = np.isfinite(diff[:,0])
    max_diff = float(diff[compare,0].max()) if compare.any() else None
    comparable = fast[cols[:2]].notna().to_numpy()==standard[cols[:2]].notna().to_numpy()
    assert comparable.all(), (name,fast,standard)
    np.testing.assert_allclose(fast[cols[:2]],standard[cols[:2]],atol=3e-5,rtol=0)
    assert (fast.residual_flag == standard.residual_flag).all(), (name, fast, standard)
    frame.loc[0,list(slow.FIELDS)] = standard.loc[0,list(slow.FIELDS)].to_numpy()
    return name, frame, max_diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-group", help="Repeat one group's bootstrap with the ordinary fitter.")
    args = parser.parse_args()
    with np.load(slow.HISTORIES) as x:
        weeks,bands,counts = x["weeks"],x["bands"],x["counts"]
    slow.initialize(weeks)
    groups = slow.sample_groups(weeks,bands,counts)
    results = {}
    checkpoint = OUT / "w24-age-band-checkpoints"
    checkpoint.mkdir(exist_ok=True)
    def save_ready(name, frame, method):
        results[name] = frame
        frame.to_csv(checkpoint / f"{name}.csv", index=False)
        print(name, method, flush=True)

    if args.update_group:
        name = args.update_group
        _, values = groups[name]
        jobs = [(name,first,values[first:first+125]) for first in range(0, len(values),125)]
        with ProcessPoolExecutor(max_workers=6, initializer=slow.initialize, initargs=(weeks,)) as pool:
            frame = pd.DataFrame([row for batch in pool.map(slow.evaluate, jobs) for row in batch], columns=BOOT_COLUMNS)
        save_ready(name,frame,"ordinary fitter for every draw")
        summaries_path = OUT / "w24-corrected-and-residual-slopes-by-age.csv"
        draws_path = OUT / "w24-slope-bootstrap-by-age.csv"
        summaries = pd.read_csv(summaries_path)
        draws = pd.read_csv(draws_path)
        result = slow.summarize(name,groups[name][0],values[0],frame)
        for key, value in result.items():
            summaries.loc[summaries.group.eq(name), key] = value
        for key in BOOT_COLUMNS:
            draws.loc[draws.group.eq(name), key] = frame[key].to_numpy()
        summaries.to_csv(summaries_path,index=False)
        draws.to_csv(draws_path,index=False)
        return

    sparse = ["1990-1994","1995-1999","2000-2004","2005-2009","2000-2009"]
    with ProcessPoolExecutor(max_workers=6,initializer=slow.initialize,initargs=(weeks,)) as pool:
        from concurrent.futures import as_completed
        sparse_jobs = {pool.submit(slow.evaluate, (name, 0, groups[name][1])): name
                       for name in sparse}
        jobs = [(name,values) for name,(_,values) in groups.items() if name not in sparse]
        for name,frame,max_diff in pool.map(fit_group,jobs):
            save_ready(name, frame, f"maximum checked slope difference {max_diff}")
        for task in as_completed(sparse_jobs):
            frame = pd.DataFrame(task.result(),columns=BOOT_COLUMNS)
            save_ready(sparse_jobs[task], frame, "ordinary fitter for every draw")
    results = {name: results[name] for name in groups}
    a = results["1950-1959"]
    ordinary = pd.read_csv(OUT/"slope-draws-2021-24.csv")
    np.testing.assert_allclose(a.log_hazard_slope.iloc[1:],ordinary.slope,atol=3e-5,rtol=0)
    for name,frame in results.items():
        assert len(frame)==1000
    summaries = [slow.summarize(name,category,values[0],results[name])
                 for name,(category,values) in groups.items()]
    pd.DataFrame(summaries).to_csv(OUT/"w24-corrected-and-residual-slopes-by-age.csv",index=False)
    pd.concat(results.values(),ignore_index=True)[BOOT_COLUMNS].to_csv(OUT/"w24-slope-bootstrap-by-age.csv",index=False)


if __name__ == "__main__":
    main()
