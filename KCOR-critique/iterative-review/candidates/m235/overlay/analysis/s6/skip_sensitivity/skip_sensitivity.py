"""S6 stabilization-skip sensitivity with matched enrollment person bootstraps."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(DATASET="Czech", KCOR_NPH_MODE="off", MONTE_CARLO="0")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if (HERE.parents[2] / "code/KCOR.py").is_file():
    DEFAULT_CANDIDATE = HERE.parents[2]
else:
    ROOT = next(p for p in HERE.parents if (p / "work/kcor-review-candidates").is_dir())
    DEFAULT_CANDIDATE = ROOT / "work/kcor-review-candidates/m213"
BANDS = [1975, 1965, 1955, 1945, 1935, 1925, -2]
SKIPS = (0, 2, 4)
SEED = 20261126
DRAWS = 999


def initialize(candidate, weeks):
    global K, CFG, WEEKS, T, QUIET
    sys.path.insert(0, str(Path(candidate) / "code"))
    import KCOR as K
    CFG = K.get_gompertz_theta_fit_config()
    WEEKS = weeks
    T = np.arange(len(weeks), dtype=float)
    QUIET = K._build_theta_quiet_mask(weeks, T)[0]


def estimate(counts, skip):
    risk, dead = counts
    h = K.hazard_from_mr(dead / risk)
    eff = np.where(T >= skip, h, 0.)
    (k, th), diag = K.fit_theta0_gompertz(
        eff, T - skip, QUIET, CFG["k_anchor_weeks"], CFG["gamma_per_week"],
        deaths_arr=dead, risk_arr=risk)
    theta = th if diag.get("success") and np.isfinite(th) and th >= 0 else 0.
    theta, _, _ = K._apply_theta_degenerate_guard(theta, K.get_theta_degenerate_fit_config())
    inv = K.invert_gamma_frailty(np.cumsum(eff), theta)
    anchor = skip + K.KCOR_NORMALIZATION_WEEKS - 1
    growth = inv[-1] / inv[anchor] if inv[anchor] > 0 else np.nan
    return dict(k=float(k), theta=float(theta), status=diag["status"],
                residual=bool(diag.get("sampling_flag", False)),
                bound=bool(diag.get("theta_hit_bound", False)),
                growth=float(growth), anchor_value=float(inv[anchor]),
                endpoint_value=float(inv[-1]))


def worker(task):
    band, draw, counts = task
    result = []
    for skip in SKIPS:
        a, b = (estimate(c, skip) for c in counts)
        result.append(dict(birth_band=band, draw=draw, skip=skip,
                           kcor=b["growth"]/a["growth"],
                           anchor=b["anchor_value"]/a["anchor_value"],
                           endpoint_ratio=b["endpoint_value"]/a["endpoint_value"],
                           k0=a["k"], k2=b["k"], theta0=a["theta"], theta2=b["theta"],
                           status0=a["status"], status2=b["status"],
                           residual0=a["residual"], residual2=b["residual"],
                           bound0=a["bound"], bound2=b["bound"]))
    return result


def load(candidate, draws):
    source = candidate / "data/Czech/KCOR_CMR.xlsx"
    raw = pd.read_excel(source, sheet_name="2021_24",
                        usecols=["YearOfBirth","Dose","ISOweekDied","Alive","Dead"])
    raw["week"] = raw.ISOweekDied.astype(str).str.replace("-","",regex=False).str[:6].astype(int)
    raw = raw[raw.Dose.isin([0,2]) & raw.week.between(202124,202416)]
    groups = raw.groupby(["YearOfBirth","Dose","week"],as_index=False)[["Alive","Dead"]].sum()
    weeks = np.sort(groups.week.unique())
    assert len(weeks) == 149 and weeks[0] == 202124 and weeks[-1] == 202416
    rng = np.random.default_rng(SEED)
    # Retain the exact order from the archived S6 replay, including its RNG
    # consumption for unknown-age strata, but exclude them from every estimate.
    keys = [(yob,dose) for dose in (0,2) for yob in (1975,1980)]
    keys += [(int(yob),int(dose)) for (yob,dose),_ in groups.groupby(["YearOfBirth","Dose"])
             if (yob>0 or yob==-1) and (yob,dose) not in keys]
    observed = np.zeros((len(BANDS),2,2,len(weeks)),dtype=np.int64)
    sampled = np.zeros((len(BANDS),draws,2,2,len(weeks)),dtype=np.int64)
    for yob,dose in keys:
        x = groups[(groups.YearOfBirth==yob)&(groups.Dose==dose)].sort_values("week")
        np.testing.assert_array_equal(x.week, weeks)
        risk, dead = x.Alive.to_numpy(int), x.Dead.to_numpy(int)
        np.testing.assert_array_equal(risk[:-1]-dead[:-1],risk[1:])
        cells = np.r_[dead,risk[-1]-dead[-1]]
        assert (cells>=0).all() and cells.sum()==risk[0]
        counts = rng.multinomial(risk[0],cells/risk[0],size=draws) if risk[0] else np.zeros((draws,len(cells)),dtype=np.int64)
        risk_draw = np.cumsum(counts[:,::-1],axis=1)[:,::-1][:,:-1]
        targets = [BANDS.index(-2)] if yob>0 else []
        if yob>0:
            band=(yob-5)//10*10+5
            if band in BANDS:targets.append(BANDS.index(band))
        for i in targets:
            j=(0,2).index(dose)
            observed[i,j]+=[risk,dead]
            sampled[i,:,j,0]+=risk_draw
            sampled[i,:,j,1]+=counts[:,:-1]
    for j,dose in enumerate((0,2)):
        total=groups[(groups.YearOfBirth==-2)&(groups.Dose==dose)].set_index("week")[["Alive","Dead"]].reindex(weeks)
        unknown=groups[(groups.YearOfBirth==-1)&(groups.Dose==dose)].set_index("week")[["Alive","Dead"]].reindex(weeks,fill_value=0)
        np.testing.assert_array_equal((total-unknown).to_numpy().T,observed[-1,j])
    return weeks, observed, sampled, source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate",type=Path,default=DEFAULT_CANDIDATE)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--draws",type=int,default=DRAWS)
    parser.add_argument("--output-dir",type=Path,default=HERE)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    candidate=args.candidate.resolve()
    weeks, observed, samples, source=load(candidate,args.draws)
    initialize(candidate,weeks)
    points=pd.DataFrame([row for i,b in enumerate(BANDS) for row in worker((b,-1,observed[i]))])
    prior=json.loads((candidate/"analysis/early_calibrated_replays/s6/s6-all-window.json").read_text(encoding="utf-8"))
    old_points={int(p["birth_band"]):p["point"] for p in prior["ratios"] if p["mode"]=="all"}
    for _,p in points[points.skip.eq(2)].iterrows():
        np.testing.assert_allclose(p.kcor,old_points[int(p.birth_band)],rtol=1e-8,atol=1e-10)
    points.to_csv(args.output_dir/"skip-points.csv",index=False)
    print(points[["birth_band","skip","kcor","status0","status2","residual0","residual2"]].to_string(index=False),flush=True)
    tasks=((b,n,samples[i,n]) for i,b in enumerate(BANDS) for n in range(args.draws))
    rows=[]
    with ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(candidate,weeks)) as pool:
        for pos,batch in enumerate(pool.map(worker,tasks,chunksize=12),1):
            rows.extend(batch)
            if pos%100==0 or pos%args.draws==0 or pos==len(BANDS)*args.draws:
                pd.DataFrame(rows).to_csv(args.output_dir/"skip-partial.csv",index=False)
                print(f"Completed {pos}/{len(BANDS)*args.draws} matched fits",flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(args.output_dir/"skip-draws.csv",index=False)
    assert len(frame)==len(BANDS)*args.draws*len(SKIPS)
    if args.draws==999:
        original=pd.read_csv(candidate/"analysis/early_calibrated_replays/s6/s6-all-window-draws.csv")
        match=frame[frame.skip.eq(2)].merge(original,on=["birth_band","draw"],suffixes=("_new","_old"),validate="one_to_one")
        assert len(match)==len(BANDS)*args.draws
        np.testing.assert_allclose(match.kcor_new,match.kcor_old,rtol=1e-8,atol=1e-10)
        print("All default-skip draws agree with the archived S6 replay.",flush=True)
    summaries=[]
    for (band,skip),group in frame.groupby(["birth_band","skip"],sort=False):
        point=points[(points.birth_band==band)&(points.skip==skip)].iloc[0]
        valid=group.kcor.notna().sum()
        lo,hi=np.quantile(group.kcor,[.025,.975]) if valid==args.draws else (np.nan,np.nan)
        summaries.append(dict(birth_band=band,skip=skip,kcor=point.kcor,low95=lo,high95=hi,
            anchor=point.anchor,endpoint_ratio=point.endpoint_ratio,
            theta0=point.theta0,theta2=point.theta2,k0=point.k0,k2=point.k2,
            valid_draws=int(valid),residual_flagged=int((group.residual0|group.residual2).sum()),
            non_ok=int((group.status0.ne("ok")|group.status2.ne("ok")).sum()),
            point_status0=point.status0,point_status2=point.status2,
            point_residual0=point.residual0,point_residual2=point.residual2))
    summary=pd.DataFrame(summaries)
    summary.to_csv(args.output_dir/"skip-summary.csv",index=False)
    paired=frame.pivot(index=["birth_band","draw"],columns="skip",values="kcor")
    point_grid=summary.pivot(index="birth_band",columns="skip",values="kcor")
    differences=[]
    for band in BANDS:
        for skip in (0,4):
            delta=paired.xs(band)[skip]-paired.xs(band)[2]
            lo,hi=np.quantile(delta,[.025,.975]) if delta.notna().all() else (np.nan,np.nan)
            differences.append(dict(birth_band=band,skip=skip,
                difference=point_grid.loc[band,skip]-point_grid.loc[band,2],
                low95=lo,high95=hi,valid=int(delta.notna().sum())))
    pd.DataFrame(differences).to_csv(args.output_dir/"paired-skip-differences.csv",index=False)
    with source.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    provenance=dict(candidate=candidate.name,source_sha256=digest,seed=SEED,draws=args.draws,
                    enrollment="2021-W24",endpoint="2024-W16",population="known birth years",
                    alpha=1,optional_wave_active=False,skips=list(SKIPS),
                    anchor_weeks=[int(weeks[s+K.KCOR_NORMALIZATION_WEEKS-1]) for s in SKIPS],
                    origin_weeks=[int(weeks[s]) for s in SKIPS],
                    code_sha256={name:hashlib.sha256((candidate/"code"/name).read_bytes()).hexdigest()
                                 for name in ("KCOR.py","kcor_early_fit.py")})
    (args.output_dir/"skip-provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
