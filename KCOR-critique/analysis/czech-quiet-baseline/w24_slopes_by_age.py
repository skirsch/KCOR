"""Estimate the corrected and residual quiet-week slopes in all Czech W24 birth bands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.update(DATASET="Czech", KCOR_NPH_MODE="identified_only")

import numpy as np
import pandas as pd
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
CANDIDATE = Path(os.environ.get("KCOR_REVIEW_EDITION", Path.cwd())).resolve()
HISTORIES = HERE / "2021-w24-dose0-history-counts.npz"
DRAWS = 999
SEED = 20261202
FIELDS = ("log_hazard_slope", "event_time_slope", "k", "theta", "fit_status", "residual_flag")


def initialize(weeks):
    global K, rebased, quiet, cfg, guard, projection, time, iso
    os.chdir(CANDIDATE)
    sys.path.insert(0, str(CANDIDATE / "code"))
    import KCOR as K
    t = np.arange(len(weeks), dtype=float)
    iso = np.char.replace(weeks, "-", "").astype(np.int64)
    rebased = t - K.DYNAMIC_HVE_SKIP_WEEKS
    quiet, _, _ = K._build_theta_quiet_mask(iso, t)
    quiet &= rebased >= 0
    assert int(quiet.sum()) == 41
    cfg = K.get_gompertz_theta_fit_config()
    assert not K.get_covid_correction_config()["apply_correction"]
    assert np.isclose(cfg["gamma_per_week"] * 52, .085)
    guard = K.get_theta_degenerate_fit_config()
    time = rebased[quiet] / 52
    time -= time.mean()
    projection = time / (time @ time)


def count_slope(deaths, exposure):
    """Free log-hazard slope with weekly counts, including weeks with no deaths."""
    if deaths.sum() == 0:
        return np.nan
    center = (time @ deaths) / deaths.sum()

    def score(slope):
        weights = exposure * np.exp(slope * time)
        return (time @ weights) / weights.sum() - center

    if not score(-40) < 0 < score(40):
        return np.nan
    return brentq(score, -40, 40, xtol=1e-12)


def estimate(counts):
    risk, deaths = counts
    if np.any(risk[quiet] <= 0):
        return np.nan, np.nan, np.nan, np.nan, "empty_risk_set", False
    rates = np.divide(deaths, risk, out=np.zeros_like(rebased), where=risk > 0)
    h = np.where(rebased >= 0, K.hazard_from_mr(rates), 0.)
    (k, theta), diag = K.fit_theta0_gompertz(
        h, rebased, quiet, cfg["k_anchor_weeks"], cfg["gamma_per_week"],
        deaths_arr=deaths, risk_arr=risk, iso_week=iso,
    )
    if not diag["success"] or diag["status"] == "insufficient_deaths":
        return np.nan, np.nan, k, np.nan, diag["status"], bool(diag.get("sampling_flag"))
    theta = K._apply_theta_degenerate_guard(theta, guard)[0]
    cumulative = K.invert_gamma_frailty(np.cumsum(h), theta)
    weekly = np.diff(cumulative, prepend=0.)[quiet]
    # This is the same slope estimated in the original 1950s plot.
    direct = float(projection @ np.log(weekly)) if (weekly > 0.).all() else np.nan
    # Count-weighted log-linear slope. When deaths are positive, deaths/exposure
    # equals the corrected hazard. Otherwise use the continuous limit at zero.
    entry = np.r_[0., np.cumsum(h)[:-1]][quiet]
    exposure = risk[quiet] * np.exp(-theta * entry)
    deaths = deaths[quiet]
    np.divide(deaths, weekly, out=exposure, where=weekly > 0.)
    fitted = count_slope(deaths, exposure)
    return direct, fitted, k, theta, diag["status"], bool(diag.get("sampling_flag"))


def evaluate(task):
    name, first, counts = task
    rows = [(name, first + index, *estimate(history)) for index, history in enumerate(counts)]
    return rows


def sample_groups(weeks, bands, counts):
    rng = np.random.default_rng([SEED, 202124])
    all_samples = np.empty((len(bands), DRAWS + 1, 2, len(weeks)), dtype=np.int64)
    all_samples[:, 0] = counts
    # Retain the exact matched resamples from the previous 1950-1959 figure.
    order = [1950, 1955, *[band for band in bands if band not in (1950, 1955)]]
    for band in order:
        idx = np.flatnonzero(bands == band).item()
        at_risk, deaths = counts[idx]
        cells = np.r_[deaths, at_risk[-1] - deaths[-1]]
        assert (cells >= 0).all() and cells.sum() == at_risk[0]
        sampled = rng.multinomial(at_risk[0], cells / at_risk[0], size=DRAWS) if at_risk[0] else np.zeros((DRAWS, len(cells)), dtype=np.int64)
        all_samples[idx, 1:, 0] = np.cumsum(sampled[:, ::-1], axis=1)[:, ::-1][:, :-1]
        all_samples[idx, 1:, 1] = sampled[:, :-1]
    groups = [("all_known", "pooled", bands)]
    for dec in np.unique(bands // 10 * 10):
        selected = bands[(bands // 10 * 10) == dec]
        if len(selected) > 1:
            groups.append((f"{dec}-{dec+9}", "decade", selected))
    groups.extend((f"{band}-{band+4}", "five_year", np.array([band])) for band in bands)
    result = {}
    for name, category, selected in groups:
        result[name] = category, all_samples[np.isin(bands, selected)].sum(axis=0)
    return result


def summarize(name, category, raw, frame):
    actual = frame.loc[frame.draw.eq(0)].iloc[0]
    boot = frame.loc[frame.draw.ne(0)]
    assert len(boot) == DRAWS
    method = "log_hazard_slope"
    valid = int(boot[method].notna().sum())
    if not np.isfinite(actual[method]) or valid < DRAWS:
        method = "event_time_slope"
        valid = int(boot[method].notna().sum())
    value = actual[method]
    if np.isfinite(value) and valid > 1:
        lo, hi = boot[method].quantile([.025,.975])
    else:
        lo, hi = np.nan, np.nan
    return dict(
        group=name, category=category, people=int(raw[0,0]),
        quiet_deaths=int(raw[1,quiet].sum()), zero_death_quiet_weeks=int((raw[1,quiet]==0).sum()),
        method=method if np.isfinite(value) else "unavailable",
        corrected_slope=value, lower95=lo, upper95=hi,
        residual_slope=value-.085, residual_lower95=lo-.085, residual_upper95=hi-.085,
        fit_status=actual.fit_status, point_residual_flag=bool(actual.residual_flag),
        bootstrap_valid=valid, bootstrap_flagged=int(boot.residual_flag.sum()),
        bootstrap_non_ok=int(boot.fit_status.ne("ok").sum()),
        k=actual.k, theta=actual.theta,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with np.load(HISTORIES) as histories:
        weeks, bands, counts = histories["weeks"], histories["bands"], histories["counts"]
    initialize(weeks)
    groups = sample_groups(weeks, bands, counts)
    jobs = [(name, first, values[first:first+125]) for name, (_, values) in groups.items()
            for first in range(0, len(values), 125)]
    results = {name: [] for name in groups}
    summaries = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(weeks,)) as pool:
        for rows in pool.map(evaluate, jobs, chunksize=1):
            name = rows[0][0]
            results[name].extend(rows)
            if len(results[name]) == DRAWS+1:
                category, counts = groups[name]
                frame = pd.DataFrame(results[name], columns=["group", "draw", *FIELDS])
                summaries[name] = summarize(name, category, counts[0], frame)
                print(name, json.dumps(summaries[name]), flush=True)
    ordered = [summaries[name] for name in groups]
    with (HERE / "results.json").open() as stream:
        earlier = next(item for item in json.load(stream)["fits"] if item["enrollment"] == "2021-24")
    result = summaries["1950-1959"]
    np.testing.assert_allclose(
        [result[key] for key in ("corrected_slope", "lower95", "upper95")],
        [earlier["annual_log_hazard_slope"], *earlier["annual_log_hazard_slope_interval"]],
        rtol=1e-10, atol=1e-12,
    )
    pd.DataFrame(ordered).to_csv(HERE / "w24-corrected-and-residual-slopes-by-age.csv", index=False)
    pd.DataFrame([row for group in groups for row in results[group]], columns=["group","draw",*FIELDS]).to_csv(
        HERE / "w24-slope-bootstrap-by-age.csv", index=False,
    )


if __name__ == "__main__":
    main()
