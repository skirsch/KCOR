"""Backtest the Czech S6 quiet-window mortality forecasts and inspect the error."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from paired_window_bootstrap import DEFAULT_CANDIDATE, DOSES, FIRST_WEEK, HERE, LAST_WEEK, cohort_draws
import paired_window_bootstrap as paired
import numpy as np
import pandas as pd


PERIODS = ((202319, 202340), (202411, 202414))
SLOPES = (.065, .085, .105)


def initialize(candidate, weeks):
    global K, TIME, WEEKS
    paired.initialize(candidate, weeks)
    K = paired.fitter
    WEEKS = weeks
    TIME = np.arange(len(weeks), dtype=float) - K.DYNAMIC_HVE_SKIP_WEEKS


def forecast(counts, period, annual_slope=.085, training="earlier"):
    risk, dead = counts
    hazard = np.where(TIME >= 0, K.hazard_from_mr(dead / risk), 0.)
    start, stop = np.flatnonzero((WEEKS >= period[0]) & (WEEKS <= period[1]))[[0, -1]]
    quiet = K._build_theta_quiet_mask(WEEKS, TIME)[0]
    if training == "earlier":
        quiet &= WEEKS < period[0]
    elif training == "omit":
        quiet[start:stop+1] = False
    fit_end = start if training == "earlier" else len(risk)
    gamma = annual_slope / 52
    cfg = K.get_gompertz_theta_fit_config()
    (rate, theta), diag = K.fit_theta0_gompertz(
        hazard[:fit_end], TIME[:fit_end], quiet[:fit_end], cfg["k_anchor_weeks"], gamma,
        deaths_arr=dead[:fit_end], risk_arr=risk[:fit_end])
    if not diag["success"]:
        raise ValueError(f"Failed forecast training fit: {diag['status']}")
    theta, _, _ = K._apply_theta_degenerate_guard(theta, K.get_theta_degenerate_fit_config())
    observed_hazard = hazard[:start].sum()
    step = np.arange(stop - start + 2)
    exposure = rate * np.exp(gamma * TIME[start]) * np.expm1(gamma * step) / gamma
    exposure *= np.exp(-theta * observed_hazard)
    curve = np.log1p(theta * exposure) / theta if theta else exposure
    expected = risk[start] * np.exp(-curve[:-1]) * (-np.expm1(-np.diff(curve)))
    return expected, dict(k=float(rate), theta=float(theta), training_weeks=int(sum(diag["fit_mask_theta"])),
                          fit_status=diag["status"], entry_risk=int(risk[start]))


def bootstrap_forecasts(counts):
    estimates = []
    for period in PERIODS:
        holdout = (WEEKS >= period[0]) & (WEEKS <= period[1])
        for dose, arm in zip(DOSES, counts):
            prediction, _ = forecast(arm, period)
            estimates.append((dose, period[0], prediction.sum(), arm[1, holdout].sum()))
    return estimates


def unknown_age_forecast(counts):
    period = PERIODS[0]
    expected, _ = forecast(counts, period)
    observed = counts[1, (WEEKS >= period[0]) & (WEEKS <= period[1])].sum()
    return expected.sum(), observed, observed - expected.sum()


def grouped_counts(raw, weeks):
    raw = raw.copy()
    raw["week"] = raw.ISOweekDied.astype(str).str.replace("-", "", regex=False).str[:6].astype(int)
    raw = raw[raw.Dose.isin(DOSES) & raw.week.between(FIRST_WEEK, LAST_WEEK)].copy()
    year = raw.YearOfBirth
    raw["age_group"] = np.select(
        [year.eq(-2), year.eq(-1), year.between(1, 1924), year.gt(1984)],
        ["All ages", "Unknown age", "100+", "Under 40"],
        default=""
    )
    core = year.between(1925, 1984)
    band = ((2024 - year) // 10) * 10
    raw.loc[core, "age_group"] = band[core].astype(str) + "–" + (band[core] + 9).astype(str)
    raw = raw[year.gt(0) | year.isin([-1, -2])]
    grouped = raw.groupby(["Dose", "age_group", "week"])[["Alive", "Dead", "Dead_COVID"]].sum()
    for (dose, age), g in grouped.groupby(level=["Dose", "age_group"]):
        history = g.droplevel(["Dose", "age_group"]).reindex(weeks, fill_value=0).astype(int)
        risk, dead = history[["Alive", "Dead"]].to_numpy().T
        np.testing.assert_array_equal(risk[:-1] - dead[:-1], risk[1:])
        if risk[0] and np.all(risk > 0):
            yield dose, age, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--unknown-age", action="store_true", help="Bootstrap the independently audited unknown-age group")
    parser.add_argument("--known-age", type=Path, help="Run the two forecasts with known birth years and save results here")
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    if args.unknown_age:
        frame = pd.read_csv(HERE / "unknown_age_weekly_registry.csv")
        weeks = frame.week.str.replace("-", "", regex=False).astype(int).to_numpy()
        risk, deaths = frame[["opening", "deaths"]].to_numpy().T
        cells = np.r_[deaths, risk[-1] - deaths[-1]]
        assert (cells >= 0).all() and cells.sum() == risk[0]
        rng = np.random.default_rng(paired.SEED)
        sampled = rng.multinomial(risk[0], cells / risk[0], size=paired.N_DRAWS)
        survival = sampled[:, ::-1].cumsum(axis=1)[:, ::-1][:, :-1]
        draws = np.stack([survival, sampled[:, :-1]], axis=1)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                 initargs=(candidate, weeks)) as pool:
            output = list(pool.map(unknown_age_forecast, draws, chunksize=8))
        intervals = pd.DataFrame(output, columns=["expected", "deaths", "error"]).quantile([.025, .5, .975])
        intervals.to_csv(HERE / "unknown_age_forecast_intervals.csv")
        print(intervals.to_string(), flush=True)
        return
    source = candidate / "data/Czech/KCOR_CMR.xlsx"
    cols = ["YearOfBirth", "Dose", "ISOweekDied", "Alive", "Dead", "Dead_COVID"]
    raw = pd.read_excel(source, sheet_name="2021_24", usecols=cols)
    weeks, observed, draws = cohort_draws(source, raw, known_age_only=bool(args.known_age))
    initialize(candidate, weeks)

    forecasts = []
    groups = grouped_counts(raw, weeks) if args.known_age is None else ()
    for dose, age, history in groups:
        counts = history[["Alive", "Dead"]].to_numpy().T
        if age == "All ages":
            np.testing.assert_array_equal(counts, observed[DOSES.index(dose)])
        for period in PERIODS:
            holdout = (weeks >= period[0]) & (weeks <= period[1])
            pred, parameters = forecast(counts, period)
            for week, expected in zip(weeks[holdout], pred):
                row = history.loc[week]
                forecasts.append(dict(dose=dose, age_group=age, period=period[0], week=week,
                                      opening=row.Alive, expected=expected, deaths=row.Dead,
                                      covid_marked=row.Dead_COVID, **parameters))
    work = args.known_age or HERE
    work.mkdir(parents=True, exist_ok=True)
    if forecasts:
        weekly = pd.DataFrame(forecasts)
        weekly.to_csv(work / "forecast_weekly.csv", index=False)
        summary = weekly.groupby(["period", "dose", "age_group"])[["expected", "deaths", "covid_marked"]].sum()
        summary["error"] = summary.deaths - summary.expected
        summary.to_csv(work / "forecast_by_age.csv")
        print(summary.to_string(), flush=True)
    else:
        pd.DataFrame(bootstrap_forecasts(observed), columns=["dose", "period", "expected", "deaths"]).to_csv(
            work / "forecast_points.csv", index=False)

    slopes = []
    for index, dose in enumerate(DOSES):
        for period in PERIODS:
            for slope in SLOPES:
                counts, params = forecast(observed[index], period, annual_slope=slope)
                slopes.append(dict(dose=dose, period=period[0], annual_slope=slope,
                                   forecast=float(counts.sum()), **params))
            counts, params = forecast(observed[index], period, training="omit")
            slopes.append(dict(dose=dose, period=period[0], annual_slope=.085,
                               fit="all other windows", forecast=float(counts.sum()), **params))
    pd.DataFrame(slopes).to_csv(work / "forecast_fit_sensitivity.csv", index=False)

    output = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(candidate, weeks)) as pool:
        for draw, records in enumerate(pool.map(bootstrap_forecasts, draws, chunksize=8)):
            for dose, period, expected, deaths in records:
                output.append(dict(draw=draw, dose=dose, period=period, expected=expected,
                                   deaths=deaths, error=deaths-expected))
            if (draw + 1) % 250 == 0:
                print(f"Completed {draw+1} forecast draws.", flush=True)
    results = pd.DataFrame(output)
    results.to_csv(work / "forecast_bootstrap_draws.csv", index=False)
    intervals = results.groupby(["dose", "period"])[["expected", "deaths", "error"]].quantile([.025, .5, .975])
    intervals.to_csv(work / "forecast_intervals.csv")
    print(intervals.to_string(), flush=True)


if __name__ == "__main__":
    main()
