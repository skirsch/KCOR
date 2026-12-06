"""Matched person-bootstrap intervals for two references in the archived all-ages sweep."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from check_enrollment_windows import HERE, K


ROOT = HERE.parents[1]
ORIGINAL = ROOT / "data/Czech/KCOR_CMR.xlsx"
SHIFTED = HERE / "KCOR_CMR.xlsx"
DRAWS = 999
SEED = 33080
END = pd.Timestamp("2022-12-26")
CHECKPOINT = HERE / "january_reference_draws"


def read_counts(week):
    source = ORIGINAL if week in (20, 24) else SHIFTED
    sheet = f"2021_{week}"
    frame = pd.read_excel(source, sheet_name=sheet,
                          usecols=["DateDied", "YearOfBirth", "Dose", "Alive", "Dead"])
    frame["DateDied"] = pd.to_datetime(frame.DateDied)
    start = pd.Timestamp.fromisocalendar(2021, week, 1)
    frame = frame.loc[frame.Dose.isin([0, 2]) & frame.DateDied.ge(start)]
    dates = pd.DatetimeIndex(sorted(frame.DateDied.unique()))
    assert dates[0] == start, (sheet, dates[0], start)
    assert np.all(np.diff(dates.to_numpy()) == np.timedelta64(7, "D"))
    assert END in dates and {0, 2} == set(frame.Dose)
    samples = []
    observed = []
    for dose in (0, 2):
        block = frame.loc[frame.Dose.eq(dose)]
        strata = block.loc[block.YearOfBirth.gt(0) | block.YearOfBirth.eq(-1)]
        by_age = strata.groupby(["YearOfBirth", "DateDied"])[["Alive", "Dead"]].sum()
        rng = np.random.default_rng(np.random.SeedSequence([SEED, week, dose]))
        total = np.zeros((len(dates), 2), dtype=np.int64)
        draws = np.zeros((DRAWS, len(dates), 2), dtype=np.int64)
        # Production draws once within each birth band and dose. The all-ages
        # fitter uses only the weekly totals, so collapsing sex, DCCI and cause
        # cells first gives the same marginal multinomial distribution.
        for _, counts in by_age.groupby(level=0):
            values = counts.droplevel(0).reindex(dates).to_numpy()
            assert np.isfinite(values).all() and np.array_equal(values, values.astype(np.int64))
            risk, deaths = values.astype(np.int64).T
            np.testing.assert_array_equal(risk[:-1] - deaths[:-1], risk[1:])
            cells = np.r_[deaths, risk[-1] - deaths[-1]]
            assert np.all(cells >= 0) and cells.sum() == risk[0]
            n = int(cells.sum())
            if n:
                sampled = rng.multinomial(n, cells / n, size=DRAWS)
                draws[:, :, 0] += sampled[:, ::-1].cumsum(axis=1)[:, ::-1][:, :-1]
                draws[:, :, 1] += sampled[:, :-1]
            total += values.astype(np.int64)
        supplied = (block.loc[block.YearOfBirth.eq(-2)]
                    .groupby("DateDied")[["Alive", "Dead"]].sum().reindex(dates).to_numpy())
        if block.YearOfBirth.eq(-2).any():
            np.testing.assert_array_equal(total, supplied)
        observed.append(total)
        samples.append(draws)
    return dates, observed, samples


def run_enrollment(week):
    point_rows = pd.read_csv(HERE / "january_2023_fitted_reference_checks.csv")
    saved = point_rows.loc[point_rows.check.eq("fixed_endpoint_own_calendar") &
                           point_rows.enrollment_week.eq(week)].iloc[0]
    dates, observed, samples = read_counts(week)
    weeks = np.arange(len(dates), dtype=float)
    iso = dates.strftime("%G%V").astype(int).to_numpy()
    quiet = K._build_theta_quiet_mask(iso, weeks)[0]
    config = K.get_gompertz_theta_fit_config()
    guard = K.get_theta_degenerate_fit_config()
    skip = K.DYNAMIC_HVE_SKIP_WEEKS
    reference = K.KCOR_NORMALIZATION_WEEKS_EFFECTIVE
    endpoint = dates.get_loc(END)
    assert dates[reference].date().isoformat() == saved.reference_end

    def fit(counts):
        risk, deaths = counts.T
        assert (risk > 0).all()
        h = np.where(weeks >= skip, K.hazard_from_mr(deaths / risk), 0.)
        (rate, variance), diag = K.fit_theta0_gompertz(
            h, weeks - skip, quiet, config["k_anchor_weeks"], config["gamma_per_week"],
            deaths_arr=deaths, risk_arr=risk)
        variance = variance if diag["success"] and np.isfinite(variance) and variance >= 0 else 0.
        variance = K._apply_theta_degenerate_guard(variance, guard)[0]
        cumulative = K.invert_gamma_frailty(np.cumsum(h), variance)
        reliable_rate = diag["success"] and np.isfinite(rate) and rate > 0
        return (cumulative[reference], cumulative[endpoint], rate if reliable_rate else np.nan,
                diag["status"], bool(diag.get("sampling_flag", False)))

    def paired(dose0, dose2):
        ref0, end0, k0, status0, flag0 = fit(dose0)
        ref2, end2, k2, status2, flag2 = fit(dose2)
        ref_ratio, end_ratio, fitted_ratio = ref2 / ref0, end2 / end0, k2 / k0
        return dict(endpoint_ratio=end_ratio, reference_ratio=ref_ratio, fitted_reference_ratio=fitted_ratio,
                    kcor=end_ratio / ref_ratio, fitted_reference_kcor=end_ratio / fitted_ratio,
                    k0=k0, k2=k2, status0=status0, status2=status2, residual0=flag0, residual2=flag2)

    point = paired(*observed)
    fields = ["endpoint_ratio", "reference_ratio", "fitted_reference_ratio", "kcor", "fitted_reference_kcor", "k0", "k2"]
    np.testing.assert_allclose([point[k] for k in fields], [float(saved[k]) for k in fields],
                               rtol=1e-7, atol=1e-10)
    print(f"W{week}: input and point estimates verified.", flush=True)
    values = pd.DataFrame(paired(a, b) for a, b in zip(*samples, strict=True))
    values.insert(0, "draw", np.arange(DRAWS))
    values.insert(0, "enrollment_week", week)
    output = CHECKPOINT / f"W{week}.csv"
    temp = output.with_suffix(".tmp")
    values.to_csv(temp, index=False)
    temp.replace(output)
    print(f"W{week}: {len(values)} paired refits saved.", flush=True)
    return week


def main():
    CHECKPOINT.mkdir(exist_ok=True)
    manifest_path = CHECKPOINT / "settings.json"
    inputs = (ORIGINAL, SHIFTED, HERE / "code/KCOR.py", HERE / "data/Czech/Czech.yaml",
              HERE / "january_2023_fitted_reference_checks.csv")
    hashes = {}
    for path in inputs:
        with path.open("rb") as handle:
            hashes[str(path.relative_to(ROOT))] = hashlib.file_digest(handle, "sha256").hexdigest()
    metadata = dict(seed=SEED, draws=DRAWS, endpoint_week_ending="2023-01-01",
                    population="Archived all ages, doses 2 and 0", inputs=hashes)
    if manifest_path.is_file():
        assert json.loads(manifest_path.read_text(encoding="utf-8")) == metadata
    else:
        manifest_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    completed = set()
    for week in range(20, 29):
        path = CHECKPOINT / f"W{week}.csv"
        if path.is_file():
            data = pd.read_csv(path)
            assert list(data.draw) == list(range(DRAWS)) and data.enrollment_week.eq(week).all()
            completed.add(week)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(run_enrollment, sorted(set(range(20, 29)) - completed)))

    saved = pd.read_csv(HERE / "january_2023_fitted_reference_checks.csv")
    saved = saved.loc[saved.check.eq("fixed_endpoint_own_calendar")].set_index("enrollment_week")
    summary = []
    for week in range(20, 29):
        draws = pd.read_csv(CHECKPOINT / f"W{week}.csv")
        row = {"enrollment_week": week}
        for metric, anchor in (("kcor", "reference_ratio"), ("fitted_reference_kcor", "fitted_reference_ratio")):
            values = draws[metric].to_numpy()
            lower, upper = np.quantile(values, [.025, .975]) if np.isfinite(values).all() else (np.nan, np.nan)
            row.update({metric: saved.at[week, metric], f"{metric}_low95": lower, f"{metric}_high95": upper,
                        f"{metric}_valid_draws": int(np.isfinite(values).sum()), anchor: saved.at[week, anchor]})
        row["residual_flagged_draws"] = int((draws.residual0 | draws.residual2).sum())
        row["non_ok_fit_draws"] = int((draws.status0.ne("ok") | draws.status2.ne("ok")).sum())
        summary.append(row)
    table = pd.DataFrame(summary)
    table.to_csv(HERE / "january_2023_reference_intervals.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
