"""Locate the all-ages enrollment-date trend using the saved Czech sweep."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.environ.update(DATASET="Czech", KCOR_NPH_MODE="identified_only")
sys.path.insert(0, str(HERE / "code"))
import KCOR as K

PAIRS = ((1, 0), (2, 0), (2, 1))


def saved_histories():
    sources = [(HERE.parent / "czech-before-after-m185/revised.xlsx", [20, 24]),
               (HERE / "KCOR_shift_points.xlsx", [21, 22, 23, 25, 26, 27, 28])]
    cols = ["EnrollmentDate", "YearOfBirth", "Date", "Dose", "Alive", "Dead", "adj_cum_hazard"]
    parts = []
    for workbook, weeks in sources:
        frame = pd.read_excel(workbook, sheet_name="by_dose", usecols=cols)
        selected = frame.EnrollmentDate.isin([f"2021_{w}" for w in weeks]) & frame.YearOfBirth.eq(-2)
        parts.append(frame.loc[selected & frame.Dose.isin([0, 1, 2])].copy())
    return pd.concat(parts, ignore_index=True)


def refitted_curve(g, omit):
    cfg = K.get_gompertz_theta_fit_config()
    risk, dead = g.Alive.to_numpy(float), g.Dead.to_numpy(float)
    t = np.arange(len(g), dtype=float)
    iso = g.index.strftime("%G%V").astype(int).to_numpy()
    quiet = K._build_theta_quiet_mask(iso, t)[0]
    if omit is not None:
        quiet &= ~((iso >= omit[0]) & (iso <= omit[1]))
    h = np.where(t >= K.DYNAMIC_HVE_SKIP_WEEKS, K.hazard_from_mr(dead / risk), 0.)
    (rate, th), diag = K.fit_theta0_gompertz(h, t - K.DYNAMIC_HVE_SKIP_WEEKS, quiet,
        cfg["k_anchor_weeks"], cfg["gamma_per_week"], deaths_arr=dead, risk_arr=risk)
    if not diag["success"] or not np.isfinite(th) or th < 0:
        th = 0.
    th = K._apply_theta_degenerate_guard(th, K.get_theta_degenerate_fit_config())[0]
    curve = pd.Series(K.invert_gamma_frailty(np.cumsum(h), th), index=g.index)
    return curve, diag["status"], rate


def compare(curves, enrollment, clock, name, reference_start_week=None, endpoint_week=None, *, endpoint_date=None):
    origin = pd.Timestamp.fromisocalendar(2021, clock, 1)
    week = pd.Timedelta(weeks=1)
    # Cumulative hazards are recorded at the end of their labelled week.
    before = origin + (K.DYNAMIC_HVE_SKIP_WEEKS - 1) * week
    ref = origin + K.KCOR_NORMALIZATION_WEEKS_EFFECTIVE * week
    end = origin + 52 * week
    if endpoint_week is not None:
        end = pd.Timestamp.fromisocalendar(2022, endpoint_week, 1)
    if endpoint_date is not None:
        end = pd.Timestamp(endpoint_date)
    anchor_before = before
    if reference_start_week is not None:
        first = pd.Timestamp.fromisocalendar(2021, reference_start_week, 1)
        anchor_before = first - week
        ref = first + (K.KCOR_NORMALIZATION_WEEKS - 1) * week
    out = []
    for num, den in PAIRS:
        n, d = curves[num], curves[den]
        anchor_ratio = (n[ref] - n[anchor_before]) / (d[ref] - d[anchor_before])
        endpoint_ratio = (n[end] - n[before]) / (d[end] - d[before])
        out.append(dict(check=name, enrollment_week=enrollment, calendar_week=clock,
            dose_num=num, dose_den=den, reference_start=(anchor_before+week).date(), reference_end=ref.date(),
            accumulation_start=(before+week).date(), endpoint_date=end.date(), reference_ratio=anchor_ratio, endpoint_ratio=endpoint_ratio,
            kcor=endpoint_ratio / anchor_ratio))
    return out


def main():
    data = saved_histories()
    data["Date"] = pd.to_datetime(data.Date)
    archived = pd.read_csv(HERE / "matched_52week_points_all_dates.csv")
    archived = archived.loc[archived.YearOfBirth.eq(-2)].set_index(["EnrollmentDate", "Dose_num", "Dose_den"])
    results = []
    for week in range(20, 29):
        cohort = f"2021_{week}"
        curves, early_omitted, post_omitted, raw = {}, {}, {}, {}
        for dose in (0, 1, 2):
            g = data.loc[data.EnrollmentDate.eq(cohort) & data.Dose.eq(dose)].set_index("Date").sort_index()
            assert g.index[0] == pd.Timestamp.fromisocalendar(2021, week, 1)
            assert (g.index.to_series().diff().dropna() == pd.Timedelta(weeks=1)).all()
            curves[dose] = g.adj_cum_hazard
            fitted, _, _ = refitted_curve(g, None)
            np.testing.assert_allclose(fitted, curves[dose], rtol=1e-7, atol=1e-10)
            early_omitted[dose], _, _ = refitted_curve(g, (202126, 202136))
            post_omitted[dose], _, _ = refitted_curve(g, (202222, 202225))
            raw[dose] = pd.Series(K.hazard_from_mr(g.Dead.to_numpy() / g.Alive.to_numpy()), index=g.index).cumsum()
        ordinary = compare(curves, week, week, "as_run")
        for r in ordinary:
            a = archived.loc[(cohort, r["dose_num"], r["dose_den"])]
            np.testing.assert_allclose(r["kcor"], a.KCOR_point, atol=1e-8, rtol=0)
        results.extend(ordinary)
        results.extend(compare(early_omitted, week, week, "omit_2021_W26_W36_fit_window"))
        results.extend(compare(post_omitted, week, week, "omit_2022_W22_W25_fit_window"))
        results.extend(compare(curves, week, 28, "common_W28_calendar"))
        results.extend(compare(raw, week, week, "raw_hazard_own_calendar"))
        results.extend(compare(curves, week, week, "common_2022_W28_endpoint_only", endpoint_week=28))
        for start in (30, 31, 32, 33):
            results.extend(compare(curves, week, week, f"common_reference_W{start}_W{start+3}_only", reference_start_week=start))
        if week == 20:
            for clock in range(20, 29):
                results.extend(compare(curves, week, clock, "fixed_W20_cohorts"))
    checks = pd.DataFrame(results)
    assert len(checks) == 11 * 9 * 3 and checks.kcor.notna().all()
    checks.to_csv(HERE / "enrollment_window_checks.csv", index=False)
    print(checks.loc[checks.enrollment_week.isin([20,24,28]) & checks.calendar_week.isin([20,24,28])].
          pivot(index=["check","enrollment_week","calendar_week"], columns=["dose_num","dose_den"], values="kcor").round(5))


if __name__ == "__main__":
    main()
