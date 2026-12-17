"""Regression tests for ordinary and ancillary workbook reporting."""

from contextlib import redirect_stderr, redirect_stdout
import io
import numpy as np
import pandas as pd

from test_round7_workbook import K, input_frame


def test_round21_reporting(tmp_path, monkeypatch):
    for name, value in (("KCOR_NPH_MODE", "off"), ("KCOR_BOOTSTRAP_DRAWS", "0"),
                        ("KCOR_BOOTSTRAP_LAYOUT", "disjoint"), ("SENSITIVITY_ANALYSIS", "0")):
        monkeypatch.setenv(name, value)
    sheet = "2021_24"
    monkeypatch.setattr(K, "MONTE_CARLO_MODE", False)
    monkeypatch.setattr(K, "ENROLLMENT_DATES", [sheet])
    monkeypatch.setattr(K, "OVERRIDE_DOSE_PAIRS", [(1, 0)])
    monkeypatch.setattr(K, "OVERRIDE_YOBS", None)
    monkeypatch.setattr(K, "NEGATIVE_CONTROL_MODE", 0)
    monkeypatch.setattr(K, "get_reporting_date", lambda _: "2022-06-13")

    dates = pd.date_range("2021-06-14", periods=160, freq="7D")
    gamma = .085 / 52
    cumulative = .0005 * np.expm1(gamma * np.arange(161)) / gamma
    alive = np.rint(200_000 * (1 + 3 * cumulative) ** (-1 / 3)).astype(int)
    base = pd.concat([
        pd.DataFrame(dict(YearOfBirth=age, Dose=dose, Sex="O", DateDied=dates,
                          ISOweekDied=dates.strftime("%G-%V"), Alive=alive[:-1], Dead=-np.diff(alive)))
        for age in (1940, 1950) for dose in (0, 1)
    ], ignore_index=True)
    frame = base.copy()
    arm = frame.YearOfBirth.eq(1940) & frame.Dose.eq(1)
    shock = pd.Timestamp("2023-05-15")
    frame.loc[arm & frame.DateDied.eq(shock), "Dead"] += 250
    frame.loc[arm & frame.DateDied.gt(shock), "Alive"] -= 250

    def run(frame, directory, *, written=True):
        directory.mkdir()
        source = directory / "input.xlsx"
        destination = directory / "result.xlsx"
        frame.to_excel(source, sheet_name=sheet, index=False)
        with redirect_stdout(io.StringIO()) as log, redirect_stderr(io.StringIO()):
            result = K.process_workbook(str(source), str(destination),
                                        str(directory / "run.log"), return_rows=not written)
        return result, log.getvalue()

    monkeypatch.setenv("KCOR_BOOTSTRAP_DRAWS", "5")
    monkeypatch.setenv("KCOR_BOOTSTRAP_WORKERS", "1")
    _, log = run(frame, tmp_path / "ordinary")
    monkeypatch.setenv("KCOR_BOOTSTRAP_DRAWS", "0")
    full = pd.read_excel(tmp_path / "ordinary/result.xlsx", sheet_name="dose_pairs")
    summary = pd.read_excel(tmp_path / "ordinary/KCOR_summary.xlsx", sheet_name=sheet)
    columns = ["residual_screen_flag", "residual_screen_unavailable", "CI_residual_flagged_draws",
               "CI_residual_unavailable_draws", "gap_assumption_status", "CI_method"]
    points = full.loc[full.Date.eq(pd.Timestamp("2022-06-13")) & full.YearOfBirth.isin([1940, 1950])]
    assert len(points) == 2
    for _, point in points.iterrows():
        row = summary.loc[summary.YearOfBirth.eq(point.population_label)].iloc[0]
        for col in columns:
            assert row[col] == point[col], (col, row[col], point[col])
        assert bool(point.residual_screen_flag) == (point.YearOfBirth == 1940)
    assert points.loc[points.YearOfBirth.eq(1940), "CI_residual_flagged_draws"].iloc[0] > 0
    assert "residual_flag=True" in log and "gap=" in log

    altered = frame.copy()
    altered.loc[arm, "ISOweekDied"] = (altered.loc[arm, "DateDied"] + pd.Timedelta(weeks=8)).dt.strftime("%G-%V")
    good, _ = run(frame, tmp_path / "good", written=False)
    bad, log = run(altered, tmp_path / "bad", written=False)
    np.testing.assert_allclose(good.KCOR, bad.KCOR, equal_nan=True)
    assert "corrected 160 ISOweekDied labels" in log
    direct = bad[bad.YearOfBirth.isin([1940, 1950])]
    canonical = pd.to_datetime(direct.Date).dt.strftime("%G-%V")
    for col in ("ISOweekDied_x", "ISOweekDied_y"):
        assert direct[col].eq(canonical).all()

    monkeypatch.setattr(K, "NEGATIVE_CONTROL_MODE", 1)
    run(frame, tmp_path / "negative_identified")
    identified = pd.read_excel(tmp_path / "negative_identified/result.xlsx")
    assert len(identified) == 2 and identified.endpoint_status.eq("ok").all()
    assert identified.residual_screen_flag.eq(identified.Dose.eq(1)).all()

    # Reproduce the short-history negative control from the original review.
    short_sheet = "2023_01"
    sheet = short_sheet
    monkeypatch.setattr(K, "ENROLLMENT_DATES", [short_sheet])
    monkeypatch.setattr(K, "get_reporting_date", lambda _: "2023-05-15")
    run(input_frame(short_sheet), tmp_path / "negative")
    negative = pd.read_excel(tmp_path / "negative/result.xlsx")
    assert len(negative) == 2 and np.isfinite(negative.KCOR).all()
    assert negative.endpoint_status.eq("fit_flagged (audit-only)").all()
    assert negative.theta0_status_num.eq("NOT_IDENTIFIED").all()
    assert negative.theta0_status_den.eq("NOT_IDENTIFIED").all()
    assert negative.gap_assumption_status.eq("not_assessed").all()
    assert negative.residual_screen_unavailable.all()
