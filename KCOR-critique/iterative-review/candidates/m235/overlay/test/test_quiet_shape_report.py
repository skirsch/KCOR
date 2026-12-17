"""Regression for the opening weeks in the normalized-shape report."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))


SHEET = "2021_24"
SKIP = 2
RATE = 0.005
THETA = 2.0
GAMMA = 0.085 / 52


def opening_fixture():
    dates = pd.date_range("2021-06-14", periods=13, freq="7D")
    exposure = RATE * np.expm1(GAMMA * np.arange(len(dates) - SKIP + 1)) / GAMMA
    ordinary = np.diff(np.log1p(THETA * exposure) / THETA)
    concentrated = ordinary.copy()
    concentrated[:4] = ordinary[:4].sum() * np.array([0.94, 0.02, 0.02, 0.02])
    groups = []
    for dose, pattern in [(0, ordinary), (2, concentrated)]:
        weekly = np.r_[np.zeros(SKIP), pattern]
        survivors = np.rint(10_000_000 * np.exp(-np.r_[0.0, np.cumsum(weekly)])).astype(int)
        groups.append(pd.DataFrame({
            "DateDied": dates, "ISOweekDied": dates.strftime("%G-%V"),
            "Sex": "F", "YearOfBirth": 1950, "Dose": dose,
            "Alive": survivors[:-1], "Dead": survivors[:-1] - survivors[1:],
        }))
    return pd.concat(groups, ignore_index=True)


def workbook_replay(K, monkeypatch, tmp_path, wave=False):
    monkeypatch.setenv("DATASET", "Czech")
    monkeypatch.setenv("KCOR_NPH_MODE", "forced_alpha" if wave else "off")
    monkeypatch.setenv("KCOR_AGGREGATE_SCOPE", "partial")
    monkeypatch.setenv("KCOR_BOOTSTRAP_LAYOUT", "disjoint")
    monkeypatch.setenv("KCOR_BOOTSTRAP_DRAWS", "0")
    monkeypatch.setattr(K, "DYNAMIC_HVE_SKIP_WEEKS", SKIP)
    monkeypatch.setattr(K, "MONTE_CARLO_MODE", False)
    monkeypatch.setattr(K, "ENROLLMENT_DATES", [SHEET])
    monkeypatch.setattr(K, "OVERRIDE_DOSE_PAIRS", [(2, 0)])
    monkeypatch.setattr(K, "OVERRIDE_YOBS", None)
    tmp_path.mkdir(parents=True, exist_ok=True)
    if wave:
        cfg = K.get_covid_correction_config()
        cfg.update(start_dt=datetime.fromisocalendar(2021, 32, 1),
                   end_dt=datetime.fromisocalendar(2021, 33, 1),
                   apply_alpha=1.0, apply_correction=True)
        monkeypatch.setattr(K, "get_covid_correction_config", lambda: cfg)

    frame = opening_fixture()
    source, output = tmp_path / "input.xlsx", tmp_path / "output.xlsx"
    frame.to_excel(source, sheet_name=SHEET, index=False)
    diagnostic = K._update_normalized_shape_diagnostics
    summary, trajectories = {}, {}

    def capture(df, params, label, gamma):
        diagnostic(df, params, label, gamma)
        for year in [1950, -2]:
            for dose in [0, 2]:
                p = params[(label, year, dose)]
                stem = f"{year}/{dose}"
                summary[stem] = {
                    "k": p["k_hat"], "theta": p["theta_applied"],
                    "fit_status": p["theta0_status"], "n_fit": p["n_obs"],
                    "weekly_screen": p["sampling_diagnostic"],
                    "shape": p["shape_windows"],
                }
                g = df.loc[df.YearOfBirth.eq(year) & df.Dose.eq(dose)].sort_values("t")
                trajectories[stem] = g.CH.tolist()

    monkeypatch.setattr(K, "_update_normalized_shape_diagnostics", capture)
    with (tmp_path / "console.log").open("w", encoding="utf-8") as log, redirect_stdout(log):
        result = K.process_workbook(str(source), str(output),
                                    log_filename=str(tmp_path / "workbook.log"), return_rows=True)
    assert trajectories and all(len(y) == 13 for y in trajectories.values())
    assert result.KCOR.notna().any()
    return summary, trajectories, result


@pytest.mark.parametrize("wave", [False, True])
def test_shape_report_covers_quiet_calibration_weeks(monkeypatch, tmp_path, wave):
    import KCOR as K

    summary, _, result = workbook_replay(K, monkeypatch, tmp_path, wave)
    for stratum in ("1950", "-2"):
        clean = summary[f"{stratum}/0"]["shape"]
        opening_spike = summary[f"{stratum}/2"]["shape"]
        expected = [(2, 7, 6), (10, 12, 3)] if wave else [(2, 12, 11)]
        for report in (clean, opening_spike):
            assert [(w["start_week"], w["end_week"], w["n_bins"]) for w in report] == expected
        assert clean[0]["max_abs_dev"] < 1e-5
        assert opening_spike[0]["max_abs_dev"] > 0.01
        assert not summary[f"{stratum}/2"]["weekly_screen"]["sampling_flag"]
        assert summary[f"{stratum}/2"]["n_fit"] == (5 if wave else 7)
    endpoint = result.loc[result.YearOfBirth.eq(1950)].sort_values("Date").KCOR.iloc[-1]
    assert endpoint == pytest.approx(1.0, abs=1e-10)


def test_shape_report_respects_designation_and_stops_at_exhaustion(monkeypatch):
    import KCOR as K

    monkeypatch.setattr(K, "get_covid_correction_config", lambda: None)
    monkeypatch.setattr(K, "MONTE_CARLO_MODE", False)
    monkeypatch.setattr(K, "DYNAMIC_HVE_SKIP_WEEKS", SKIP)
    weeks = np.arange(10.0)
    risk = [100] * 8 + [0, 0]
    base = RATE * np.expm1(GAMMA * np.maximum(0, weeks - SKIP + 1)) / GAMMA
    frame = pd.DataFrame({"t": weeks, "Alive": risk, "CH": base,
                          "YearOfBirth": 1950, "Dose": 0})
    # Week 3 falls outside the designated window. Weeks 8 and 9 are beyond exhaustion.
    params = {(SHEET, 1950, 0): {"k_hat": RATE, "shape_quiet_weeks": [0, 1, 2, 4, 5, 6, 7, 8, 9]}}
    K._update_normalized_shape_diagnostics(frame, params, SHEET, GAMMA)
    windows = params[(SHEET, 1950, 0)]["shape_windows"]
    assert [(w["start_week"], w["end_week"]) for w in windows] == [(2, 2), (4, 7)]
    assert all(w["max_abs_dev"] < 1e-12 for w in windows)

