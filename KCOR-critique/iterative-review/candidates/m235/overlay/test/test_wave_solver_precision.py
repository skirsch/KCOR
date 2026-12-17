"""Regression tests for hazard-verified weekly inversion (22.4)."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import kcor_survivor as survivor
import KCOR


def test_tiny_wave_exposure_reproduces_independent_hazard():
    baseline = 0.0001 * np.expm1((0.085 / 52) * 7) / (0.085 / 52)
    target = 0.0008398540029428232  # Independent integration of the Round 22 case.
    distribution = survivor.Survival(theta=100.0, alpha=6.0)
    fitting = distribution.increase(baseline, 0.0, target, 1, target)
    reporting = survivor.solve_increase(
        lambda exposure: distribution.hazard(baseline, exposure), target, target
    )
    np.testing.assert_allclose([fitting, reporting], 1e-15, rtol=1e-7, atol=0)
    assert abs(distribution.hazard(baseline, fitting) - target) < 1e-12


def test_solver_rejects_exposure_that_cannot_match_target_hazard():
    # A step function brackets the target without ever attaining it.
    with pytest.raises(ArithmeticError, match="does not reproduce"):
        survivor.solve_increase(lambda value: 0.0 if value < 1e-15 else 1.0, 0.5, 1e-8)


def test_unresolved_week_is_unavailable_in_correction(monkeypatch):
    def fail(*args, **kwargs):
        raise ArithmeticError("simulated unresolved root")

    monkeypatch.setattr(survivor, "solve_increase", fail)
    times = np.arange(6)
    dates = np.datetime64("2021-06-14") + times * np.timedelta64(7, "D")
    original = 0.001 * (times + 1)
    corrected, diag = KCOR.apply_nph_correction_post_inversion(
        original, times, dates, 2.0, 1.18, dates[3], dates[3],
        0.001, 0.085 / 52, t_rebased=times
    )
    np.testing.assert_array_equal(corrected[:3], original[:3])
    assert np.isnan(corrected[3:]).all()
    assert diag["correction_mode"] == "numerical_range"
    assert diag["solver_error"] == "simulated unresolved root"
