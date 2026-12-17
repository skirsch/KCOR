"""Regression coverage for opening survival calibration and the wave shortcut."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import KCOR


GAMMA = .085 / 52
RATE = .005
VARIANCE = 20.


def exact_history():
    week = np.arange(53)
    exposure = RATE * np.expm1(GAMMA * np.arange(54)) / GAMMA
    hazard = np.diff(np.log1p(VARIANCE * exposure) / VARIANCE)
    return week, hazard, exposure


def test_early_calibration_recovers_known_rate_and_variance_with_quiet_gap():
    week, hazard, exposure = exact_history()
    quiet = (week < 26) | (week >= 35)
    fit, diag = KCOR.fit_theta0_gompertz(hazard, week, quiet, 4, GAMMA)
    assert diag["success"]
    np.testing.assert_array_equal(diag["fit_mask_theta"], quiet & (week >= 4))
    np.testing.assert_allclose(fit, [RATE, VARIANCE], atol=1e-7, rtol=0)
    adjusted = KCOR.invert_gamma_frailty(hazard.cumsum(), fit[1])
    ratio = (adjusted[-1] / adjusted[3]) / (exposure[-1] / exposure[4])
    assert ratio == pytest.approx(1., abs=1e-8)


@pytest.mark.parametrize(("variance", "expected", "at_bound"),
                         [(460., 460., False), (540., 500., True)])
def test_frailty_search_refines_last_interval_and_retains_true_ceiling(variance, expected, at_bound):
    week = np.arange(60)
    exposure = .001 * np.expm1(GAMMA * np.arange(61)) / GAMMA
    hazard = np.diff(np.log1p(variance * exposure) / variance)
    (_, fitted), diag = KCOR.fit_theta0_gompertz(hazard, week, np.ones(len(week), bool), 4, GAMMA)
    assert diag["success"]
    assert fitted == pytest.approx(expected, abs=1e-4)
    assert bool(diag["theta_hit_bound"]) == at_bound
    if not at_bound:
        normalized = KCOR.invert_gamma_frailty(hazard.cumsum(), fitted)
        assert normalized[-1] / normalized[3] == pytest.approx(exposure[-1] / exposure[4])


def test_analytic_rate_above_former_bound_keeps_signed_gap_diagnostic():
    week = np.arange(30)
    exposure = .12 * np.expm1(GAMMA * np.arange(31)) / GAMMA
    exposure[18:] += .2
    hazard = np.diff(np.log1p(2. * exposure) / 2.)
    quiet = (week < 14) | (week >= 18)
    fit, diag = KCOR.fit_theta0_gompertz(hazard, week, quiet, 4, GAMMA)
    np.testing.assert_allclose(fit, [.12, 2.], atol=1e-7, rtol=0)
    assert diag["status"] == "ok" and not diag["k_hit_bound"]
    assert diag["gap_seed_status"] == "ok" and not diag["seed_baseline_hit_bound"]
    assert diag["gap_first_pass"][0] == pytest.approx((18., .2), abs=1e-7)


@pytest.mark.parametrize("exponent", [1., 1.18])
def test_terminal_wave_never_reenters_quiet_fit(exponent):
    week, hazard, _ = exact_history()
    marked = week >= 26
    hazard[marked] *= 5.
    fit, diag = KCOR.fit_theta0_gompertz(
        hazard, week, np.ones(len(week), bool), 4, GAMMA, wave=(26, 52), alpha=exponent,
    )
    assert diag["success"]
    np.testing.assert_array_equal(diag["fit_mask_theta"], (week >= 4) & ~marked)
    np.testing.assert_allclose(fit, [RATE, VARIANCE], atol=1e-7, rtol=0)
    _, diag = KCOR.fit_theta0_gompertz(hazard, week, marked, 4, GAMMA, wave=(26, 52), alpha=exponent)
    assert not diag["success"]
    assert not diag["fit_mask_theta"].any()


@pytest.mark.parametrize("exponent", [1., 1.18])
def test_wave_in_opening_weeks_is_ineligible(exponent):
    week, hazard, _ = exact_history()
    fit, diag = KCOR.fit_theta0_gompertz(
        hazard, week, week >= 20, 4, GAMMA, wave=(2, 20), alpha=exponent,
    )
    assert not diag["success"] and diag["status"] == "early_calibration_unavailable"
    assert np.isnan(fit).all()


def test_active_nonlinear_wave_uses_calibrated_rate_in_survivor_fit():
    week, _, exposure = exact_history()
    wave = (10, 20)
    alpha = 1.18
    wave_exposure = .006 * np.clip(np.arange(54) - wave[0], 0, wave[1] - wave[0] + 1)
    survivor = KCOR._survivor_module()
    hazard = np.diff(survivor.cumulative_hazard(exposure, wave_exposure, VARIANCE, alpha))
    fit, diag = KCOR.fit_theta0_gompertz(hazard, week, np.ones(len(week), bool), 4, GAMMA,
                                        wave=wave, alpha=alpha)
    assert diag["success"]
    assert not diag["fit_mask_theta"][wave[0]:wave[1]+1].any()
    np.testing.assert_allclose(fit, [RATE, VARIANCE], atol=1e-5, rtol=0)
