"""Regression checks for wave dates and late-wave gap diagnostics."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import KCOR as kcor
from bootstrap_reporting import gap_diagnostic


class WaveDiagnosticsTest(unittest.TestCase):
    def test_late_wave_preserves_proportional_fit_and_gap_assessment(self):
        weeks = np.arange(120, dtype=float)
        quiet = (weeks <= 9) | ((weeks >= 70) & (weeks <= 85))
        gamma = .085 / 52
        exposure = np.diff(.002 * np.expm1(gamma * np.arange(121)) / gamma)
        exposure[10:70] *= .3
        exposure[92:97] *= 2
        survival = (1 + 4 * np.r_[0, np.cumsum(exposure)]) ** (-.25)
        probabilities = np.r_[-np.diff(survival), survival[-1]]
        rng = np.random.default_rng(831)
        counts = rng.multinomial(10_000_000, probabilities)
        draws = rng.multinomial(counts.sum(), counts / counts.sum(), size=99)
        key = ("synthetic", 1950, 0)

        def fit(events, **kwargs):
            risk = np.cumsum(events[::-1])[::-1][:-1]
            deaths = events[:-1]
            return kcor.fit_theta0_gompertz(-np.log1p(-deaths / risk), weeks, quiet, 4, gamma,
                                           deaths_arr=deaths, risk_arr=risk, **kwargs)

        results = []
        for events in [counts, *draws]:
            estimate, diagnostic = fit(events)
            results.append({key: diagnostic["gap_first_pass"]})
            for exponent in (1., 2.):
                late, late_diag = fit(events, wave=(92, 96), alpha=exponent)
                np.testing.assert_array_equal(estimate, late)
                self.assertEqual(diagnostic["gap_first_pass"], late_diag["gap_first_pass"])
        report, status = gap_diagnostic(results[0], results[1:])
        self.assertEqual(status[key], "violation")
        self.assertLess(report[0]["upper95"], 0)
        _, during = fit(counts, wave=(30, 34), alpha=2.)
        self.assertNotEqual(during["gap_first_pass"], results[0][key])

    def test_reversed_active_dates_fail_and_same_week_is_allowed(self):
        config = dict(mode="forced_alpha", forced_alpha=2., startDate="2021-30", endDate="2021-10")
        with patch.object(kcor, "_load_dataset_dose_pairs_config"), patch.object(
                kcor, "_DATASET_COVID_CORRECTION_CACHE", config):
            with patch.dict("os.environ", {"KCOR_NPH_MODE": "forced_alpha"}):
                with self.assertRaisesRegex(ValueError, "must be on or before"):
                    kcor.get_covid_correction_config()
                config["endDate"] = config["startDate"]
                self.assertTrue(kcor.get_covid_correction_config()["apply_correction"])
            config["endDate"] = "2021-10"
            with patch.dict("os.environ", {"KCOR_NPH_MODE": "off"}):
                self.assertFalse(kcor.get_covid_correction_config()["apply_correction"])

    def test_unit_exponent_assesses_only_unmarked_gaps(self):
        weeks = np.arange(104, dtype=float)
        quiet = (weeks <= 18) | ((weeks >= 35) & (weeks <= 50)) | (weeks >= 75)
        gamma = .085 / 52
        exposure = np.diff(.003 * np.expm1(gamma * np.arange(105)) / gamma)
        exposure[19:35] *= .5
        exposure[51:75] *= 1.5
        survival = (1 + 3 * np.r_[0, np.cumsum(exposure)]) ** (-1 / 3)
        people = np.rint(5_000_000 * survival).astype(int)
        cells = np.r_[-np.diff(people), people[-1]]
        draws = np.random.default_rng(831).multinomial(cells.sum(), cells / cells.sum(), size=19)
        key = ("synthetic", 1950, 0)
        assessments = []
        for events in [cells, *draws]:
            risk = np.cumsum(events[::-1])[::-1][:-1]
            deaths = events[:-1]
            hazard = -np.log1p(-deaths / risk)
            common = (hazard, weeks, quiet, 4, gamma)
            _, original = kcor.fit_theta0_gompertz(*common, deaths_arr=deaths)
            _, marked = kcor.fit_theta0_gompertz(*common, deaths_arr=deaths, wave=(51, 74), alpha=1.)
            self.assertEqual(marked["gap_first_pass"], [original["gap_first_pass"][0]])
            self.assertEqual(marked["gap_first_pass"][0][0], 35)
            assessments.append({key: marked["gap_first_pass"]})
        _, status = gap_diagnostic(assessments[0], assessments[1:])
        self.assertEqual(status[key], "violation")

        _, nonlinear = kcor.fit_theta0_gompertz(*common, deaths_arr=deaths, wave=(51, 74), alpha=1.2)
        self.assertIsNone(nonlinear["gap_first_pass"])

    def test_unit_exponent_requires_an_early_baseline(self):
        weeks = np.arange(100, dtype=float)
        quiet = weeks >= 12
        gamma = .085 / 52
        hazard = .002 * np.exp(gamma * weeks)
        (k, _), diagnostic = kcor.fit_theta0_gompertz(
            hazard, weeks, quiet, 4, gamma, wave=(0, 11), alpha=1.)
        self.assertTrue(np.isnan(k))
        self.assertFalse(diagnostic["success"])
        self.assertEqual(diagnostic["gap_seed_status"], "unavailable_seed")

    def test_rate_is_calibrated_to_opening_survival_for_each_fitted_variance(self):
        weeks = np.arange(53, dtype=float)
        gamma = .085 / 52
        exposure = .002 * np.expm1(gamma * np.arange(54)) / gamma
        hazard = np.diff(np.log1p(4 * exposure) / 4)
        changed = hazard.copy()
        changed[35:] *= 1.1
        quiet = (weeks <= 24) | (weeks >= 35)
        for options in ({}, {"wave": (27, 34), "alpha": 1.}):
            (original_k, original_theta), first = kcor.fit_theta0_gompertz(hazard, weeks, quiet, 4, gamma, **options)
            (changed_k, changed_theta), second = kcor.fit_theta0_gompertz(changed, weeks, quiet, 4, gamma, **options)
            self.assertTrue(first["success"] and second["success"])
            self.assertAlmostEqual(original_k, .002, places=10)
            self.assertAlmostEqual(original_theta, 4., places=6)
            self.assertNotAlmostEqual(changed_theta, original_theta, places=4)
            opening_exposure = changed_k * exposure[4] / .002
            predicted = np.log1p(changed_theta * opening_exposure) / changed_theta if changed_theta else opening_exposure
            self.assertAlmostEqual(predicted, hazard[:4].sum(), places=14)


if __name__ == "__main__":
    unittest.main()
