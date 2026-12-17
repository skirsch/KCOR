"""Regression for the cumulative-hazard time origin of the historical fitter."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "sim_grid/code"))
import generate_sim_grid as grid
import generate_s7_sim as joint


@pytest.mark.parametrize("skip", [0, 2, 4, 8])
def test_gamma_null_recovers_variance_and_anchored_contrast(skip):
    config = grid.SimConfig(skip_weeks=skip)
    result = grid.compute_kcor_for_scenario(grid.run_scenario_1_gamma_null(config),
                                           config, include_cox=False)
    np.testing.assert_allclose(
        [c["theta_hat"] for c in result["cohort_results"]], [1., .3],
        atol=2e-6, rtol=0)
    np.testing.assert_allclose(result["kcor_median"], 1., atol=1e-8, rtol=0)


def test_s7_opening_boundary_time():
    result = joint.run_s7_scenario(joint.S7Config(), "step", 1.2, (150, 190))
    assert result["diag0"]["success"] and result["diag1"]["success"]
    # The historical 60-bin gamma approximation has a small discretization error.
    np.testing.assert_allclose([result["theta0_hat"], result["theta1_hat"]],
                               [.3, .8], atol=.03, rtol=0)
