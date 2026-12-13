"""Recompute the historical grid under the corrected elapsed-time convention.

The cohort generation and Cox/RMST estimands are unchanged. Verify the
archived counts and old fitter output before carrying forward the archived
Cox comparator; then recompute KCOR, diagnostics and the comparison table.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse

import numpy as np
import pandas as pd
import generate_sim_grid as grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    parent = args.parent.resolve() / "test/sim_grid"
    old = pd.read_csv(parent / "out/sim_grid_diagnostics.csv", dtype={"dose": str})
    config = grid.SimConfig()
    results = []
    correction = 1 - config.skip_weeks
    fitter = grid.fit_k_theta_cumhaz
    for _, generator in grid._SIM_GRID_SCENARIO_SPECS:
        data = generator(config)
        scenario = data["scenario"]
        counts = grid.generate_kcor_cmr_format(data, config)
        archived_counts = pd.read_excel(parent / "data/sim_grid_data.xlsx", sheet_name=scenario)
        pd.testing.assert_frame_equal(counts, archived_counts, check_dtype=False)
        with patch.object(grid, "fit_k_theta_cumhaz",
                          side_effect=lambda t, h: fitter(t-correction, h)):
            original = grid.compute_kcor_for_scenario(data, config, include_cox=False)
        corrected = grid.compute_kcor_for_scenario(data, config, include_cox=False)
        reference = old.loc[old.scenario.eq(scenario)]
        summary = reference.loc[reference.dose.eq("summary")].iloc[0]
        np.testing.assert_allclose(original["kcor_median"], summary.kcor_median,
                                   rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(corrected["rmst_ratio"], summary.rmst_ratio,
                                   rtol=1e-12)
        for before, after in zip(original["cohort_results"], corrected["cohort_results"], strict=True):
            archived = reference.loc[reference.dose.eq(str(before["dose"]))].iloc[0]
            np.testing.assert_allclose(before["theta_hat"], archived.theta_hat,
                                       rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(before["k_hat"], archived.k_hat, rtol=1e-7)
            np.testing.assert_array_equal(before["H_obs"], after["H_obs"])
        corrected["cox_hr_mean"] = summary.cox_hr_mean
        corrected["cox_hr_instability"] = summary.cox_hr_instability
        corrected["cmr_data"] = counts
        results.append(corrected)
        print(f"{scenario}: {original['kcor_median']:.9f} -> {corrected['kcor_median']:.9f}", flush=True)
    gamma = results[0]
    np.testing.assert_allclose([c["theta_hat"] for c in gamma["cohort_results"]],
                               [1., .3], atol=2e-6, rtol=0)
    np.testing.assert_allclose(gamma["kcor_median"], 1., atol=1e-8, rtol=0)
    with TemporaryDirectory() as temp:
        grid.save_results(results, config, str(Path(temp) / "unchanged-data.xlsx"),
                          str(root / "out/sim_grid_results.xlsx"),
                          str(root / "out/sim_grid_diagnostics.csv"))
    grid.generate_comparison_table(results, config, str(root / "out/comparison_table.csv"))


if __name__ == "__main__":
    main()
