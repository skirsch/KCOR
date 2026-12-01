"""Calculate generating reference-frailty targets for the archived contamination grid."""

import csv
from pathlib import Path
import sys

import numpy as np

directory = Path(__file__).resolve().parent
sys.path.insert(0, str(directory.parents[1] / "test/quiet_window_contamination"))
import run_contamination_test as experiment


def targets(dynamic, constant):
    skip = 2
    weeks = np.arange(experiment.N_WEEKS) - skip
    weekly = 0.0004561690 * np.exp((0.085 / 52) * np.maximum(0, weeks))
    opening = np.r_[0., np.cumsum(weekly[:-1])]
    wave = (weeks >= experiment.QUIET_T_REBASED_MIN) & (weeks <= experiment.QUIET_T_REBASED_MAX)
    added = np.cumsum(np.where(wave, dynamic * np.exp(-experiment.LAMBDA_DECAY * weeks) + constant, 0))[skip:]
    reference = []
    for theta in (experiment.THETA0_A, experiment.THETA0_B):
        marginal = weekly / (1 + theta * opening)
        reference.append(np.expm1(theta * np.cumsum(marginal[skip:])) / theta)
    ratio = (reference[0] + added) / reference[1]
    return ratio[-1] / ratio[3], ratio[-1] / ratio[4]


if __name__ == "__main__":
    with (directory / "historical-grid.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    with (directory / "generating-targets.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["contamination_type", "epsilon_dyn", "epsilon_comorb",
                         "fitted_mean_week5_reference", "generating_week4_reference", "generating_week5_reference"])
        for row in rows:
            if row["rep"] != "-1":
                continue
            dynamic, constant = row["epsilon_dyn"], row["epsilon_comorb"]
            writer.writerow([row["contamination_type"], dynamic, constant, row["KCOR_asymptote_mean"],
                             *targets(float(dynamic), float(constant))])
    for dynamic, constant in ((0, 0), (.005, 0), (0, .0001), (0, .0003), (0, .001),
                              (.0005, .0003), (.001, .0003), (.0005, .001)):
        print(dynamic, constant, targets(dynamic, constant))
