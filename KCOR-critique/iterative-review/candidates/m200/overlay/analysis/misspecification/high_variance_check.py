"""Reproduce the two-point frailty example in section 3.3.1 using the S9 study design."""

import json
from pathlib import Path

import misspecification_study as study
import numpy as np


def main():
    root = Path(__file__).resolve().parents[2]
    study.init(root)
    variances = [31., .3]
    probabilities = [study.probabilities("two_point", theta) for theta in variances]
    expected_counts = [study.N * probability for probability in probabilities]
    noiseless, _, _ = study.pair(*expected_counts)

    rng = np.random.default_rng(271828)
    estimates, unflagged = [], []
    for _ in range(200):
        histories = [rng.multinomial(study.N, probability) for probability in probabilities]
        estimate, first, second = study.pair(*histories, point=True)
        if first["failed"] or second["failed"] or not np.isfinite(estimate):
            raise RuntimeError("Incomplete fit in the sampled check.")
        estimates.append(estimate)
        if not (first["residual"] or second["residual"]):
            unflagged.append(estimate)

    result = dict(seed=271828, people_per_arm=study.N, weeks=study.W,
                  generating_variances=variances, true_anchored_kcor=1.,
                  noiseless_kcor=noiseless, datasets=len(estimates),
                  mean_kcor=np.mean(estimates), neither_arm_residual_flagged=len(unflagged),
                  mean_kcor_neither_arm_flagged=np.mean(unflagged))
    print(json.dumps(result, indent=2))
    (Path(__file__).parent / "study/high-variance-check.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
