# m201 early-baseline rollback

The active estimator returns to the original fixed-rate strategy. The first four accumulating weeks supply the baseline rate after the stabilization skip. Fit frailty with that rate fixed. The optional marked-wave fit leaves the rate tied to eligible early observations and reports an unavailable baseline when all early observations fall inside the wave.

## Dependency record

| Area | m201 disposition |
|---|---|
| Core estimator and bootstrap refits | Restore the scalar frailty fit with an early fixed rate. Drop the joint-rate seed, the pooled rate update, and the objective that recomputed offsets for each candidate rate. Retain exact integrated hazard predictions, corrected gap boundaries, signed diagnostic reporting, the variance ceiling, and the risk-set and bootstrap checks. |
| Optional supplied-exponent analysis | Retain the survivor-law inversion, marked-wave exclusions, and diagnostics. Fit the variance at the early fixed rate. The prior exponent and slope studies remain historical. |
| Manuscript and algorithm figure | Explain the early calibration and fixed-rate delta iteration. Keep the existing four-week KCOR comparison reference and separately explain its role. |
| Table 8 and age-shift negative controls | Retain the v4.3 rows with historical bounds. Restore the primary Table 8 estimates and age-shift figures using matched fixed-rate replays. Record contributing-fit diagnostics. |
| Positive control, sensitivity grid and Czech S5–S6 | Retain the designs, input provenance and observed hazards. Restore the Czech S6 endpoint table and trajectory figures using matched fixed-rate replays. Table 9, the sensitivity grid and other joint-rate analyses remain archived. |
| Stress, contamination, coverage and precision | Retain earlier original-fitter contamination and independent theoretical results in their historical scope. Archive numerical joint-fit benchmarks, the larger-cohort joint-fit contamination results and the fitted comparisons for the alternative frailty laws. |
| Review history | Preserve m200 and earlier checkpoints with the earlier outputs, objections and links. The revised trial is evidence for discussion. |

## Historical fixed-rate coverage and recentering diagnostic

The matched no-wave study used 100 datasets of one million people with true KCOR 1. The original fixed-rate estimator gave 1.008376 on exact expected counts. Its nominal 95% person-bootstrap intervals covered 1 in 78 of 100 sampled datasets. Checking those same intervals against 1.008376, equivalently shifting both limits down by 0.008376, gave 93 of 100. This diagnostic quantifies the role of the offset. Operational coverage remains 78 of 100. [Archived study](../../../objections/1.3/multiwindow-coverage/README.md) · [Recentered diagnostic](original-coverage-diagnostic.json).

## Updated two-stage no-wave check

The earlier two-stage trial left out all 25 weeks of the first quiet window. The updated trial holds out the four baseline weeks and fits frailty from the remaining 21 weeks of the first window and all 18 weeks of the second. After estimating frailty, it uses the four held-out weeks to calibrate the initial baseline rate.

With 199 matched person-bootstrap draws per dataset, 98 of 100 nominal 95% KCOR intervals covered the generating target of 1 (exact 95% interval for coverage, 93.0% to 99.8%). For the group with generating frailty variance 0.5, the mean estimate was 0.548 [0.495, 0.601]. Mean KCOR was 1.000 [0.994, 1.005] and median interval width was 0.109. Brackets around means give 95% Monte Carlo intervals. The operational estimator continues to use the early fixed-rate strategy. [Matched trial results](reserve-four-trial.json).

## Fixed-rate verification

The wave and gap regressions cover fixed-rate invariance under changed later deaths, unavailability when all early observations are marked as wave, and preservation of appropriate gap flags. The scalar solver's 24-case grid compares its result to an independent bounded minimization conditional on the measured initial rate. A Table 8 smoke test replayed both original enrollments and three matched bootstrap draws each with zero unsuccessful subgroup fits. This smoke checks execution and provenance; it does not supply publishable intervals.

The workbook gap-warning check also flagged the synthetic dose-0 control with no injected effect. Its first signed offset was -0.003169 [-0.004790, -0.001406] with 19 resamples. The isolated gap check with no frailty distinguished the injected protective gap from zero and positive excess. The workbook check therefore verifies warning propagation while showing that early-rate calibration can affect gap-warning specificity when frailty is present.

## Full fixed-rate empirical replay

Table 8 replays both enrollments and all six contrasts with 999 matched person-bootstrap draws per enrollment. Every 95% interval contains 1. The residual screen flags a contributing fit in each contrast. The S6 replay covers 2021-W24 dose 2 versus dose 0 by age and pooled over known birth years, plus four sets of pointwise trajectories for 2022-W26. The pooled 2021-W24 estimate is 1.074 [1.033, 1.116]. The replay report gives the other estimates, intervals, and gap and residual flags. [Empirical replay results](overlay/analysis/fixed_rate_replays/README.md).

## Select the edition

```sh
python "KCOR critique/iterative review/candidates/m201/materialize.py" --verify
python "KCOR critique/iterative review/candidates/m201/materialize.py" ../KCOR-m201
```

[Clean manuscript](../../KCOR-clean.pdf) · [Rollback redline against m200](../../KCOR-redline.pdf) · [m200 checkpoint](../m200/README.md).
