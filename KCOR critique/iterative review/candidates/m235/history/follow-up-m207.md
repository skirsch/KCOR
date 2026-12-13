# m207 follow-up to the evaluation rounds

December 10, 2026. The local candidate extends frozen m206. The four reporting fixes do not modify the estimator. The Czech wave-exponent example uses the same early-calibrated model, original cohort, endpoint and matched resampling design.

| ID | Implementation and verification |
|---|---|
| Latest 7.5 | Retrospective Czech 2021-W24, births 1950–1959, dose 2 versus dose 0 at week 52. Ten point fits from alpha 1 through 1.40 and 999 paired full refits at alpha 1 and 1.18. Ordinary workbook matches the replay at 1, 1.18 and 1.40. Section 3.4 reports the current values. |
| 21.1 | Standalone summary and console carry point residual flags/availability, residual draw counts, gap status and fit status. |
| 21.2 | Ancillary same-dose age-pair report carries the two underlying fit, residual and gap assessments. Unidentified finite estimates are audit-only. |
| 21.3 | Ordinary source ISO week labels are canonicalized from actual dates with contradictions logged. The eight-week label shift leaves KCOR unchanged. |
| 21.4 | Updated row-builder docstring; missing uncertainty method is unavailable. |

| Alpha | KCOR [95% interval] |
|---|---:|
| 1.00 | 1.286 [1.135, 1.464] |
| 1.18 | 1.347 [1.191, 1.530] |
| Paired change | +0.061 [+0.053, +0.070] |

All point values across the tested range exceed 1; dose 2 is flagged by the residual screen in every point fit and resampled fit. The numerical fit status is OK for all draws. [Reproduction and results](../../../../work/kcor-review-candidates/m207/analysis/alpha/czech-w24-example/current/README.md).

Fifteen targeted pytest tests passed, including the ordinary reporting regression with five bootstrap draws, the early-calibrated fitter and nonlinear wave diagnostics. These are targeted checks. No new blind evaluation round has been run.

[Clean m207 paper](../../../../work/kcor-review-candidates/m207/documentation/preprint/paper.pdf) · [Linked m206-to-m207 redline](../../../../work/kcor-review-candidates/m207/documentation/preprint/KCOR-redline.pdf).

**Remaining:** [6.1 stabilization-skip sensitivity](6/README.md) for discussion. The smaller-cohort interval coverage result in round 9 remains documented as a measured limitation.
