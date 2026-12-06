# 22.1 Does the late decline in recorded Czech deaths affect the frailty fit?

The observed question is how far the end of the recorded series can move backward before the fitted baseline rate, frailty variance, or an earlier anchored KCOR changes. The last configured Czech quiet window is 2024-W11 through W14, inclusive. The registry has a gradual decline in reported deaths later in 2024. A cutoff comparison measures dependence on those weeks. Establishing reporting completeness in spring would require an independent count for the same population or a more mature extract.

### Czech cutoff check

We used the m186 Czech workbook, the proportional model, the current all-window fitter, and the supplied all-ages populations at enrollments 2021-W24 and 2022-W26. The comparison is anchored dose 2 versus dose 0. Its endpoint is fixed at the end of ISO 2022-W52 (Sunday, January 1, 2023). The fitter uses the available prespecified quiet weeks, including those after this endpoint. The annual Gompertz slope is fixed at 0.085. We varied the last week of available data while fitting both the baseline rate and gamma-frailty variance for each dose.

For each enrollment, the point estimates of both fitted baseline rates, both fitted variances and anchored KCOR were exactly equal at all six tested cutoffs from W41 through W14 (W41, W35, W26, W20, W16 and W14). W13, W12 and W11 successively remove one, two and three of the final quiet weeks. W10 removes that quiet window entirely. The fits then changed slightly, in both directions across cutoffs.

| Enrollment | Last available week in 2024 | Dose 0 frailty variance [95% interval] | Dose 2 frailty variance [95% interval] | January KCOR [95% interval] | Paired KCOR change from W41 [95% interval] |
|---|---|---:|---:|---:|---:|
| 2021-W24 | W41 | 31.06 [29.37, 32.59] | 0.00 [0.00, 0.28] | 1.1365 [1.0936, 1.1900] | Reference |
| 2021-W24 | W12 | 30.98 [29.10, 32.59] | 0.00 [0.00, 0.33] | 1.1370 [1.0947, 1.1913] | +0.0006 [−0.0028, +0.0042] |
| 2021-W24 | W10 | 31.27 [29.46, 33.02] | 0.00 [0.00, 0.24] | 1.1351 [1.0918, 1.1886] | −0.0014 [−0.0060, +0.0035] |
| 2022-W26 | W41 | 29.56 [24.44, 34.04] | 33.65 [26.36, 41.12] | 0.9841 [0.9258, 1.0331] | Reference |
| 2022-W26 | W12 | 29.25 [23.49, 34.37] | 33.92 [26.54, 41.75] | 0.9850 [0.9264, 1.0326] | +0.0009 [−0.0045, +0.0058] |
| 2022-W26 | W10 | 30.40 [24.09, 36.61] | 35.58 [26.39, 44.34] | 0.9856 [0.9306, 1.0327] | +0.0015 [−0.0080, +0.0104] |

Intervals are exploratory 2.5th and 97.5th percentiles of 199 person-bootstrap draws per enrollment. Within each birth group and dose we resampled death week or survival through W41, retaining cohort size. Each cutoff uses the same resampled histories within its enrollment. Change intervals come from within-draw differences. The 2021 dose-2 variance is at the lower boundary. The residual screen flagged both 2021 arms and the 2022 dose-0 arm at all ten cutoffs. There is no assumed true KCOR value against which to rank cutoffs.

The disjoint birth groups, including unknown births, reproduce the supplied weekly all-ages risk and death counts in both doses at both enrollments. The 2021-W24 variance estimates with data through 2024-W16 also reproduce the archived S6 all-window fit.

[Ten point refits per enrollment](cutoff-points.csv) · [Bootstrap intervals for fit parameters, KCOR and matched differences](cutoff-intervals.csv) · [Reproduction script](cutoff_check.py) · [Original observation](../../iterative%20review/evaluations/22/b2-blind-start.md)
