# Fixed-rate Czech replays

The April 2024 S6 comparison and Table 8 used the m201 four-week rate calibration. The rate stayed fixed while frailty was estimated from the designated quiet windows. In each bootstrap draw both the early rate and frailty were re-estimated. The four-week KCOR reference stayed in place. Optional nonlinear wave correction was inactive.

## Iteration-cap verification in m203

The gap fit now permits 50 iterations by default. The archived Table 8, age-shift and S6 point and bootstrap fits already converged at the former limit of 25, so their fitted values and intervals carry forward. The archive audit checks every saved fit, including successful fits inferred from positive applied variance in S6. The initial 200 matched Table 8 point and draw comparisons also reproduced exactly at the new cap. [Archive audit](iteration-cap-audit.json) · [Audit script](iteration_cap_audit.py)

## Table 8 age-shift controls

Endpoint December 26, 2022. The retrospective fit includes quiet windows through 2024-W14. Each row has 999 matched person-bootstrap draws and bracketed 95% percentile limits. All six intervals include 1 under both estimators.

| Enrollment | Pseudo-dose pair | m200 joint rate | m201 fixed rate | Change in CI width |
|---|---|---:|---:|---:|
| 2021-W24 | 1/0 | 1.0162 [0.9582, 1.0722] | 1.0142 [0.9609, 1.0649] | -0.0100 |
| 2021-W24 | 2/0 | 1.0456 [0.9822, 1.1187] | 1.0346 [0.9819, 1.0992] | -0.0191 |
| 2021-W24 | 2/1 | 1.0289 [0.9657, 1.1027] | 1.0202 [0.9666, 1.0883] | -0.0153 |
| 2022-W06 | 1/0 | 1.0070 [0.9624, 1.0531] | 1.0068 [0.9639, 1.0483] | -0.0064 |
| 2022-W06 | 2/0 | 1.0164 [0.9697, 1.0710] | 1.0116 [0.9704, 1.0621] | -0.0095 |
| 2022-W06 | 2/1 | 1.0094 [0.9572, 1.0669] | 1.0048 [0.9601, 1.0557] | -0.0141 |

All comparisons had one or more residual flags in the point estimate and all 999 draws. Each 2022-W06 comparison included a fitting clamp for a negative gap offset in the point fit and all 999 draws. The signed-gap results below quantify evidence of a deficit separately.

None of the 54 signed-gap intervals lay wholly below zero. The independent diagnostic replay reproduced every Table 8 point estimate and bootstrap endpoint exactly.

## S6 Czech registry application

Dose 2 versus dose 0, enrollment 2021-W24, endpoint 2024-W16. All 999 refits per contrast gave finite results. The bootstrap intervals are conditional on the working model and the selected cohorts. The pooled result comes from a fit to the combined known-birth-year cohort.

| Age in 2024 | m200 joint rate | m201 fixed rate | Dose with point residual flag | Draws with a residual flag | Doses with unassessed gap diagnostic |
|---|---:|---:|---|---:|---|
| 40–49 | 1.507 [0.960, 2.822] | 1.279 [0.982, 2.471] | None | 818 | 0, 2 |
| 50–59 | 1.228 [0.913, 1.824] | 1.202 [0.935, 1.750] | None | 836 | 2 |
| 60–69 | 1.295 [1.086, 1.577] | 1.256 [1.070, 1.500] | None | 941 | None |
| 70–79 | 1.301 [1.173, 1.441] | 1.260 [1.156, 1.379] | 2 | 999 | None |
| 80–89 | 1.204 [1.108, 1.312] | 1.132 [1.065, 1.206] | 0, 2 | 999 | None |
| 90–99 | 1.012 [0.919, 1.114] | 1.023 [0.951, 1.106] | 2 | 999 | None |
| All ages with known birth year | 1.103 [1.053, 1.157] | 1.074 [1.033, 1.116] | 0, 2 | 999 | None |

### Frailty estimates and 95% bootstrap intervals

Dose-2 point fits are zero to numerical precision. Ages 40–49 and 50–59 include a wide range of dose-2 variance estimates across resamples. Near-zero boundary estimates in other bands describe the working model's fit. Inspect the residual flags alongside the estimates.

| Age in 2024 | Dose 0 fitted variance | Dose 2 fitted variance | Dose 2 draws below 0.000001 |
|---|---:|---:|---:|
| 40–49 | 69.71 [17.56, 114.09] | 0.00 [0.00, 120.92] | 701/999 |
| 50–59 | 29.47 [17.48, 42.33] | 0.00 [0.00, 11.14] | 923/999 |
| 60–69 | 12.75 [9.82, 15.49] | 0.00 [0.00, 0.00] | 993/999 |
| 70–79 | 5.64 [4.85, 6.48] | 0.00 [0.00, 0.00] | 999/999 |
| 80–89 | 2.08 [1.72, 2.41] | 0.00 [0.00, 0.00] | 999/999 |
| 90–99 | 0.48 [0.31, 0.63] | 0.00 [0.00, 0.00] | 999/999 |
| All ages with known birth year | 33.49 [31.30, 35.88] | 0.00 [0.00, 0.00] | 999/999 |

## Age-shift trajectories

Endpoint August 19, 2024, in the provisional follow-up segment. The pointwise intervals use all 999 matched draws. The accelerated replay reproduced the regular workbook calculation for the point fit and draws 1 and 42.

| Pseudo-dose pair | Anchored KCOR [95% interval] | Draws with a residual flag |
|---|---:|---:|
| 1/0 | 1.002 [0.949, 1.048] | 997/999 |
| 2/0 | 0.986 [0.941, 1.040] | 985/999 |

## S6 trajectories for the 2022-W26 enrollment

The table shows the last week of 2023. The plots extend through August 19, 2024, with provisional follow-up shaded from late June 2024. The signed-gap diagnostic was not run for the plotted comparisons.

| Birth years | Dose pair | Anchored KCOR [95% interval] | Point residual flag (dose) | Draws flagged |
|---|---|---:|---|---:|
| 1930–1934 | 2/0 | 0.921 [0.839, 1.030] | None | 717/999 |
| 1930–1934 | 3/0 | 0.924 [0.862, 1.025] | None | 866/999 |
| 1940–1944 | 2/0 | 1.032 [0.948, 1.116] | None | 850/999 |
| 1940–1944 | 3/0 | 1.002 [0.943, 1.078] | None | 959/999 |
| 1950–1954 | 2/0 | 0.995 [0.904, 1.097] | None | 562/999 |
| 1950–1954 | 3/0 | 0.964 [0.891, 1.039] | None | 692/999 |
| Known birth years, pooled | 2/0 | 0.984 [0.955, 1.016] | 0 | 962/999 |
| Known birth years, pooled | 3/0 | 0.987 [0.965, 1.013] | 0, 3 | 996/999 |

## Reproduction

Run from the materialized m201 candidate. These commands use the archived cohort inputs and preserve their resampling seeds.

```sh
python analysis/solver_scaling/table8_replay.py --mode identified_only --draws 999 --output-dir analysis/fixed_rate_replays/table8
python analysis/solver_scaling/gap_diagnostic_replay.py analysis/fixed_rate_replays/table8-gaps --reference analysis/fixed_rate_replays/table8/identified_only-draws.npz
python analysis/solver_scaling/s6_replay.py . --draws 999 --output-dir analysis/fixed_rate_replays/s6
python analysis/age_shift/replay.py --output-dir analysis/fixed_rate_replays/age-shift
python analysis/age_shift/plot.py --input analysis/fixed_rate_replays/age-shift/curves.csv
python analysis/s6-figures/replay.py --output-dir analysis/fixed_rate_replays/s6-figures
```

[Inputs and code hashes](provenance.json) ? [Table 8 draw-level diagnostics](table8/identified_only-draws.npz) ? [Table 8 signed gaps](table8-gaps/gap-diagnostics.csv) ? [S6 signed gaps](s6/s6-gap-diagnostics.csv).

The archived m200 results are in `analysis/finite_reference/table8-primary/` and `analysis/gap_assessment/s6/`. The S6 replay runner retains its historical output filenames. In this directory the fixed-rate result is labeled by its directory and provenance.
