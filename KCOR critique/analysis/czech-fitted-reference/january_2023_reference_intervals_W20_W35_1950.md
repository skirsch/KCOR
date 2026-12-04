# Czech births 1950–1959, dose 2 versus dose 0

Each result gives KCOR [pointwise 95% person-bootstrap interval] (anchor ratio) at the common January 1, 2023 endpoint. The two methods use the same adjusted endpoint ratio. Each enrollment uses the same 999 individual-history draws for both anchors, resampled within enrollment dose and source birth band with joint baseline and frailty refitting. Enrollments share participants.

W20–W28 reproduce the archived comparison. W29–W35 add weekly enrollments using the same registry inclusion rule, two-week stabilization skip, quiet windows and proportional KCOR. W24–W31 have all four early weeks inside the designated 2021 quiet window. W32–W35 extend into its autumn shoulder before the configured wave start.

The reconstructed weekly numbers at risk and deaths matched both original source birth bands and both dose groups in the archived W28 and W30 CMR histories. W28 also reproduced both archived KCOR anchors and estimates.

| Enrollment | KCOR with four-week anchor | KCOR with fitted k₂/k₀ anchor |
|---|---:|---:|
| W20 (2021-05-17) | 1.125 [0.963, 1.342] (0.529) | 0.983 [0.930, 1.050] (0.606) |
| W21 (2021-05-24) | 1.143 [0.976, 1.370] (0.487) | 0.978 [0.927, 1.038] (0.570) |
| W22 (2021-05-31) | 1.249 [1.080, 1.453] (0.392) | 0.999 [0.948, 1.053] (0.490) |
| W23 (2021-06-07) | 1.349 [1.182, 1.578] (0.289) | 0.977 [0.933, 1.023] (0.399) |
| W24 (2021-06-14) | 1.397 [1.216, 1.601] (0.232) | 0.965 [0.924, 1.009] (0.336) |
| W25 (2021-06-21) | 1.364 [1.204, 1.532] (0.221) | 0.941 [0.901, 0.985] (0.320) |
| W26 (2021-06-28) | 1.225 [1.095, 1.372] (0.244) | 0.927 [0.891, 0.970] (0.323) |
| W27 (2021-07-05) | 1.192 [1.069, 1.339] (0.250) | 0.924 [0.884, 0.964] (0.323) |
| W28 (2021-07-12) | 1.056 [0.955, 1.175] (0.287) | 0.908 [0.867, 0.951] (0.333) |
| W29 (2021-07-19) | 1.023 [0.918, 1.137] (0.297) | 0.888 [0.846, 0.931] (0.342) |
| W30 (2021-07-26) | 1.005 [0.914, 1.106] (0.302) | 0.883 [0.842, 0.933] (0.344) |
| W31 (2021-08-02) | 0.998 [0.904, 1.101] (0.308) | 0.865 [0.817, 0.914] (0.355) |
| W32 (2021-08-09) | 1.020 [0.929, 1.123] (0.296) | 0.883 [0.836, 0.932] (0.342) |
| W33 (2021-08-16) | 1.020 [0.925, 1.126] (0.299) | 0.880 [0.831, 0.926] (0.346) |
| W34 (2021-08-23) | 1.016 [0.925, 1.122] (0.298) | 0.894 [0.845, 0.943] (0.338) |
| W35 (2021-08-30) | 0.963 [0.880, 1.059] (0.316) | 0.886 [0.838, 0.933] (0.344) |

The dose-2 point fit triggered the residual screen in every added week. In W29–W35, the screen flagged one or both doses in 835–923 of 999 draws per enrollment. All refits returned an OK fit status. The intervals describe sampling variation under the fitted model.

[Full precision and diagnostics](january_2023_reference_intervals_W20_W35_1950.csv) · [Reproduction script](bootstrap_january_enrollment_extension_1950.py) · [Enrollment span audit](maximum-enrollment-span-cohort-counts.csv)
