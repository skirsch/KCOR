# Czech 1950–1959 enrollment sweep through January 1, 2023

Dose 2 versus dose 0. The endpoint is the week starting December 26, 2022. Each row reuses the archived membership and its 999 person-bootstrap draws. Parentheses show the anchor ratio and brackets give 95% percentile intervals. The optional nonlinear wave correction is inactive.

In m201, the first four accumulating weeks supply the rate. The two m201 columns use the same frailty fit and endpoint. The fitted-rate-ratio anchor is shown as a sensitivity comparison. The regular KCOR statistic uses the four-week reference.

| Enrollment | Archived joint fit, four-week anchor | Archived joint fit, rate-ratio anchor | m201, four-week anchor | m201, rate-ratio anchor | m201 draws with a residual flag |
|---|---:|---:|---:|---:|---:|
| W20 | 1.125 [0.963, 1.342] (0.529) | 0.983 [0.930, 1.050] (0.606) | 1.064 [0.957, 1.212] (0.528) | 1.055 [0.952, 1.198] (0.532) | 992/999 |
| W21 | 1.143 [0.976, 1.370] (0.487) | 0.978 [0.927, 1.038] (0.570) | 1.077 [0.968, 1.262] (0.486) | 1.068 [0.963, 1.247] (0.490) | 915/999 |
| W22 | 1.249 [1.080, 1.453] (0.392) | 0.999 [0.948, 1.053] (0.490) | 1.191 [1.045, 1.381] (0.391) | 1.178 [1.036, 1.365] (0.395) | 938/999 |
| W23 | 1.349 [1.182, 1.578] (0.289) | 0.977 [0.933, 1.023] (0.399) | 1.335 [1.176, 1.551] (0.288) | 1.323 [1.165, 1.535] (0.291) | 998/999 |
| W24 | 1.397 [1.216, 1.601] (0.232) | 0.965 [0.924, 1.009] (0.336) | 1.369 [1.201, 1.560] (0.232) | 1.355 [1.191, 1.543] (0.234) | 999/999 |
| W25 | 1.364 [1.204, 1.532] (0.221) | 0.941 [0.901, 0.985] (0.320) | 1.337 [1.189, 1.498] (0.221) | 1.324 [1.178, 1.482] (0.223) | 999/999 |
| W26 | 1.225 [1.095, 1.372] (0.244) | 0.927 [0.891, 0.970] (0.323) | 1.206 [1.087, 1.343] (0.244) | 1.194 [1.076, 1.330] (0.246) | 999/999 |
| W27 | 1.192 [1.069, 1.339] (0.250) | 0.924 [0.884, 0.964] (0.323) | 1.159 [1.050, 1.290] (0.250) | 1.146 [1.040, 1.274] (0.253) | 999/999 |
| W28 | 1.056 [0.955, 1.175] (0.287) | 0.908 [0.867, 0.951] (0.333) | 1.042 [0.948, 1.151] (0.287) | 1.032 [0.940, 1.139] (0.289) | 990/999 |
| W29 | 1.023 [0.918, 1.137] (0.297) | 0.888 [0.846, 0.931] (0.342) | 1.011 [0.917, 1.113] (0.297) | 1.002 [0.910, 1.102] (0.300) | 994/999 |
| W30 | 1.005 [0.914, 1.106] (0.302) | 0.883 [0.842, 0.933] (0.344) | 1.000 [0.911, 1.096] (0.302) | 0.991 [0.904, 1.086] (0.305) | 990/999 |
| W31 | 0.998 [0.904, 1.101] (0.308) | 0.865 [0.817, 0.914] (0.355) | 0.993 [0.903, 1.091] (0.308) | 0.985 [0.896, 1.081] (0.311) | 997/999 |
| W32 | 1.020 [0.929, 1.123] (0.296) | 0.883 [0.836, 0.932] (0.342) | 1.013 [0.925, 1.112] (0.296) | 1.003 [0.917, 1.100] (0.299) | 991/999 |
| W33 | 1.020 [0.925, 1.126] (0.299) | 0.880 [0.831, 0.926] (0.346) | 1.203 [1.072, 1.355] (0.301) (fallback) | Unavailable (0/999 draws) | Unassessed |
| W34 | 1.016 [0.925, 1.122] (0.298) | 0.894 [0.845, 0.943] (0.338) | 1.210 [1.081, 1.360] (0.301) (fallback) | Unavailable (0/999 draws) | Unassessed |
| W35 | 0.963 [0.880, 1.059] (0.316) | 0.886 [0.838, 0.933] (0.344) | 0.955 [0.874, 1.050] (0.316) | 0.946 [0.867, 1.038] (0.319) | 948/999 |

W33 and W34 had two and one weeks left, respectively, in the first configured quiet window after the two-week skip. The fitter requires three to initialize frailty. Both doses used the zero-frailty fallback in all 999 draws. The table shows those four-week-anchor fallback values. The rate-ratio calculation requires successful fits, so it is unavailable in those two rows.

Adjacent enrollments share people. The two estimates in a row also share a fitted dose-2/dose-0 endpoint ratio.

[Full-precision output](january-2023-1950-m201.csv) · [999 matched draws per enrollment](matched-draws.zip) · [Replay driver](replay_m201_january_1950.py).

The replay driver uses the earlier [scratch layout and workbook dependencies](../README.md#reproduce-the-archived-run), the materialized m201 code, and the saved W29–W35 registry histories from the local extension archive. Copy the replay driver next to the archived bootstrap scripts in the scratch layout and set the KCOR_REVIEW_EDITION environment variable to the materialized m201 folder.
