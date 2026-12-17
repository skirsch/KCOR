# Matched Czech replays after the gap-boundary search correction

Both versions use the same enrollment, comparison reference, quiet weeks and planned person-bootstrap draws. Table 8 uses the archived through-week vaccination subgroup construction. S6 uses Czech 2021-W24 dose 2 versus dose 0 through 2024-W16.

| Comparison | m230 KCOR [95% interval] | m231 KCOR [95% interval] | Point change |
|---|---:|---:|---:|
| Table 8 2021-W24 1 vs 0 | 1.0143 [0.9610, 1.0650] | 1.0143 [0.9610, 1.0650] | +0.0000 |
| Table 8 2021-W24 2 vs 0 | 1.0349 [0.9823, 1.0991] | 1.0349 [0.9823, 1.0991] | +0.0000 |
| Table 8 2021-W24 2 vs 1 | 1.0203 [0.9665, 1.0884] | 1.0203 [0.9665, 1.0884] | +0.0000 |
| Table 8 2022-W06 1 vs 0 | 1.0062 [0.9646, 1.0465] | 1.0062 [0.9646, 1.0465] | -0.0000 |
| Table 8 2022-W06 2 vs 0 | 1.0128 [0.9716, 1.0621] | 1.0128 [0.9716, 1.0621] | -0.0000 |
| Table 8 2022-W06 2 vs 1 | 1.0065 [0.9625, 1.0565] | 1.0065 [0.9625, 1.0565] | +0.0000 |
| S6 40–49, skip 0 | 1.9655 [unavailable] | 1.9655 [unavailable] | -0.0000 |
| S6 40–49, skip 2 | 1.2733 [0.9829, 2.4671] | 1.2733 [0.9829, 2.4671] | -0.0000 |
| S6 40–49, skip 4 | 1.0041 [0.8304, 1.3263] | 1.0041 [0.8304, 1.3263] | -0.0000 |
| S6 50–59, skip 0 | 1.4886 [1.0848, 2.1639] | 1.4886 [1.0848, 2.1639] | +0.0000 |
| S6 50–59, skip 2 | 1.1989 [0.9325, 1.7457] | 1.1989 [0.9325, 1.7457] | -0.0000 |
| S6 50–59, skip 4 | 1.1293 [0.9028, 1.6517] | 1.1293 [0.9028, 1.6517] | +0.0000 |
| S6 60–69, skip 0 | 1.3233 [1.1331, 1.6002] | 1.3233 [1.1331, 1.6002] | +0.0000 |
| S6 60–69, skip 2 | 1.2493 [1.0648, 1.4910] | 1.2493 [1.0648, 1.4910] | +0.0000 |
| S6 60–69, skip 4 | 1.0610 [0.9566, 1.2716] | 1.0610 [0.9566, 1.2716] | -0.0000 |
| S6 70–79, skip 0 | 1.3792 [1.2640, 1.5064] | 1.3792 [1.2640, 1.5064] | +0.0000 |
| S6 70–79, skip 2 | 1.2525 [1.1496, 1.3718] | 1.2525 [1.1496, 1.3718] | +0.0000 |
| S6 70–79, skip 4 | 1.1020 [1.0157, 1.1973] | 1.1020 [1.0157, 1.1973] | +0.0000 |
| S6 80–89, skip 0 | 1.2173 [1.1418, 1.3067] | 1.2173 [1.1418, 1.3067] | +0.0000 |
| S6 80–89, skip 2 | 1.1264 [1.0601, 1.2008] | 1.1264 [1.0601, 1.2008] | +0.0000 |
| S6 80–89, skip 4 | 1.0445 [0.9836, 1.1161] | 1.0445 [0.9836, 1.1161] | +0.0000 |
| S6 90–99, skip 0 | 1.0023 [0.9322, 1.0851] | 1.0023 [0.9322, 1.0851] | +0.0000 |
| S6 90–99, skip 2 | 1.0199 [0.9483, 1.1032] | 1.0199 [0.9483, 1.1032] | +0.0000 |
| S6 90–99, skip 4 | 1.0031 [0.9288, 1.0904] | 1.0031 [0.9288, 1.0904] | +0.0000 |
| S6 All ages with known birth year, skip 0 | 1.1160 [1.0739, 1.1582] | 1.1160 [1.0739, 1.1582] | -0.0000 |
| S6 All ages with known birth year, skip 2 | 1.0658 [1.0249, 1.1077] | 1.0658 [1.0249, 1.1077] | +0.0000 |
| S6 All ages with known birth year, skip 4 | 0.9926 [0.9643, 1.0322] | 0.9926 [0.9643, 1.0322] | +0.0000 |

[Full precision](comparison.json) · [Table 8 draws](table8-draws.npz) · [S6 draws](s6-draws.csv).

## Reproduction

Run these commands from the m231 directory with the original data in place.

```
python analysis/solver_scaling/table8_replay.py --mode identified_only --draws 999 --output-dir analysis/m231_matched/replay/table8
python analysis/m231_matched/s6_matched.py --candidate . --draws 999 --output-dir analysis/m231_matched/replay/s6
```

