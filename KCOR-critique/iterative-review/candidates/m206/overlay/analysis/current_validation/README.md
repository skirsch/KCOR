# Early-calibrated fitter validation

S8 reuses the 100 original no-wave datasets from m204. Each of the 199 bootstrap draws holds the observed age-by-dose group sizes fixed, matching the default disjoint workbook. Each cohort refit uses its four opening weeks to calibrate the starting mortality rate for every candidate frailty variance. Pooling weights are recomputed within each history.

The percentile interval contained the true KCOR of 1 in 96 of 100 datasets. Exact expected counts gave 1.000000. The workbook verifier independently reconstructed the resampled histories and checked the fitter and endpoint on three original datasets and five resamples from each.

The separate [Round 9 no-wave simulation](round9/coverage.py) evaluates anchored and unanchored coverage with two smaller cohorts and 999 draws per dataset. Run `python analysis/current_validation/round9/coverage.py` from the candidate root. The [replicate-level results](round9/coverage_999.csv) record both estimates and their intervals.

[Summary](summary.json) · [Dataset estimates and intervals](replicates.csv) · [Bootstrap draws](draws.npz) · [Workbook verification](workbook-verification.json) · [Historical two-stage benchmark](two-stage-historical.json)

Run from the candidate root.

~~~sh
python analysis/current_validation/coverage.py . analysis/current_validation
python analysis/current_validation/verify_workbook.py . analysis/current_validation/workbook-verification.json
~~~
