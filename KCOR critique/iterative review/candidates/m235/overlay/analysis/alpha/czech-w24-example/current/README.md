# Czech alpha sensitivity with the early-calibrated estimator

The worked example retains the original 2021-W24 enrollment, 1950–1959 birth decade, dose 2 versus dose 0, two-week skip, four-week anchor, and week-52 endpoint (2022-W24, June 13). The four quiet calibration weeks determine the opening scale at each candidate variance; the other 37 designated quiet weeks score frailty. The wave spans 2021-W41 through 2022-W12.

| Supplied alpha | Anchored KCOR | 95% conditional interval |
|---:|---:|---:|
| 1.00 | 1.286 | [1.136, 1.465] |
| 1.18 | 1.347 | [1.194, 1.536] |
| 1.18 minus 1.00 | +0.061 | [+0.053, +0.070] |

Across ten supplied values of alpha from 1.00 to 1.40, the point estimates increase from 1.286 to 1.410. All 999 matched bootstrap draws at each of 1 and 1.18 completed with numerical status OK for both fits. Dose 2 triggered the residual screen in all point fits and all refitted draws. Dose 0 triggered it in 525 and 519 draws, respectively. These are model-conditional descriptive estimates.

Run `python -B analysis/alpha/czech-w24-example/current_replay.py` from the edition root. The historical bootstrap seeds remain in use. The m210 replay fixes each observed 2021-W24 enrollment size within dose and five-year birth band, resamples complete death/survival histories, then applies the two-week skip. The previous m209 replay fixed the W26 post-skip risk sets. All ten point-grid rows are identical; see the provenance for the enrollment accounting and sampled W26 ranges. The separate [workbook verifier](../verify_current_workbook.py) checks the same points through the ordinary workbook entry point.

[Point grid with k and theta](point-grid.csv) · [Conditional intervals](bootstrap-summary.csv) · [Paired bootstrap draws](bootstrap-draws.csv) · [Provenance](provenance.json) · [Ordinary workbook verification](workbook-verification.csv)

m213 (objection 13.5) replaced the two-start wave optimizer with the bounded profile search. All ten point estimates and the 999-draw interval summaries are unchanged at the printed precision; fit-status and residual-screen counts are identical.
