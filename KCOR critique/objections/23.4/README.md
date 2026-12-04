# 23.4 · How much does the 2023 quiet window influence Czech S6 KCOR?

In the 2021-W24 Czech all-ages cohort, the Round 23 reviewer fitted earlier quiet windows and predicted 12,068 dose-0 deaths for 2023-W19 through W40. There were 13,704 recorded deaths. In dose 2, the prediction was 17,815 versus 17,779 recorded. The paired bootstrap measures how much this window influenced the published dose-2 versus dose-0 KCOR at 2024-W16. [Reviewer’s held-out prediction check](../../iterative%20review/evaluations/23/b3-same-context-reassessment.md#1-baseline-shape-and-frailty-remain-inseparable-without-substantive-assumptions)

The two fits use the same fixed cohorts and reference, with the ordinary proportional fitter. Both count deaths through the endpoint. The omitted-window fit drops 2023-W19 through W40 from the quiet-week fit mask. The later 2024 quiet window remains in both fits. Each fit uses the same 999 samples of person histories, stratified by dose and source birth band. The resampling also includes the unknown-age stratum. The analysis computes the change within each draw as omitted minus full. The reported intervals are the 2.5th and 97.5th percentiles.

| Fit | KCOR or change | 95% person-bootstrap interval |
|---|---:|---:|
| All quiet windows | 1.1356 | 1.0860 to 1.1887 |
| Omit 2023-W19 through W40 | 1.1224 | 1.0691 to 1.1811 |
| Change, omitted minus full | −0.0132 | −0.0357 to +0.0093 |

The estimated drop is 1.16% relative to the published point. Both endpoint intervals remain above one, and the paired interval includes zero. The endpoint sensitivity and the held-out forecast measure different properties of the fit. In particular, the forecast shortfall of 1,636 dose-0 deaths still applies to the earlier-window model.

All 999 draws completed for both fits, with no upper-bound flags. Omitting the window reduced the dose-0 weekly residual warnings from 940 to 628 of 999 draws. Dose-2 warnings were 987 and 986, respectively. The screen assesses only the included weeks, which fell from 41 to 19. The full-fit intervals reproduce the archive, and each full-fit draw matched within 2.3 × 10⁻¹⁶.

Run `python "KCOR critique/objections/23.4/paired_window_bootstrap.py"` from the workspace. It uses m188 by default and validates the reconstructed all-ages cohorts, both observed point estimates, and the individual full-fit results from the archived S6 bootstrap. [Summary and diagnostics](paired_window_summary.json) · [Paired draws](paired_window_draws.csv)

## Where the forecast missed

Using the earlier windows and anchors, the replay reproduces the reviewer’s totals in both years. The forecast initializes cumulative exposure from survival observed before the held-out window and projects the full window without updating the forecast with deaths inside it. The gap is observed minus expected. Its 95% interval comes from refitting and evaluating on each of the same 999 resampled histories used for the endpoint analysis.

| Quiet window | Dose at enrollment | Predicted deaths | Recorded deaths | Gap [95% person-bootstrap interval] |
|---|---:|---:|---:|---:|
| 2023-W19 through W40 | 0 | 12,068 | 13,704 | +1,636 [+577, +2,535] |
| 2023-W19 through W40 | 2 | 17,815 | 17,779 | −36 [−455, +372] |
| 2024-W11 through W14 | 0 | 2,299 | 2,332 | +33 [−64, +133] |
| 2024-W11 through W14 | 2 | 3,364 | 3,334 | −30 [−154, +73] |

Dose 0 had more deaths than predicted in all 22 weeks of the 2023 window. Fitting separately within each age stratum attributed 1,293 of the 1,792 net forecast errors (72%) to the unknown-birth-year stratum. Its forecast was 1,538 and its observed count was 2,831, a gap of 1,293 [95% bootstrap interval 863–1,641]. Its observed deaths exceeded forecast in all 22 weeks. The sum across known-age models was 10,374 predicted and 10,873 recorded. The sum of age-specific forecasts differs from the pooled-model forecast because each stratum is fitted separately. Dose 2 had no unknown-age members. [Weekly numbers](forecast_weekly.csv) · [Forecasts by age](forecast_by_age.csv) · [All-ages intervals](forecast_intervals.csv) · [Unknown-age interval](unknown_age_forecast_intervals.csv)

The raw-registry audit reproduced the unknown-age opening risk and deaths in every held-out week. The stratum included 1,587,166 people at enrollment, of whom 1,576,017 had missing sex and none had a recorded dose date. The data dictionary specifies a dash for an unknown birth year. In that group the crude weekly death rate rose from 6.41 to 8.17 per 100,000 between the same weeks in 2022 and 2023. This shows where the shift in observed mortality occurred. The reason for the rise remains open. The workbook marks 27 of the 13,704 dose-0 deaths as having a COVID death field, with zero in the unknown-age stratum. The flag describes available documentation. [Registry audit](unknown_age_audit.json) · [Official data dictionary, p. 5](https://beta-nzip.uzis.cz/data/isin-covid/metodicke-popisy/Otevrena-data-NR-26-30-covid-19-prehled-populace-2024-01.pdf#page=5)

Refitting the earlier windows with annual Gompertz slopes of 0.065 and 0.105 moved the dose-0 forecast only to 12,003 and 12,133. Including the later 2024 window while still omitting the 2023 target window raised the retrospective prediction to 13,444. The latter calculation uses later data and their fit offsets and is a sensitivity check on the calibration period. [Fit sensitivity](forecast_fit_sensitivity.csv)

To reproduce, run `diagnose_forecast.py`, then `audit_unknown_age.py`, then `diagnose_forecast.py --unknown-age` from this directory with the m188 inputs. The independent age-stratum analysis describes the prediction error in this registry comparison. The endpoint sensitivity is reported above.
