# Does corrected Czech mortality follow the 8.5% Gompertz slope?

The m201 fit prescribes an annual Gompertz log-hazard slope of 0.085. It fixes the baseline rate from the first four accumulating weeks and estimates frailty by comparing predicted and observed weekly hazards. This analysis measures the slope that remains in the corrected observations through 2024-W14. It uses the configured fitting weeks, so the result measures agreement in those weeks.

| Cohort, dose 0 at enrollment | Corrected annual log-hazard slope [95% CI] | Residual above 8.5%, percentage points per year [95% CI] |
|---|---:|---:|
| 2021-W24, all known birth years | 10.6% [9.0%, 12.1%] | +2.1 [+0.5, +3.6] |
| 2021-W24, births 1950–1959 | 11.5% [8.4%, 14.7%] | +3.0 [−0.1, +6.2] |
| 2022-W47, births 1950–1959 | 63.4% [41.8%, 84.8%] | +54.9 [+33.3, +76.3] |

All nine W24 birth-decade intervals include zero residual. The pooled result uses its own fit to the combined known-birth-year cohort. The weekly residual screen flagged the pooled point fit and 902 of its 999 bootstrap draws. The main age table includes all 18 five-year bands and the number of valid refits for each. The count-weighted trend is used in bands where log weekly hazards cannot be computed for all resamples.

**W47 is a winter-calibration stress case.** It is the legacy second-booster enrollment on November 21, 2022. W49 was the first accumulating week after a two-week skip. W49–W52 supply the current m201 baseline rate and all four weeks fall outside the designated quiet windows. At 2021-W24, the four calibration weeks W26–W29 all fall in the first quiet window. The W47 result shows the behavior of the fitter with that winter calibration.

- [Observed mortality, quiet windows and winter calibration](czech-dose0-observed-mortality-quiet-windows.png)
- [Normalized hazards and slope comparisons](kcor-dose0-normalized-hazard.png)
- [W24 age-group results and bootstrap diagnostics](w24-residual-slope-by-age.md)
- [Two-cohort fit settings and input hashes](results.json)

## Reproduce

Materialize m201 using the [candidate guide](../../iterative%20review/candidates/m201/README.md). Set the environment variable shown below to that folder, then run the scripts from this evidence directory. The archived counts are aggregate weekly deaths and opening risks by birth band. They are sufficient for the by-age bootstrap. The two-cohort figure replay also reads the original Czech aggregate workbook at the hash recorded above.

```powershell
$env:KCOR_REVIEW_EDITION = 'C:/path/to/materialized-m201'
python -B plot_slope.py
python -B plot_observed_quiet_windows.py
python -B w24_slopes_batched.py
python -B summarize_w24_slopes.py
```

The age replay solves the ordinary fixed-rate objective in batches, checks the fitted trend and screen against ordinary fits, and uses the ordinary solver on every draw in the sparsest bands. All decade results were additionally checked against the full ordinary bootstrap. Full draws and summary values are linked from the age-group report.
