# Czech 2021-W24 dose-0 analysis for births 1950–1959

**Current edition:** see the [m210 enrollment-based matched sensitivity replay](current/README.md) for the refit of the worked dose-2 versus dose-0 contrast. The calculations below use the historical joint-rate estimator.

The fixed cohort combines the 1950–1954 and 1955–1959 birth groups. There are 280,822 people at the start of the first modeled week, 2021-W26, after the two-week stabilization skip. The marked wave runs from 2021-W41 through 2022-W12. The fit uses all 41 configured quiet weeks through 2024-W14. The four early fitting weeks already fall in the first quiet window.

At each fixed exponent, the m189 all-window fitter jointly estimates a weekly starting baseline hazard `k` and gamma frailty variance `theta`. The annual Gompertz log-hazard slope is 0.085. Observed wave and gap mortality inform the reconstructed exposures and survivor population. The optimizer compares weekly hazards in the quiet windows. A fitted count for each week uses the opening risk set multiplied by the death probability implied by the fitted weekly hazard.

The uncertainty analysis resamples 999 complete person histories within each source birth band, then combines those bands and refits both exponent candidates on the same draws. The reported bands are central percentile intervals conditional on the indicated exponent and the working model. Intervals for fitted counts describe the fitted totals across draws.

Run `python -B analysis/alpha/czech-w24-example/replay.py` from the candidate root. [Point fits](fit-parameters.csv) · [Counts by quiet week](quiet-week-fitted-deaths.csv) · [Bootstrap estimates and intervals](parameter-bootstrap-summary.csv) · [Workbook fingerprint and fit-status counts](bootstrap-provenance.json)

Add `--grid-only` to reproduce the [14-value sweep](alpha-grid.csv) of point refits from 1.00 through 4.00. Conditional intervals for 1.00 and 1.18 are in the paired bootstrap output.

## First-order sensitivity of the parameter fit

Run `python -B analysis/alpha/czech-w24-example/parameter_screen.py` from the candidate root. The script reconstructs proportional exposure at each quiet-week midpoint from the proportional fit, checks the wave-exit calculation against the observed mortality history, and weights the moments by squared fitted weekly hazard. It compares the screens with full refits at 1.00 and 1.18 and computes intervals for the paired percentage changes directly from 999 draws. [Screen inputs and results](parameter-screen.json) · [Reproduction script](parameter_screen.py)

The week-52 anchored dose-2 versus dose-0 point estimates are the archived m185 Czech 2021-W24 sweep restricted to the 1950–1959 birth decade and exponents 1.00 through 1.40. The endpoint was 2022-06-13. Every cell carried a residual flag and the run used zero bootstrap draws. [Archived points and diagnostic flags](archived-week52-kcor.csv) · [Run settings and file hashes](archived-week52-provenance.json)

## Conditional uncertainty of the week-52 KCOR contrast

Run `python -B analysis/alpha/czech-w24-example/contrast_intervals.py` from the edition root. The script checks the proportional and 1.40 point estimates against the independent archived workbook sweep. For the 1.00 and 1.18 intervals it holds the opening post-skip group sizes fixed, resamples death-week and end-survival histories within each dose and five-year birth group, and uses the same sampled people for both exponents. The dose-2 stream uses the dose-0 integer seed plus one. The dose-0 parameter fits come from the corresponding saved draws. The in-wave and post-wave correction and the four-week reference are recomputed within each draw before forming the anchored ratio. Percentile intervals use all 999 paired draws. The interval for the difference uses the within-draw change. Each draw preserves the fitting diagnostics for both groups. [Conditional estimates and paired difference](contrast-bootstrap-summary.csv) · [Draws and warnings](contrast-bootstrap-draws.csv) · [Replay](contrast_intervals.py)
