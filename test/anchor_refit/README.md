# Anchor and parameter-refit audit

Independent sensitivity analysis at main commit `82f546c`, December 1, 2026.
This is not a reproduction of Jasmin's screenshot: his new script was unavailable.
Production code and dataset YAML are not changed.

## Comparison

All methods receive identical weekly hazards and counting-process histories.

| Method | Parameters used for inversion | Final divisor |
| --- | --- | --- |
| A_current | Production fixed-early-k, fitted-theta pipeline | Ratio of adjusted cumulative hazards after four accumulating weeks |
| B_anchor_only | Same as A | Joint all-weeks fitted k2/k0 |
| C_refit_only | Joint all-weeks k/theta | Ratio of these newly adjusted cumulative hazards after four accumulating weeks |
| D_refit_and_anchor | Same as C | Same fitted k2/k0 as B |
| E_current_own_k | Same as A | Production's own early-window k2/k0 |
| F_exact_refit_and_anchor | Joint exact-discrete all-weeks k/theta | Exact-discrete fitted k2/k0 |

B uses a joint fit to obtain the alternative final divisor, but retains A's
theta and entire cumulative-hazard curve. C retains the early-window *rule*,
recomputing that divisor from its refitted curves. A versus B and C versus D
therefore isolate final normalization. A versus C retains the same normalization
rule; B versus D holds the fitted-k divisor numerically identical.

Joint fitting uses unweighted hazard least squares with fixed Gompertz gamma,
three initial theta values, positive k and theta in [0,100]. The main joint model
uses production's start-of-week hazard approximation. F uses exact integrated
weekly gamma-frailty hazards to check discretization effects. These joint fits
have no intervention terms or wave offsets. For empirical data, replacing the
production quiet-window/delta fitting pipeline with this all-weeks model changes
both the fit window and fitting architecture; it is not solely an optimizer change.

NPH correction is off throughout. Fit success and warning flags are retained;
outputs with flags are not silently excluded or represented as accepted results.

## Simulations

104 accumulating weeks, one million people per arm, baseline weekly k=(.001,.0005)
and gamma-frailty theta=(4,.5) for reference and exposed arms, gamma=.085/52.
Exact gamma marginal survival determines death-week/survivor probabilities.
Each sampled individual belongs to one category, so risk-set dependence across
weeks is preserved. Both arms start at the first accumulating interval with the
stated frailty distribution; no pre-skip deaths are simulated.

Effects multiply the exposed arm's individual baseline hazard **before** frailty
depletion. Scenarios are null; 50% higher hazard in weeks 0-11 or 24-35; 50% lower
hazard in weeks 24-35; sustained 50% higher or 30% lower hazard from week 0; and
50% higher hazard from week 24 onward. Week numbers here are zero-based.
All weeks enter the synthetic fit, deliberately testing effect contamination.

Each scenario includes one exact expected-count calculation (repetition -1)
and 100 independent sampled datasets. These datasets are shared across methods;
they are **not bootstrap draws or a confidence-interval coverage study**.
Sampling quantiles describe repeated-dataset variation, not uncertainty in the
known simulation truth. The expected-count result is kept separate from sample means.

Two truths are reported: cumulative hazard relative to the known untreated
baseline ratio, and the same contrast normalized to its own first four weeks.
These are different estimands if the effect is already present in the anchor.
In particular, an early-anchored sustained-effect truth is exactly one even when
the baseline-relative truth is 1.5 or .7. Fitting the exposed baseline without
external information cannot identify a constant effect separately from k.

## Empirical analysis

Input: `data/Czech/KCOR_CMR.xlsx`, enrollments 2021-W20 and W24, dose 2 versus 0,
birth years 1950-1959, summed over sex and DCCI. Two enrollment weeks are skipped.
Endpoint includes the week starting December 26, 2022, ending January 1, 2023.
Only observations through that endpoint enter the fits. Current production uses
configured quiet windows available before this cutoff; joint alternatives use
all accumulating weeks. This differs from a fit that uses later follow-up.

Closed risk-set recurrences and common weekly grids are checked before a
conditional, within-arm person bootstrap of death-week/survivor categories.
The 200 draws are paired across methods, and both parameters and divisors are
recomputed on every draw. Point estimates are repetition -1, excluded from
percentile/basic interval calculations. These intervals propagate sampling
uncertainty under this resampling model; they do not establish model validity.

The script retains the small extracted input CSV. Delete only that task-owned
cache if intentionally rerunning against an updated workbook. The manifest
records the source commit, script/source hashes, workbook size and modification
time, settings and random seed.

## Run

```powershell
python test/anchor_refit/run_comparison.py --reps 100 --bootstrap 200
```

Use `--mode simulation` or `--mode empirical` for a separate requested check.
Outputs are under `test/anchor_refit/out/`; see `REPORT.md` for results.
