# Review findings addressed through m206

The numbers below refer to rounds 7–9 of the analyst-supplied wave-exponent review series.

## Early-rate calibration (7.1)

An opening rate estimated without allowing for depletion can bias the frailty fit even with exact death counts. m206 profiles over frailty variance. For each candidate variance it inverts survival over the four calibration weeks to find the opening scale. It compares the resulting weekly predictions with the observations in the remaining designated quiet weeks. The anchor is still the four-week cumulative ratio. The paper also states that those weeks must represent the target opening baseline (9.2).

## Czech sensitivity and reported values (7.4)

Table 8, the Czech age-shift analysis, S6 endpoints and trajectories, and the sensitivity grid were replayed with the early-calibrated fitter. All 1,323 sensitivity cells reproduced the preceding run with that fitter. All six primary Table 8 intervals contain 1, with contributing residual flags. The S6 pooled W24 dose-2 versus dose-0 estimate through 2024-W16 is 1.066 [1.025, 1.108].

[Czech outputs and diagnostic results](overlay/analysis/early_calibrated_replays/README.md)

## Wave mask (8.1)

The proportional shortcut now carries the filtered quiet-week and opening-week masks. Weeks marked as waves are excluded from baseline calibration and frailty fitting while that module is active. The primary Czech Table 8 and S6 analyses leave the optional module off.

## Coverage (7.5, 8.2 and 9.1)

S8 simulates independent cohorts, refits every within-group bootstrap draw and checks against the known null. The current fitter’s nominal 95% intervals covered that null in 96/100 datasets in S8. The smaller 999-draw benchmark covered 104/120 unanchored and 109/120 anchored. [Design and replicate-level data](overlay/analysis/current_validation/README.md)

## Optimizer endpoint and signed gap (9.3 and 9.4)

The profile search refines the interval adjacent to its best sampled endpoint. It recovers a true variance of 460 under the ceiling of 500, and retains 500 when the constrained minimum is at that endpoint. The analytically recovered opening rate is no longer checked against obsolete rate bounds in the signed-gap seed.

## Positive-control rounding (9.5)

Table 9’s bounds apply to the two synthetic datasets constructed from expected death counts converted to integers, using the stated exit convention. The replay gave 0.833 [0.778, 0.895] for benefit and 1.159 [1.090, 1.238] for harm.

## Weekly hazard and manuscript labels (9.6)

The paper defines weekly hazard as the integrated log-survival increment and distinguishes the opening calibration quantities from the reported reference. Supplement Table S2 and related labels describe the respective quantities and checks.
