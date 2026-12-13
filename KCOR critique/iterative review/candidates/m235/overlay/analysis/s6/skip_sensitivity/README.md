# Czech S6 stabilization-skip sensitivity

The 2021-W24 enrollment is fixed. Doses 2 and 0, known-birth-year population, 2024-W16 endpoint, the configured calendar quiet windows, early-calibrated estimator, proportional gamma model, and four accumulating reference weeks are retained. Only stabilization skip changes (0, 2, 4). The first modeled weeks are W24, W26, W28; reference ends W27, W29, W31.

Run `python analysis/s6/skip_sensitivity/skip_sensitivity.py --workers 6` from the candidate root. The 999 person-bootstrap histories use the same seed and source-stratum ordering as the published S6 replay, and each sampled history is used at all three skips. All 6,993 default-skip contrasts match the existing S6 draws within the regression tolerance. Unknown birth years are excluded from the pooled estimate.

[Point estimates, parameters and anchor ratios](skip-points.csv) · [All intervals and diagnostics](skip-summary.csv) · [Draws](skip-draws.csv) · [Paired differences from skip 2](paired-skip-differences.csv) · [Provenance](skip-provenance.json).

The zero-skip age 40–49 contrast has one undefined bootstrap draw (477), with zero dose-2 deaths in the four-week reference and no positive early calibration rate. Its interval is withheld under the standard complete-draw rule. Other contrasts have all 999 draws; residual and numerical flags are retained.

The default two-week skip remains unchanged. This sensitivity comparison does not hold the reference date fixed and is not a causal effect estimate.
