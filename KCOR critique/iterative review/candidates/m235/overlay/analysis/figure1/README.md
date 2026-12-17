# Figure 1 weekly illustration

This reproduces the Czech 2021-W24 dose-2 versus dose-0 example for ages 60–69 already described in SI S6. The figure uses the maintained weekly estimator, the default two-week stabilization skip and four-week reference, and 999 matched enrollment bootstrap refits.

Run `make paper-figures` from the repository root or run `python analysis/figure1/build_figure.py` in the regular KCOR Python environment. The script uses the native Czech workbook and the S6 sampler, checks all final draw contrasts and fit status against the existing S6 archive, and writes the figure with weekly curves and pointwise intervals.

- `trajectory.csv` contains observed and adjusted cumulative hazards, and anchored KCOR from the reference.
- `kcor-draws.npz` contains the anchored trajectories for all 999 refits.
- `draw-diagnostics.csv` lists each cohort's fit status and residual flag in every draw.
- `verification.json` records the settings, input hash and endpoint comparison.
