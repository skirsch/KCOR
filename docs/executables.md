# Executables

This guide lists the main KCOR executable entry points and their usual inputs/outputs.

## Czech pretreatment covariate and design audit

- Paths: `test/causal_design_audit/audit_registry.py`, `test/causal_design_audit/check_demographics.py`.
- Purpose: full read-only field/timing/missingness audit and descriptive comparison-stratum overlap; follow-up distinguishes birth-year sentinel missingness and dose-slot semantics. Does not estimate causal effects.
- Commands: `python test/causal_design_audit/audit_registry.py`; `python test/causal_design_audit/check_demographics.py`.
- Input: `data/Czech/records.csv`; Python with pandas and numpy. Full scan uses 400,000-row chunks; follow-up uses 500,000.
- Outputs: `test/causal_design_audit/out/` aggregate CSV/JSON and source/script provenance manifest; interpretation in `REPORT.md`, official methodology in `source/`.
- Assumptions: representative-person rule retains first infection or no recorded infection; row ID is not a longitudinal patient key. Overlap pools use known sex and birth-band starts 1900–1995, not exact adult ages. Pool membership counts are not trial assignments, and repeat week memberships are not unique people.

## Anchor and parameter-refit sensitivity audit

- Path: `test/anchor_refit/run_comparison.py`.
- Purpose: separate final normalization changes from joint k/theta refitting,
  with exact expected-count and sampled known-effect simulations and paired
  empirical person bootstraps. Does not modify production analysis.
- Command: `python test/anchor_refit/run_comparison.py --reps 100 --bootstrap 200`.
- Inputs: current `code/KCOR.py`, Czech configuration, `data/Czech/KCOR_CMR.xlsx`.
- Outputs: `test/anchor_refit/out/` CSV tables, provenance manifests, and simulation plot.
- Options: `--mode simulation|empirical|all`, `--seed`; default seed 20261201.
- Assumptions: NPH off; empirical fits end January 1, 2023; all-weeks refit is
  an independent sensitivity estimator, not a reproduction of coauthor code.
- Details: `test/anchor_refit/README.md`.
- Output verification: `python test/anchor_refit/audit_outputs.py`; checks paired
  completeness and provenance, writes `audit.json`, paired contrasts, diagnostic
  rates and the empirical plot without rerunning fits.
- PR #6 follow-up: `python test/anchor_refit/test_pr6_fix.py --reps 100` tests
  frozen m185 against the seven known-effect scenarios, adds a genuine untreated
  calibration experiment, and reproduces W20/W24 original points. Uses the minimal
  hashed snapshot in `test/anchor_refit/pr6_source/`; writes `pr6_out/`.
- Clean-window sensitivity: `python test/anchor_refit/pr6_clean_windows.py` tests
  expected counts with simulator-known effect-free intervals; these labels are
  not inferred from empirical data. See `test/anchor_refit/PR6_FINDINGS.md`.

## Root Makefile

Path:

- `Makefile`

Typical commands:

```bash
make KCOR DATASET=Czech
make monte_carlo DATASET=Czech MC_ITERATIONS=200 MC_ENROLLMENT_DATE=2021_24
make KCOR_variable DATASET=Czech
```

Notes:

- Prefer WSL for Makefile targets because several recipes assume Unix tools.
- `DATASET` defaults to `Czech`.

## code/KCOR_CMR.py

Purpose:

- Builds cohort mortality-rate workbooks from standardized records.
- In Monte Carlo mode, creates bootstrap CMR input workbooks for KCOR.

Typical command:

```bash
python3 code/KCOR_CMR.py data/Czech/records.csv data/Czech/KCOR_CMR.xlsx
```

Monte Carlo command:

```bash
PYTHONIOENCODING=utf-8 MONTE_CARLO=1 MC_ITERATIONS=200 MC_THREADS=8 \
MC_ENROLLMENT_DATE=2021_24 MC_YOB_START=1940 MC_YOB_END=1949 \
MC_INCLUDE_AGGREGATES=0 DATASET=Czech \
python3 code/KCOR_CMR.py data/Czech/records.csv data/Czech/KCOR_CMR_MC.xlsx
```

Key inputs:

- `data/<DATASET>/records.csv`
- `data/<DATASET>/<DATASET>.yaml`

Key outputs:

- `data/<DATASET>/KCOR_CMR.xlsx`
- `data/<DATASET>/KCOR_CMR_MC.xlsx` in Monte Carlo mode

Important environment variables:

- `MONTE_CARLO=1`
- `MC_ITERATIONS`
- `MC_THREADS`
- `MC_ENROLLMENT_DATE`
- `MC_YOB_START`
- `MC_YOB_END`
- `MC_INCLUDE_AGGREGATES`
- `DATASET`

## code/KCOR.py

Purpose:

- Computes KCOR dose-pair curves and summaries from a CMR workbook.
- In Monte Carlo mode, refits normalization per replicate and summarizes KCOR distributions.

Typical command:

```bash
python3 code/KCOR.py data/Czech/KCOR_CMR.xlsx data/Czech/KCOR.xlsx "Primary Analysis" KCOR_summary.log
```

Monte Carlo command:

```bash
PYTHONIOENCODING=utf-8 MONTE_CARLO=1 MC_ITERATIONS=200 \
MC_ENROLLMENT_DATE=2021_24 MC_YOB_START=1940 MC_YOB_END=1949 \
MC_INCLUDE_AGGREGATES=0 DATASET=Czech \
python3 code/KCOR.py data/Czech/KCOR_CMR_MC.xlsx data/Czech/KCOR_MC.xlsx \
"Monte Carlo Analysis" KCOR_MC_summary.log
```

Key inputs:

- `data/<DATASET>/KCOR_CMR.xlsx` or `data/<DATASET>/KCOR_CMR_MC.xlsx`
- `data/<DATASET>/<DATASET>.yaml`

Key outputs:

- `data/<DATASET>/KCOR.xlsx`
- `data/<DATASET>/KCOR_summary.log`
- `data/<DATASET>/KCOR_summary.xlsx`
- `data/<DATASET>/KCOR_MC.xlsx` in Monte Carlo mode
- `data/<DATASET>/KCOR_MC_summary.log` in Monte Carlo mode

Important notes:

- Iteration `0` in Monte Carlo mode is the original-data point estimate.
- Bootstrap CI percentiles should generally be computed from resample iterations only.
- With default `AGE_RANGE=10`, raw birth years `1940-1949` are output as `YearOfBirth=1940`.

## code/KCOR_variable.py

Purpose:

- Builds variable-cohort aggregation outputs.

Typical command:

```bash
python3 code/KCOR_variable.py data/Czech/records.csv data/Czech/KCOR_variable.xlsx
```

Key outputs:

- `data/<DATASET>/KCOR_variable.xlsx`

## Mortality analysis scripts

Paths:

- `code/kcor_mortality.py`
- `code/kcor_mortality_stats.py`
- `code/kcor_mortality_plots.py`
- `code/kcor_mortality_sensitivity.py`
- `code/kcor_mortality_age_stratified.py`

Purpose:

- Run alternate mortality analyses, statistical summaries, plots, sensitivity grids, and age-stratified outputs.

Typical Makefile entry points:

```bash
make mortality
make mortality_stats
make mortality_plots
make mortality_sensitivity
make mortality_age
```

Key outputs:

- `data/Czech2/kcor_mortality_output`
