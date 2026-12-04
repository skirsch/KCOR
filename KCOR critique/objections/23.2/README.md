# 23.2 · Weekly residual warnings in the sensitivity heatmap

The ordinary fitter records whether a dose group's weekly death counts trigger its exploratory residual screen. The sensitivity export used only the numerical fit status. Two reviewers also found a block of archived values that differed from fresh workbook calculations. [Reporting evidence](../../iterative%20review/evaluations/23/b1-same-context-reassessment.md) · [Independent numeric replay](../../iterative%20review/evaluations/23/b2-same-context-reassessment.md)

In candidate m187 the workbook's **Cell details** sheet and its companion CSV identify the numerator and denominator screens separately as `flag`, `clear` or `unavailable`. The heatmap reports the number of flagged quiet-window placements in each displayed panel. The revised figure caption reports the count across the full sweep. A weekly residual flag means at least one observed weekly death count triggered the existing model-discrepancy screen. Each reference length for a given pair and quiet window uses the same two fits.

The sensitivity replay generates the grid, table and figure together from the ordinary workbook entry point. It reopens the exported workbook and compares every numeric grid cell with the CSV, checks every arm qualification and records the SHA-256 hashes of the model, settings, input workbook, replay, figure and cell data. Run `python analysis/sensitivity/replay.py` from the m187 candidate. [Per-cell table](KCOR_SA_cells.csv) · [Run fingerprints and flag counts](provenance.json) · [Working candidate](../../../work/kcor-review-candidates/m187/analysis/sensitivity/)

This follows [22.4](../22.4/README.md) for numerical warnings and [8.8](../8.8/README.md) for sensitivity-figure provenance.

## Results

All 1,323 workbook cells matched the corresponding CSV values to numerical precision. Across the 189 distinct dose-pair and quiet-window combinations, both arms flagged in 150, only the numerator flagged in 9, and only the denominator flagged in 30. All numerical fits returned a successful status. The heatmap displays three of the 27 comparisons, each with seven windows.

Relative to the m186 archive, 49 cells differed by more than 0.000001, all at enrollment 2022-W47 with the window starting 2023-W01. The largest absolute difference was 0.00177422 for dose 4 versus 0 at a two-week reference. Fifteen of 27 comparisons still have grid points on both sides of one. The overall range rounds to 0.699–1.603.

The regression tests passed for single-arm residual flags in either direction, a historical workbook with missing diagnostics, numerical fallback warnings, and ordinary versus sensitivity estimates in both proportional and forced-alpha runs. The [source patch](../../iterative%20review/evaluations/23/m186-m187.patch) and [linked redline patch](../../iterative%20review/evaluations/23/m186-m187-redline.patch) both replayed against m186. The [clean paper](../../iterative%20review/KCOR-clean.pdf) and [linked redline](../../iterative%20review/KCOR-redline.pdf) contain the regenerated Figure S4.
