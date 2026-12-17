# m233 proportional fit warning

December 12, 2026. Parent [m232](follow-up-m232.md). The warning follows the gap-boundary correction and the matched bootstrap replay for [55.4](55/adjudication.md) and its [m231 follow-up](follow-up-m231.md#round-554-bootstrap-follow-up).

When the proportional search finds a distinct local minimum across a gap-offset switch with residual sum of squares at most 1% above the selected minimum, KCOR logs a near-tied fit warning with the alternative variance and relative loss. The `theta0_diagnostics` worksheet carries both numbers. The 1% cutoff is a reporting heuristic. The winning fit and the ordinary person-bootstrap interval use the same estimation and draw rules as m232. The manuscript and redline are inherited from m232.

[Workbook replay script](<../../../../work/kcor-m233-revision/verify_warning.py>) | [Checkpoint manifest](m233-manifest.json)

## Verification

The Round 55.4 point fixture still gives KCOR 1.045023. The dose-2 warning identifies the alternative variance 36.860576 and a 0.5114% higher loss. The dose-0 fit has no warning. Both fitted parameters agree exactly across 64 matched draws per arm with the fixture quiet windows. The ordinary workbook regression has identical point estimates, interval bounds and inference status fields before and after the warning. In that workbook regression the point fit uses the fixture quiet mask and the worker processes use the default Czech quiet windows. The wide interval from the separate 999-draw fixture replay remains documented in m231. Single-minimum and 2%-higher-loss controls do not warn, and a distinct 0.5%-higher-loss control does.

All ten scheduled evaluations on m230 (50 through 59) are complete. No new rounds were scheduled for this reporting change.
