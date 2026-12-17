# m211 — objection 13.2: rebased time for historical cumulative-hazard fits

**Date:** 2026-12-10. **Parent:** m210 (preserved). **Decision:** approved correction of the historical simulation time origin. The current early-calibrated KCOR estimator, input data, and bootstrap procedure are unchanged.

## Original error and correction

[Round 13 A2](13/adjudication.md) identified a mismatch between the elapsed-time input to the zero-intercept cumulative-hazard fit and the time over which mortality was accumulated. For zero-based week index \(j\) and skip \(s\), an end-of-week cumulative sum includes \(j+1-s\) weeks, while an opening-boundary sum includes \(j-s\) weeks. The historical callers instead passed \(j\). This could distort both baseline rate and estimated frailty.

| Source | Before | After |
|---|---|---|
| `generate_sim_grid.py`, `generate_tail_sampling_sim.py` | Event week \(j\) for end-of-week cumulative hazard. | \(j+1-s\); exclude pre-skip weeks from the fit. |
| `generate_s7_sim.py` | Event week \(j\) for opening-boundary cumulative hazard. | \(j-s\); retain the same indexed observations. |
| `generate_skip_weeks_sensitivity.py`, `generate_rollout_sim.py` | Same end-of-week error found in directly related historical callers. | Same \(j+1-s\) correction. |

No change to generating parameters, simulated deaths, fitting windows (except exclusion of any pre-skip rows), anchors, estimands or core KCOR. The original counts were reproduced and verified for the six-scenario grid, three tail scenarios and S7 example; all S7 observed-hazard trajectories are identical. Reused the archived Cox summaries for the grid since counts and comparator procedure are unchanged, and verified all RMST values. The rollout comparator was regenerated and agrees with its archive.

## Before and after

The gamma null has true median anchored KCOR 1 and generating variances 1 and 0.3. Values below are deterministic point results or single sampled trajectories as specified in the historical experiments, not confidence intervals.

| Quantity | m210 | m211 |
|---|---:|---:|
| Gamma null: dose-0 fitted variance (true 1) | 0.552593 | 0.9999997 |
| Gamma null: dose-1 fitted variance (true 0.3) | ~0 | 0.29999999 |
| Gamma null: median anchored KCOR | 1.007110 | 1.000000 |
| Injected harm: median anchored KCOR | 1.130072 | 1.108879 |
| Injected benefit: median anchored KCOR | 0.947909 | 0.958394 |
| Non-gamma null: median anchored KCOR | 0.987399 | 0.979448 |
| Contamination stress: median anchored KCOR | 1.038911 | 1.038911 |
| Sparse deterministic null: median anchored KCOR | 1.009324 | 1.000000 |
| Tail-sampling null: median anchored KCOR | 0.950123 | 0.972917 |
| Tail-sampling harm: median anchored KCOR | 1.048428 | 1.048428 |
| Tail-sampling benefit: median anchored KCOR | 0.918093 | 0.944470 |
| S7 late step: unaffected cohort variance (nominal 0.3) | 0.111385 | 0.289692 |
| S7 late step: exposed cohort variance (nominal 0.8) | 0.580232 | 0.772143 |
| Rollout historical median anchored KCOR | 0.966423 | 0.961792 |

All 13 S7 fits succeeded for both cohorts. The deterministic gamma null now recovers the generating parameters and the null. Not every stress-case result moves toward its nominal target, and the tail-sampling generator issue in **13.3** remains pending: no new validation claim about that experiment's mortality sampling is made before it is resolved.

## Verification and paper

- Five new regression cases passed, including deterministic gamma-null recovery at skip lengths 0, 2, 4 and 8, and the S7 opening-boundary convention.
- Six comparator scenarios, three tail scenarios and 13 S7 trajectories were regenerated. Related skip-sensitivity figure and rollout results regenerated. The earlier historical cohort-size and approximate Poisson-bootstrap coverage archives are explicitly labeled pre-correction; they are superseded as validation evidence by the current independent S8 study, and were not represented as new coverage runs.
- Main Table 10 caption reports exact gamma-null recovery and correct time convention. SI S4.5 and S4.6 describe the rebased fit without implying use of the current production fitter.
- [Reproductions and logs](m211-verification/) · [m211 candidate](../../../../work/kcor-review-candidates/m211/) · [Clean PDF](../../../../work/kcor-review-candidates/m211/documentation/preprint/paper.pdf) · [Linked redline](../../../../work/kcor-review-candidates/m211/documentation/preprint/KCOR-redline.pdf) · [File manifest](m211-manifest.json).

**Disposition:** implemented and verified; independent review pending. Remaining five-round objections: 13.3 and 13.5. Earlier 6.1 remains deferred separately. PR #6 has not been refreshed.

## Additional regression requested by the user: usual Czech slice

2026-12-10. Replayed Czech 2021-W24, births 1940–1949, dose 2 versus dose 0, anchored at the fourth accumulating week, through the week beginning 2022-12-26 (ending 2023-01-01). Optional wave correction inactive. Used the original 999 enrollment-based matched person-bootstrap draws and their seeds. The KCOR is **1.1310805068704715 [1.0433915196029298, 1.2309199694245196]**, identical to the saved m206 result. The full draw CSV and result JSON are byte-identical to m206, including fitted variances, anchor and residual flags. Dose 2 has the same residual warning; zero failed numerical fits.

All 39 non-cache code files are byte-identical between m210 and m211, and the Czech workbook and YAML have matching SHA-256 hashes across m206, m210 and m211. Hence 13.2 changes neither the point nor the uncertainty interval in this slice. [New replay results](m211-verification/w24-1940-end2022-m211.json) · [All draws](m211-verification/w24-1940-end2022-m211-draws.csv) · [Source/configuration hash audit](m211-verification/usual-slice-hash-audit.json).

**Subsequent checkpoint:** [m212](follow-up-m212.md) implements 13.3 while retaining the elapsed-time correction and preserving m211.
