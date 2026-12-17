# m213 — objection 13.5: optional-wave bounded profile search

**Date:** 2026-12-11. **Parent:** m212 (preserved). **Decision:** user approved replacing the two-start local search with the existing bounded one-dimensional profile search, keeping the mathematical model, early rate calibration, wave reconstruction, and person-bootstrap method unchanged.

## What changed and why

[Round 13 B1](13/adjudication.md) reproduced a suboptimal local fit on a 4,800-person history. The old fitter selected theta 15.716845 although theta 75.262658 had a lower residual sum of squares. Its single-cohort normalized growth estimates were 3.825567 and 6.646477 respectively; the [m212 bootstrap](13/13.5-uncertainty/README.md) showed that both lie within the existing wide uncertainty interval.

In `code/kcor_survivor.py`, active-wave fitting now supplies its unchanged scaled squared residual loss to the existing `kcor_early_fit.search_theta` routine. It compares the endpoints (including zero), probes 101 log-spaced positive candidates across the configured range and refines detected local minima. Each candidate analytically recalibrates k and reconstructs the same survivor law. Invalid predictions receive infinite loss rather than an artificial finite residual; no finite candidate produces an error status. The ordinary proportional and future-wave shortcuts are unchanged. This is a more thorough finite numerical search, not a proof that every arbitrarily narrow basin has been found.

## Verification

- The regression reproduces the lower-loss basin near theta 75.262658 and normalized growth 6.646477, and confirms honest failure when every profile evaluation is invalid.
- **15 targeted tests passed** (counterexample, invalid search, earlier wave diagnostics, theta ceiling and related corrections). See [test output](m213-verification/targeted-tests.log).
- Replayed all ten Czech exponent-example point fits from alpha 1 to 1.4. The maximum absolute change in anchored KCOR is 1.94 × 10⁻⁸; all published point values are unchanged at their displayed precision.
- The prior m212 observation that the two minima lie within the model-conditional bootstrap interval is preserved, not interpreted as precise identification.

## Completed matched replays

| Czech 1950–1959, 2021-W24 | m212 KCOR [95% CI] | m213 KCOR [95% CI] |
|---|---|---|
| Alpha 1.00 | 1.286 [1.136, 1.465] | 1.286 [1.136, 1.465] |
| Alpha 1.18 | 1.347 [1.194, 1.536] | 1.347 [1.194, 1.536] |
| Paired change | 0.061 [0.053, 0.070] | 0.061 [0.053, 0.070] |

All 999 matched draws completed at each exponent, with identical numerical statuses and residual flags. Maximum absolute KCOR draw change was 0.0001802. Three points independently reproduced through the ordinary workbook entry point. The manuscript's rounded numerical results are unchanged; the updated evidence and provenance are in the candidate. Ordinary proportional KCOR does not use the changed optimizer.

| Reviewer single-cohort counterexample | Old fit [95% percentile interval] | Corrected fit [95% percentile interval] |
|---|---|---|
| Theta | 15.72 [7.44, 194.61] | 75.26 [7.44, 194.61] |
| Normalized hazard growth | 3.826 [3.432, 19.460] | 6.646 [3.483, 19.464] |

All 999 matched counterexample curves are finite. Both runs have eight upper-bound statuses; residual-screen flags increased from 736 to 745 draws and the new point is flagged. The updated interval includes the original minimum's growth, consistent with poor statistical resolution. These are model-conditional single-cohort intervals, not a two-cohort KCOR or calibrated coverage demonstration.

[Verification and replays](m213-verification/) · [m213 sources](../../../../work/kcor-review-candidates/m213/) · [Clean paper](../../../../work/kcor-review-candidates/m213/documentation/preprint/paper.pdf) · [Code-only linked redline](../../../../work/kcor-review-candidates/m213/documentation/preprint/KCOR-redline.pdf) · [Manifest](m213-manifest.json).

**Disposition:** implemented and verified. Independent LLM closure pending. All 23 five-round findings now have approved corrections. Earlier 6.1 is separately addressed in [m214](follow-up-m214.md). PR #6 is not refreshed.
