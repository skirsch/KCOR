# m214 — objection 6.1: quantitative stabilization-skip sensitivity

**Date:** 2026-12-11. **Parent:** m213 (preserved). **Decision:** user approved replaying the sensitivity analysis with the current fitter and uncertainty intervals, without changing the default two-week skip.

## Original objection and rationale

[Round 6 finding 6.1](6/README.md) observed that the published Czech sensitivity grid perturbed quiet-window dates and anchor duration, not stabilization skip. The earlier reviewer used the old joint-rate fitter and found a downward trend as the skip increased. [m208](follow-up-m208.md) restored the historical Czech two-week rationale; a quantitative analysis was still needed.

## Reproduction

The replay uses the same 2021-W24 known-birth-year S6 population, dose 2 versus dose 0, fixed 2024-W16 endpoint, configured quiet-window dates, four early calibration/reference weeks, proportional model, and early-calibrated fitter. It uses 999 matched enrollment person-bootstrap draws with the historical seed 20261126. Each draw is reused across skips 0, 2 and 4. All 6,993 default-skip draw contrasts reproduce the published S6 archive to regression tolerance. The three calendar reference weeks are 2021-W27, W29 and W31 respectively.

| Age in 2024 | Skip 0 (95% CI) | Skip 2 (95% CI) | Skip 4 (95% CI) |
|---|---:|---:|---:|
| 40–49 | 1.965 [unavailable] | 1.273 [0.983, 2.467] | 1.004 [0.830, 1.326] |
| 50–59 | 1.489 [1.085, 2.164] | 1.199 [0.932, 1.746] | 1.129 [0.903, 1.652] |
| 60–69 | 1.323 [1.133, 1.600] | 1.249 [1.065, 1.491] | 1.061 [0.957, 1.272] |
| 70–79 | 1.379 [1.264, 1.506] | 1.253 [1.150, 1.372] | 1.102 [1.016, 1.197] |
| 80–89 | 1.217 [1.142, 1.307] | 1.126 [1.060, 1.201] | 1.044 [0.984, 1.116] |
| 90–99 | 1.002 [0.932, 1.085] | 1.020 [0.948, 1.103] | 1.003 [0.929, 1.090] |
| All ages with known birth year | 1.116 [1.074, 1.158] | 1.066 [1.025, 1.108] | 0.993 [0.964, 1.032] |

The only unavailable interval is the 40–49 zero-skip case: draw 477 has no dose-2 deaths in the four calibration/reference weeks, and its anchor is zero. The other 20 contrasts have 999/999 numerical estimates. For the pooled points, residual flags remain present; 999, 999 and 992 of the draws are flagged, respectively.

Pooled paired difference (skip 0 minus skip 2) is +0.050 [0.009, 0.092]; skip 4 minus skip 2 is −0.073 [−0.109, −0.033]. These are changes in the descriptive contrast under different definitions, not a comparison at a common anchor. The pooled reference ratios increase from 1.765 to 1.950 to 2.184, while endpoint ratios change from 1.970 to 2.079 to 2.168. The reference changes more rapidly than the endpoint; this is an important part of why the anchored ratio declines.

## Modification

SI S6.1.2 now reports the above sensitivity table, defines all reference dates, discloses the unavailable interval and point residual flags, and retains the historical two-week rationale. No change to the KCOR fitter, skip default or published two-week estimates. The complete numerical output and reproducible script are in `analysis/s6/skip_sensitivity/`.

[Replay and diagnostics](../../../../work/kcor-review-candidates/m214/analysis/s6/skip_sensitivity/) · [Preserved evidence](m214-verification/) · [Clean paper](../../../../work/kcor-review-candidates/m214/documentation/preprint/paper.pdf) · [Linked redline](../../../../work/kcor-review-candidates/m214/documentation/preprint/KCOR-redline.pdf) · [File manifest](m214-manifest.json).

**Disposition:** implementation and replay complete; independent LLM closure pending. The five-round objections have received their approved corrections, including 13.5's completed counterexample-bootstrap replay tracked in the m213 record. No PR refresh or further LLM evaluation has been launched.
