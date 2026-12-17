# m215 — 15 approved corrections from rounds 15–19

**Date:** 2026-12-11. **Parent:** m214 (preserved). **Decision:** implement the 15 unannotated straightforward fixes; defer the four annotated fixes for discussion. No fitter redesign, skip change, anchor change, PR push or new review.

| First-discovery ID | Before / problem | After / reason | Scope |
|---|---|---|---|
| [15.1](15/adjudication.md) | The fallback donor ages could include an age not present in both compared groups. | Cache the weights by enrollment, draw and dose pair and restrict donor ages to that pair's eligible ages; the rate still uses all doses within eligible ages. | Ordinary pooled point and bootstrap. |
| [15.3](15/adjudication.md) | KRF dose dates retained but source product codes discarded. | Sort paired dates and products together; preserve known manufacturer codes, distinguish other from missing. | KRF import, not Czech. |
| [15.5](15/adjudication.md) | Pooled overlap could conceal impossible sex-specific nested histories. | Check sex-specific residual death/survival cells wherever sex partitions are comparable; keep pooled validation. | Nested Table 8 input and bootstrap. |
| [15.7](15/adjudication.md) | Cox described as necessarily individual-level. | State that grouped risk and event counts can suffice for a group-only Cox model. | Manuscript. |
| [15.8](15/adjudication.md) | Claimed all analyses weekly despite monthly and event-time examples. | Restrict to the main weekly method. | Manuscript. |
| [16.3](16/adjudication.md) | Ancillary DS-CMRR interval omitted shared reference counts. | Include covariance with the reference under the existing Poisson/effective-count approximation; anchor interval exactly [1,1] when defined. | Comparator only, not KCOR person bootstrap or point estimator. |
| [16.4](16/adjudication.md) | KM divided by survivors after week one. | Use original enrollment population; retain first-week losses. | Kaplan–Meier comparator. |
| [16.5](16/adjudication.md) | KM derived dates from first Monday in January. | Use ISO year/week Monday. | Kaplan–Meier comparator. |
| [17.1](17/adjudication.md) | Described both direction and magnitude of ideal population Cox bias as horizon-dependent. | Correct direction for the stated design; distinguish finite-sample variation. | Manuscript. |
| [17.3](17/adjudication.md) | Zero/undefined reference fell back to 1 in the ancillary count ratio. | Use exact calendar reference, return unavailable for invalid reference; preserve unanchored ratio. | Ancillary count worksheet. |
| [17.4](17/adjudication.md) | Arbitrary clipping of representable Gompertz exponential biased an extreme optional-wave null. | Calculate the actual weekly increment using stable arithmetic; report numerical-range failure when not representable. | Nondefault optional wave. |
| [18.3](18/adjudication.md) | Pooled geometric anchored ratios labeled direct ASMR. | Explicit age-pooled KCOR label; keep numerical group IDs. | Output labels. |
| [18.4](18/adjudication.md) | Bound stated without restricting interior-gap endpoints. | Clarify bound requires parameter-determined reference/endpoint or partial-gap exposure specification. | Manuscript; no change to bootstrap. |
| [18.5](18/adjudication.md) | Overbroad statement that age standardization cannot remove shape differences. | Distinguish measured age composition from within-age depletion. | Manuscript. |
| [19.4](19/adjudication.md) | Gap warnings included an intermediate state overwritten at a subsequent wave opening. | Record only gaps with a modeled quiet re-entry; keep survivor predictions and prior wave-to-gap diagnostic. | Optional-wave warning only. |

## Verification

- 15.1: same paired ages give 1.3799993045981966 whether or not an unrelated unpaired age is added. Standalone, batched, reordered and shuffled replicate pooling and workbook status checks pass.
- 15.3: regression checks dose dates and product codes remain paired after sorting. No Japan/KRF full-population replay pending roster/censor decisions.
- 15.5: invalid synthetic inclusive group withheld (NaN, invalid_risk_history); its valid constituent groups stay 1. Both actual Table 8 sheets (2021_24 and 2022_06, dates parsed from input) pass stricter validation, with minimum residual deaths and final survivors zero. The dedicated calculator and complete pair membership are unchanged; existing matched Table 8 results remain archived, not a new 999-draw replay.
- 16.3: regenerated DS-CMRR workbook/plot using current Czech input and historical comparator settings. Matching m214/m215 run on identical input: all 3,132 points unchanged; all 18 defined anchors now [1,1]. Pooled reference CI before [0.932001,1.072960]; age 1950 before [0.802699,1.245797]. The previously archived comparator had different source provenance; this comparison holds the input fixed. Delta-method intervals remain approximate.
- 16.4–16.5: all eight existing Czech KM plots regenerated from the current input and original comparator settings.
- 17.3: raw ratio 2.1 retained and undefined anchored ratio withheld; primary KCOR already correctly unavailable.
- 17.4: exact-null stress fixture (nondefault high slope) changes 1.715518 to 0.999999632. Ordinary Czech slope does not reach the former clipping threshold.
- 19.4: alpha 1.00 and 1.18 fixture predictions bit-for-bit unchanged; discarded pre-wave gap no longer reported as a clamp or re-entry.
- Usual Czech slice, 2021-W24, 1940–1949, dose 2 vs 0, endpoint 2022-W52 (2022-12-26), proportional mode: 999 matched enrollment draws reproduce 1.1310805069 [1.0433915196,1.2309199694] exactly, with the existing dose-2 residual flag (999 flagged draws). No change versus m211.
- Optional Czech W24 worked-example workbook spot checks match archived points at alpha 1.00, 1.18 and 1.40 (1.285943, 1.346696, 1.410267). This is a point replay, not a new full alpha bootstrap.
- Targeted pytest: 20 passed, includes six new regression tests. Full parent-collected suite: 69 passed, one existing legacy CFR test fails because the historical config lacks qa_summary.spot_check.expected. Standalone MC pooling/source suites both pass. No newly observed regression.
- Clean PDF rebuilt (67 pages); five textual change blocks in the redline with clickable objection links.

## Deferred, not implemented

Four annotated items: 15.4 (Hamamatsu roster, ancillary Japan analysis); 15.6 (KRF nondeath exit/observation dates, affects risk sets and thus could affect values on impacted input); 16.12 (Japan2 log counts blanks after fillna, not actual vaccination grouping or Czech counts); 16.7 (legacy Czech2 monthly guide wording, not a missing limitation in the main paper).

Five other items already deferred: 15.2, 16.1, 16.2, 16.6, 19.1. Audit-only 16.C1 not an approved correction. Do not conflate these with the implemented items or claim independent LLM closure.

[Evidence](m215-verification/) · [Clean paper](../../../../work/kcor-review-candidates/m215/documentation/preprint/paper.pdf) · [Linked incremental redline](../../../../work/kcor-review-candidates/m215/documentation/preprint/KCOR-redline.pdf) · [Manifest](m215-manifest.json). 


[m216 follow-up](follow-up-m216.md) records the subsequent decisions on 15.4, 16.7 and 16.12.
