# Round 5 of the analyst-supplied wave-exponent edition

One fresh GPT-6.2 Astra reviewer at xhigh reasoning effort received the frozen m198 scientific edition. Earlier reports, conversations, redlines and change lists were withheld.

> Examine KCOR closely. What, if anything, is wrong that matters to the validity of the method or its results, and how would you fix it? Distinguish substantive flaws from minor corrections, and do not propose unnecessary redesigns.

[Frozen input inventory](input-manifest.json) · [Original blind review](blind-current.md)

| ID | Problem | Proposed fix and relation to earlier work |
|---|---|---|
| 5.1 | At α = 1, marking all four early anchors makes the diagnostic fit exit before it can use later quiet data. In the reviewer's synthetic example this left a later unmarked gap with a signed deficit of −0.037215 unassessed. | Initialize from available unmarked quiet weeks when no early anchors remain. This extends 4.2 to a case where the diagnostic fit loses every early anchor. |
| 5.2 | Sections 4.1 and 2.6.2 overstate what can be inferred about residual differences after adjustment. The existing non-gamma null simulation gives 1.323 for a true anchored contrast of 1. | Describe cohort differences as persisting after adjustment by the fitted model. Describe patterned residuals as discrepancies with the working model. This follows 2.1 and the earlier frailty counterexample. |
| 5.3 | Section 2.3 says the exact weekly negative-log-survival transform is used throughout. The known-variance Cox illustration uses event-time Nelson–Aalen increments. | Name the exception in §2.3. |

The reviewer recalculated the Czech conditional intervals and paired change from all 999 stored draws. They did not rerun the full registry bootstrap. The Table 9 scope and Table 7 caption suggestions are preserved in the original report. No other Round 4 finding recurred.

## Corrections in m199

- **5.1.** For the auxiliary proportional diagnostic, eligible quiet weeks provide the initial rate when the marked wave covers all early anchors. The regression recovers the expected signed deficit at week 50 and checks that marked weeks remain outside the fit. All four wave diagnostic regression checks passed. [Regression checks](../../../candidates/m200/overlay/test/test_round3_wave_diagnostics.py)
- **5.2.** Sections 2.6.2 and 4.1 now describe residuals and contrasts in relation to the fitted model. Sections 3.3.1 and S9 identify the cited two-point simulation as deliberately extreme. Section 3.3.1 quantifies the high-risk subgroup and its share of initial hazard.
- **5.3.** Section 2.3 identifies the event-time Nelson–Aalen exception for the Cox illustration. The Table 7 caption identifies the generating variances used in that illustration.
