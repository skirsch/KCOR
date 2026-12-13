# m227 — Straightforward fixes from Round 30

2026-12-12. Parent [m226](follow-up-m226.md). The user approved the straightforward Round 30 corrections. [Round 30 findings](30/adjudication.md).

| ID | Before | Correction |
|---|---|---|
| [30.3](30/adjudication.md#303-the-death-ratio-worksheet-crosses-a-missing-source-week) | The auxiliary death-ratio worksheet could accumulate across a missing source week and publish a misleading ratio. | Check each arm on the enrollment calendar. Keep valid cumulative counts before the first gap, withhold the affected arm's cumulative counts and pair ratios thereafter, and check the anchor separately. Observed weekly counts remain visible. |
| [30.4](30/adjudication.md#304-named-cli-analysis-modes-can-produce-a-mislabeled-ordinary-workbook) | The named sensitivity and negative-control arguments could merely change the header on an ordinary analysis. | Dispatch by the documented names, check for conflicting switches before processing, and label the run from the resolved mode. Preserve the established specialist workbook names. |
| [30.5](30/adjudication.md#305-czech-quiet-window-prespecification-has-unestablished-provenance), recurrence of 7.6 | The empirical Czech reporting and settings implied stronger prespecification than the configuration history establishes. | Describe the fixed replay dates and the documented earlier rationale. State that the Czech intervals are conditional on those dates. Retain prespecification as a recommendation. |

## Verification

All 12 selected regression tests passed. The paired workbook fixture checks complete histories, a missing week in one or both arms, a missing anchor, and preservation of the prefix. CLI replays verify the specialist output sheets and rejection of explicit conflicts. See the [replay scripts and logs](../../../../work/kcor-m227-revision/). The revised paper describes the design provenance. No full Czech fit was rerun.

[Clean paper](../../../../work/kcor-review-candidates/m227/documentation/preprint/paper.pdf) · [Linked redline](../../../../work/kcor-review-candidates/m227/documentation/preprint/KCOR-redline.pdf) · [Manifest](m227-manifest.json).

## Open for discussion

- [30.1](30/adjudication.md#301-japan2-pools-municipal-follow-up-without-establishing-a-common-mortality-endpoint) — Establish municipal follow-up evidence and decide the common supported endpoint for Japan2.
- [30.2](30/adjudication.md#302-failed-gamma-integrals-can-yield-a-successful-higher-loss-nonlinear-fit) — Decide how to recover or qualify incomplete nonlinear profiles.

[m228](follow-up-m228.md) implements 30.1 and 30.2.
