# Round 22 follow-up in m186

The frozen review was conducted on m185. The working candidate is `work/kcor-review-candidates/m186`. The [review findings](round22-convergence.md) retain the original evidence.

| Issue | Disposition |
|---|---|
| [22.1, late Czech mortality cutoff](../../../objections/22.1/README.md) | For two Czech enrollments, progressively trimming the data from 2024-W41 to W14 gave identical fitted baseline rates, frailty variances and January 2023 KCOR points. Removing the full final quiet window changed the two anchored ratios by −0.0014 and +0.0015. The last complete mortality week remains unverified. |
| [22.2, S6 anchoring](../../../objections/22.2/README.md) | Added a worked example beside the S6 table. At ages 60–69 the normalized dose-2/dose-0 ratio rose from approximately 0.299 to 0.388, giving anchored KCOR 1.295 [95% CI 1.086–1.577] using unrounded values. |
| 22.3, gap diagnostic | Proposed computing the change in discrepancy between the start and end of each actual gap and obtaining its interval from paired bootstrap differences. The example in the review tests whether a preceding quiet-window error can be falsely assigned to the gap. |
| [22.4, lost fit warnings](../../../objections/22.4/README.md) | Corrected both workbook reporting paths. |
| [22.5, Gompertz sensitivity](../../../objections/22.5/README.md) | Added the observed all-ages sensitivity to the Czech worked example. |
| 22.6, positive control | Table 9 reports the direction of the response to a cohort-level intervention. Accuracy of the effect size for a known individual-level intervention is a different validation question. The review demonstrates no numerical error in Table 9. |

The [source patch](m185-m186.patch) applies to a copy of the reviewed m185 tree. It includes the reporting code, regression, supplement and clean typesetting source. The [cumulative redline source patch](m185-m186-redline.patch) applies to a copy of the m185 redline source. The [clean paper](../../KCOR-clean.pdf) and [linked redline](../../KCOR-redline.pdf) include the S6 edit.

### Verification

The numeric-sheet and batched workbooks carried the same estimates and arm qualifications. The original and four finite resamples were all flagged. Both the percentile and basic intervals carried their audit-only labels. The reviewers’ sensitivity example yielded 1.00689271 with both arms marked `NOT_IDENTIFIED` in the companion data. After reopening the spreadsheet, the grid cell contained the same number and its visible fit warning.

The existing sensitivity regression had also expected an obsolete label for a supplied all-ages total missing its last week while its component counts were complete. A direct m185 run already returned `invalid_aggregate_counts` and an unavailable estimate. The m186 regression now checks that observed status.

Both source patches replayed against copies of m185. The two S6 sentences appear on clean PDF page 73 and redline page 77. Their 22.2 and 22.5 links open the corresponding objection entries on redline page 85.

The focused workbook regression, the existing Monte Carlo diagnostic/calendar regression, and the sensitivity-to-ordinary comparison all passed. The sensitivity comparison covered both `identified_only` and `forced_alpha` at three reference lengths.
