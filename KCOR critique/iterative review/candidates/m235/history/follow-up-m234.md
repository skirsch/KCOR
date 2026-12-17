# m234 fixes for the findings from Rounds 70–75

December 13, 2026. Parent [m233](follow-up-m233.md). This checkpoint addresses the 12 distinct issues in the 19 confirmed findings discussed from Rounds 70–75. The remaining Sol reviews use the frozen m233 snapshot.

| Finding | Correction |
|---|---|
| [70.1](70/adjudication.md), [72.1](72/adjudication.md), [75.2](75/adjudication.md) | Track every incomplete source week. Mask dependent weekly counts and rates at those dates, including missing Table 8 source-row multiplicity, and stop cumulative outputs at the first break. Keep verified exhaustion and complete later weekly observations. |
| [70.2](70/adjudication.md), [74.2](74/adjudication.md), [75.1](75/adjudication.md) | Apply the death-only or explicit allowable-exit rule to auxiliary history accounting. Carry the first invalid opening and its reason into the death-ratio export while retaining supported weekly observations and prefixes. |
| [70.3](70/adjudication.md), [75.4](75/adjudication.md) | Compare the union of categories in comparable detailed sex and DCCI partitions. Evaluate absent structural categories as zeros and retain the existing treatment for pooled strata. |
| [70.4](70/adjudication.md) | Reconstruct all-cause person histories when cause-specific death counts are unavailable. Complete valid cause counts retain the existing split-event sampling. |
| [71.1](71/adjudication.md), [71.2](71/adjudication.md) | Evaluate saturated nonlinear-wave survival directly and use centered gamma integration for positive variance below one, with transition points, explicit error checks and tail bounds. |
| [71.3](71/adjudication.md), [74.3](74/adjudication.md) | Evaluate the opening rate and conditional hazards in log space when intermediates overflow. Flag an unevaluable variance ceiling or a selected opening rate outside the numeric range. |
| [71.4](71/adjudication.md) | Exclude rejected aggregate histories when deriving the supported weekly horizon, in both ordinary point estimation and resampling. Keep valid totals and genuine truncation checks. |
| [73.1](73/adjudication.md), [73.2](73/adjudication.md) | Preserve the recorded birth year for enrollment eligibility before using a five-year reporting band. Reject invalid nonblank death dates at the KRF adapter. |
| [73.3](73/adjudication.md), [75.3](75/adjudication.md) | Relabel Figure 8 from “Combined: reversal frequency” to “Combined fraction of endpoints above 1”. The archived data and plotted values are unchanged. |
| [74.1](74/adjudication.md) | Exclude a verified empty enrollment arm from the set of age comparisons used for pooling. Keep the existing failure checks for supported arms whose risk sets later exhaust. |

## Verification

- All 32 selected repository regression tests passed.
- The auxiliary workbook replay withheld incomplete weekly values and policy-invalid cumulative results while preserving valid prefixes and allowable exits. The separate component check located both missing dates in disjoint and Table 8 layouts. [Workbook readback](<../../../../work/kcor-m234-revision/70/auxiliary.json>)
- In the missing-cause replay all seven all-cause draws were valid. Detailed Table 8 feasibility gave the same result with recorded or omitted structural zeros. [All-cause replay](<../../../../work/kcor-m234-revision/70/causes.json>) | [Overlap replay](<../../../../work/kcor-m234-revision/70/overlap.json>)
- The on-grid and off-grid rejected totals left earlier disjoint estimates and intervals intact. The separate genuinely truncated history still failed validation. The generic KRF controls excluded the future-born record and rejected the impossible date. [Horizon replay](<../../../../work/kcor-m234-revision/71/horizon.json>) | [KRF replay](<../../../../work/kcor-m234-revision/73/krf-cases.json>)
- Both extreme wave stress cases agreed with independent gamma-tail integration. The proportional fixtures recovered variance 500 in the direct tests, with both integer workbook cases reported at the variance limit. The verified empty-arm case recovered the same pool as its omitted-arm control. [Numerical replay](<../../../../work/kcor-m234-revision/check_numerics.py>) | [Workbook replay](<../../../../work/kcor-m234-revision/74/replay-result.json>)
- A pixel comparison confined the Figure 8 change to the corrected title. The clean PDF embeds the updated figure on page 29.
- All 21 S6 Czech age-by-skip point estimates matched the published replay at machine precision. This checkpoint used targeted interval regressions. [S6 point comparison](<../../../../work/kcor-m234-revision/s6-points.csv>)

## Deliverables

- [Clean paper](<../../../../work/kcor-review-candidates/m234/documentation/preprint/paper.pdf>)
- [Figure 8 redline with links to objections](<../../../../work/kcor-review-candidates/m234/documentation/preprint/KCOR-redline.pdf>)
- [Checkpoint manifest](m234-manifest.json)
