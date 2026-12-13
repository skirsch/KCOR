# m209 — approved corrections from rounds 10–14

**Date:** 2026-12-10. **Parent edition:** m208, preserved unchanged. **Scope:** the 19 straightforward corrections approved after the [five-round review](five-round-m208.md). These are implementation/reporting corrections and faithful descriptions of existing experiments, not a redesign of the early-calibrated fitter, anchor, wave model, or bootstrap estimand. Independent post-correction LLM review has not yet been performed.

## Change register

| Objection | Before (m208) | After (m209) and why | Files / verification |
|---|---|---|---|
| [10.1](10/adjudication.md) | Historical multiwave simulation described as matching the current exact weekly law. | Identify its opening-week hazard approximation and matching inverse; distinguish the exact-model checks. | Paper and SI; rebuild. |
| [10.2](10/adjudication.md) | Wave weeks described as excluded from normalization. | Excluded from quiet fitting only; included in full accumulation and inversion. | Paper Assumption 3; rebuild. |
| [10.3](10/adjudication.md) | Marginal-hazard contamination stress case grouped with genuine model nulls. | Separate it as a stress case; cite its known-parameter median of 0.989954. | Paper, Table 10; rebuild. |
| [10.4](10/adjudication.md) | Five-year Czech birth-band starts labeled as exact source years. | Export source band width and display actual covered ranges; unknown width is labeled as source birth-year labels. Membership unchanged. | KCOR_CMR.py, KCOR.py, Makefile, MC reader/producer tests; actual Czech sample replay. |
| [10.5](10/adjudication.md) | Empirical contamination divisor described imprecisely. | State unweighted median of 240 dose-0 cell hazards for births 1940–1964, weeks 26–29; divisor remains 0.000456. | Paper and SI; rebuild. |
| [10.6](10/adjudication.md) | S5 described as demonstrating frailty-variance sensitivity. | Point to S4 for anchored KCOR sensitivity. | Paper/SI; rebuild. |
| [10.7](10/adjudication.md) | Unqualified linear runtime and unsupported memory versus CPU claim. | Per-cohort accumulation and inversion are linear; pooled reporting may be quadratic. | Paper; rebuild. |
| [11.1](11/adjudication.md) | Blank death count in overlapping source layout could silently become zero. | Validate individual source counts before aggregation; retain invalid-risk-history / NOT_IDENTIFIED status instead of producing a number. | fixed_cohort_history.py, KCOR.py; original workbook reproduction. |
| [11.2](11/adjudication.md) | February 29 enrollment could fall back to final available week for the one-year report. | Add one calendar year and use the existing nearest-Monday convention. | KCOR.py; original leap-day reproduction. |
| [11.3](11/adjudication.md) | Historical S7 late Gaussian bump described as entirely outside fitting weeks. | Describe the nonzero tail (multiplier 1.00222 at week 140). | SI; rebuild. |
| [11.4](11/adjudication.md) | Aggregate-only input claim conflicted with use of public individual records. | Explicitly distinguish individual-record cohort construction and eligibility audit from aggregate weekly fitting and output. Remove the ethics-exemption inference based on the incorrect aggregate-only premise; actual ethics determination remains for the authors to document if applicable. | Paper/SI; rebuild. |
| [12.1](12/adjudication.md) | Week-start dates could be read as the actual endpoint days. | Explicitly identify the week-ending convention in the alpha example and Table 8; no numeric change. | Paper/SI; rebuild. |
| [12.3](12/adjudication.md) | Opening event-free weeks could be omitted by the ordinary converter. | Construct the calendar from the actual enrollment, retaining zero-event weeks; reject unavailable required calendar history. | KCOR_CMR.py; sparse-cohort regression. |
| [12.4](12/adjudication.md) | Prior cumulative deaths carried across group boundaries or from before enrollment into the export. | Calculate opening cumulative deaths within each component, reset at enrollment and accumulate post-enrollment deaths for inclusive totals. | KCOR_CMR.py; separate all-seven-sheet corrected Czech export and audit. |
| [12.5](12/adjudication.md) | Numerical tolerance allowed one-person unexplained exits from very large integer death-only cohorts. | Exact integer equality for death-only risk histories; leave fractional tolerance and explicit exit-supported paths intact. | fixed_cohort_history.py, bootstrap_reporting.py; regression. |
| [13.1](13/adjudication.md) | Missing redundant ISO week labels or differing ancillary PT could suppress bootstrap draws without changing points. | Use calendar date and the same required count fields as the point path; canonicalize ISO and ignore unused PT. | bootstrap_reporting.py; matched workbook replay. |
| [13.4](13/adjudication.md) | Tail mixture described using incorrect mixture weights. | Describe equal tail sampling followed by rescaling to mean one. | SI; rebuild. |
| [14.1](14/adjudication.md) | Proportional optional-wave diagnostic could report no_gaps when an actual unmarked gap existed next to a wave. | Map assessed offsets to the actual unmarked segments, distinguish unassessed from absent gaps. No fitted coefficients changed by the warning fix. | kcor_survivor.py; wave-gap regression. |
| [14.2](14/adjudication.md) | A malformed excluded source birth year could suppress an otherwise valid included age band sharing a displayed bucket. | Restrict invalid-key propagation to selected source years; preserve inclusive-total checks. | KCOR.py; excluded-source regression. |

## Verification

[Preserved replay logs and audit](m209-verification/).

- Full pytest: **60 passed, 1 failed** (three warnings). The sole failure, unchanged from the parent edition, is the legacy CFR YAML spot-check `test/CFR_old/test_qa_spot_check.py::test_czech_yaml_spot_expected_keys`, missing `qa_summary.spot_check.expected`. All new regression cases passed. [Full log](m209-verification/full-pytest.log).
- 11.1 reproduced: actual counts give KCOR 1.000000, explicit zero gives 0.927808, missing count now yields no numerical KCOR and a NOT_IDENTIFIED flag. These are point-only regression fixtures.
- 11.2 reproduced: nominal 2017-02-27 reporting week now gives KCOR 1.000000 rather than the incorrectly selected 2017-09-04 value 1.529329. Point-only date regression.
- 13.1 reproduced: redundant ISO present, calendar date only, and differing ancillary PT all yield the same KCOR 1.003326 [0.849748, 1.264642] on the same three bootstrap draws. This intentionally tiny draw count tests plumbing, not interval calibration.
- 10.4 actual Czech sample: 451 eligible opening-risk people in the source 1960–1964 band; the MC summary now explicitly labels that band and the pooled 1930–1964 source coverage. Membership unchanged.
- 12.4: all seven enrollment sheets (2,716,070 rows) corrected in a separate workbook. Changed 15,493 prior-death cells, including 5,005 nonzero opening cells; zero risk-recurrence mismatches. Independent XML comparison confirmed every other cell unchanged. Original workbook preserved. [Repair script and audit](../../../../work/kcor-review-candidates/m209/analysis/converter_accounting/) · [Corrected workbook](../../../../work/kcor-m209-revision/KCOR_CMR-corrected.xlsx).
- Clean 66-page PDF and a six-page increment redline rebuilt and visually checked. Redline includes 19 links to the objections and change register.
- No primary empirical point or interval replacement is claimed: the early-calibrated fitting objective, anchor, and original Alive/Dead inputs were not changed by this batch.

## Remaining decisions

The four findings not approved for this batch remain open: **12.2** alpha-example conditional bootstrap, **13.2** historical simulation elapsed-time rebasing, **13.3** historical tail-sampling random streams, **13.5** optional nonlinear-wave optimization. Earlier **6.1** quantitative stabilization-skip sensitivity remains deferred separately. No finding is declared independently closed until reviewed on the corrected edition.

## Checkpoints and PR

[Parent m208](../../../../work/kcor-review-candidates/m208/) · [m209 sources](../../../../work/kcor-review-candidates/m209/) · [Clean PDF](../../../../work/kcor-review-candidates/m209/documentation/preprint/paper.pdf) · [Linked incremental redline](../../../../work/kcor-review-candidates/m209/documentation/preprint/KCOR-redline.pdf) · [File hashes and change manifest](m209-manifest.json).

Draft PR #6 remains at m206 (`9218a2b5`); m207–m209 are local candidate follow-ups for the next PR refresh. This record documents the approvals, implementation and checks without rewriting the original review.

**Subsequent checkpoint:** [m210](follow-up-m210.md) implemented 12.2 on 2026-12-10. The record above retains the status as of m209.
