# m228 — Round 30 mortality coverage and incomplete wave profiles

2026-12-12. Parent [m227](follow-up-m227.md). This checkpoint implements the two remaining approved Round 30 findings.

| ID | Before | Correction and reason |
|---|---|---|
| [30.1](30/adjudication.md#301-japan2-pools-municipal-follow-up-without-establishing-a-common-mortality-endpoint) | The pooled Japan2 calendar could extend when a different municipality recorded a later dose or death. Earlier municipalities could acquire unsupported zero-death weeks. | The supported Japan2 route requires an inclusive mortality coverage date and evidence for every selected extract, keyed by exact filename in `mortalityCoverage`. Its earliest date bounds the output at the last complete ISO week. The cutoff travels through KRF, adapted records and the count workbook. Ordinary and sensitivity analysis reject old Japan2 count workbooks without coverage provenance. An unsupported reporting endpoint is unavailable. |
| [30.2](30/adjudication.md#302-failed-gamma-integrals-can-yield-a-successful-higher-loss-nonlinear-fit) | Underflowed lower-tail gamma nodes could mask a better variance candidate. Numerical failures silently received infinite objective values and a remaining candidate could report success. | A lower-tail integral in a regular coordinate retries problematic gamma calculations. It checks integration error in log-survival units. If a failed candidate could beat the best finite loss, mark the fit `incomplete_profile` and qualify its workbook result. The supplied exponent policy is retained. |

## Japan scope

Standalone historical Japanese analyses remain for information only. The actively supported Japan2 route combines municipal source extracts, including Hamamatsu. Existing bundled outputs remain historical. The bundled active configuration contains no verified municipal cutoff dates. It stops before conversion until those dates and evidence are supplied. A standalone export date or the final observed event is never used as a substitute. [Japan2 input instructions](../../../../work/kcor-review-candidates/m228/data/japan2/README.md).

## Verification

- The two-municipality replay holds the pooled count calendar at 2024-W26 when the other municipality's last death moves from June to December. A later administrative sidecar cannot extend it. Missing source coverage leaves an existing KRF intact. The test also verifies the unsupported endpoint message and rejection of an older input by the ordinary and sensitivity entry points. [Coverage replay](../../../../work/kcor-m228-revision/coverage-results.json)
- In the integer profile replay, fitted frailty variance is 79.98862 and the independent result is 79.98862. The fitted single-cohort exposure is 0.063469 against generating exposure 0.063475. An injected unresolved region returns `incomplete_profile`. These are fixture results for supplied exponent 0.01. [Profile replay](../../../../work/kcor-m228-revision/profile.json)
- No complete municipal cutoff data were supplied, and no Czech estimates were rerun. The clean manuscript and linked redline are inherited from m227.

[Checkpoint manifest](m228-manifest.json) · [Verification scripts and logs](../../../../work/kcor-m228-revision/).

