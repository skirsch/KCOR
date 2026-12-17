# m216 review decisions and corrections

2026-12-11. The parent edition is [m215](follow-up-m215.md).

## 15.4 Hamamatsu roster

The user placed the standalone Hamamatsu population-construction issue outside the scope of the KCOR review. The original evidence remains available for a dedicated Japanese analysis review. The review protocol now excludes the converter and tells adjudicators to map the same finding back to 15.4. Reconsider it if a manuscript or reported result subsequently relies on this roster. [Original finding](15/adjudication.md) · [Review scope](../evidence-gated-review-protocol.md#scope-for-subsequent-kcor-reviews).

## 15.6 KRF observation dates

KRF is the KCOR Record Format, a CSV interchange format with one row per person. The optional CensorDate column records an individual observation end. The reviewer reproduced an overstated risk set after the KRF adapter dropped such a date in a synthetic fixture. The Czech workbook is outside the demonstrated adapter path. The converter-policy decision remains open. [KRF specification](../../../../documentation/specs/KRF/KRF1/KRF.md) · [Original finding](15/adjudication.md#r15-b4-recorded-individual-censoring-is-discarded).

## 16.12 Japan2 printed vaccination count

After date formatting, empty dose dates are empty strings. The previous summary counted them as present. The revised summary counts people with at least one nonblank formatted dose date. In the two-person review example the log now says 1 instead of 2. The exported CSV is identical in that case, in a case with an invalid date and multiple valid doses, and in a case with zero recorded doses. [Original finding](16/adjudication.md) · [Verification](m216-verification/verification.log).

## 16.7 Historical Czech2 monthly guide

The previous guide described the ratio as a change in recipients' probability of death and called a ratio near 1 a neutral effect. The revised guide describes the implemented ratio of slope-adjusted cumulative hazards and defines unity as similar adjusted cumulative hazards at the selected follow-up. The wording now uses the same descriptive interpretation in the confidence-interval and sensitivity sections. The guide's code uses the sum of monthly adjusted hazards and the reference cohort's sum as the divisor. [Updated guide](../../../../work/kcor-review-candidates/m216/data/Czech2/KCOR_MORTALITY_README.md) · [Original finding](16/adjudication.md).

The m215 [clean paper](../../../../work/kcor-review-candidates/m216/documentation/preprint/paper.pdf) and [linked redline](../../../../work/kcor-review-candidates/m216/documentation/preprint/KCOR-redline.pdf) carry forward byte for byte. The two corrections are ready for independent closure review. Six issues remain open in this batch (15.2, 15.6, 16.1, 16.2, 16.6 and 19.1). See the [file manifest](m216-manifest.json).

The [m217 scope decision](follow-up-m217.md) gives the current disposition of 16.1, 16.2 and 16.6.
