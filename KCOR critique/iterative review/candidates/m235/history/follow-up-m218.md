# m218 — Figure 1 uses the weekly KCOR workflow

2026-12-11. Parent edition [m217](follow-up-m217.md). The user approved replacing Figure 1 with the already documented Czech 2021-W24 S6 example for ages 60–69, dose 2 versus dose 0.

## 16.1 Historical enrollment cutoff

The old Figure 1 used the Czech2 monthly pipeline and classified July vaccine recipients using information through the end of July, while beginning follow-up at the start of July. The adjudicator's through-June cutoff moved the illustration's month-24 point from 0.894867 to 1.263231. That comparison was a point replay. The old example also used an endpoint range and curvature improvement to select the cohort. [Original finding and reconstruction](16/adjudication.md#161--a1-confirmed--high-for-the-selected-figure-1-comparison).

The replacement retains the three teaching panels. It shows observed weekly cumulative hazards, cumulative hazards after gamma-frailty inversion, and anchored KCOR with pointwise 95% intervals. The first two panels share a vertical scale. The existing S6 comparison determines the population, enrollment, anchor and endpoint. The replacement caption reports the fit diagnostics and cites S6. The historical monthly figure is preserved for information only in m217. The paper build now regenerates the weekly figure from its own inputs.

## Numerical verification

- Fixed enrollment 2021-W24, births 1955–1964, dose 2 versus dose 0, two-week skip, end-of-week 2021-W29 reference, follow-up through 2024-W16. The optional wave module is off.
- All 999 matched enrollment bootstrap endpoint draws and their fit statuses and residual flags agree with the existing S6 archive. The curve and all bootstrap draws equal 1 at the reference by construction.
- Endpoint anchored KCOR is 1.249322 with a pointwise 95% interval of [1.064843, 1.490976]. Neither observed cohort fit triggers the residual screen. A cohort triggers it in 944 of the 999 draws. S6 records the signed-gap diagnostic as unassessed.
- The estimator, input workbook, configuration, and supplement are inherited from m217. The changes are limited to producing and reporting the current Figure 1.

[Weekly figure](../../../../work/kcor-review-candidates/m218/documentation/preprint/figures/fig_kcor_weekly_intuition.png) · [Reproduction and verification](../../../../work/kcor-review-candidates/m218/analysis/figure1/) · [Clean PDF](../../../../work/kcor-review-candidates/m218/documentation/preprint/paper.pdf) · [Linked redline](../../../../work/kcor-review-candidates/m218/documentation/preprint/KCOR-redline.pdf) · [Manifest](m218-manifest.json).

**Disposition.** 16.1 implemented and verified locally. Independent review is pending. 15.2, 15.6 and 19.1 remain open in this batch.

See [m219](follow-up-m219.md) for 19.1 and the remaining open issues.
