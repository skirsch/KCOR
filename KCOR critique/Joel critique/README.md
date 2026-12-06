# Joel’s KCOR critique and the m206 replay

Joel tested KCOR v7.6 at `13fea2f962ef7da41b299e45a5c0c58c472f0c31`. The replay uses the [pinned AskRigor dossier](https://github.com/u-dont-existDOTcom/AskRigor/tree/d78c612c91679d19aade1923558ba100aca1694d/docs/research/kcor) and the [m206 candidate](<../iterative review/candidates/m206/README.md>). It matched the original death totals of all 240 four-week null datasets and the archived hashes of 38 observational fixtures. The m206 workbook interval resamples people within each cohort and fully refits on 999 draws.

| Reference and analysis set | v7.6 intervals containing 1 | m206 intervals containing 1 |
|---|---:|---:|
| Four weeks, runs accepted by v7.6 | 27/208 | 203/208 |
| Four weeks, all generated runs | 29/240 | 233/240 |
| Seven weeks, runs accepted by v7.6 | 12/105 | 101/105 |
| Seven weeks, all generated runs | 12/120 | 113/120 |

For the accepted four-week runs, mean interval width grew from about 0.024 to 0.312. The nominal 95% intervals covered the null 97.6% of the time on that subset [exact 95% interval for coverage: 94.5%–99.2%]. These are results for the specified simulations and two implementations.

## Disposition of the ten objections

| ID | Objection | Result with m206 or current documentation |
|---|---|---|
| J1 | v7.6’s analytical intervals often excluded 1 in identical-mortality simulations. | **Addressed for Joel’s designs.** The full-refit bootstrap increased four-week coverage from 27/208 to 203/208 on the accepted datasets. With the seven-week reference it increased from 12/105 to 101/105. |
| J2 | The April 2026 study repeatedly resampled four fixed original datasets and used a fitted reference as its target. | **Addressed in current validation.** The historical audit confirms Joel’s account. Current §S8 evaluates 100 independently generated populations against the known null of 1, which 96 intervals covered. |
| J3 | A disappearing health advantage can produce anchored KCOR above 1 with zero intervention effect. | **Documented limitation.** m206 gave 1.739 [1.314, 3.032] against the exact descriptive target of 1.741. §4.1 explains why interpreting that change causally requires separate evidence. |
| J4 | A persistent effect already present at the reference can cancel when anchoring. | **Covered by the definition in §5.2.** A simulated 1.40 multiplier yielded unanchored 1.397 [1.048, 1.847] and anchored 0.999 [0.781, 1.254]. The unanchored estimate retains the level difference. |
| J5 | Adding a second quiet window caused old-fit failures, and a non-gamma frailty distribution can bias results. | **Gamma-control failure addressed in the replay.** The unequal-gamma two-window estimate moved from 1.701 to 1.000. The one-window mixed-frailty test gave 1.094 [0.846, 1.410] with a clear residual screen, illustrating the paper’s documented model dependence. |
| J6 | Effects that start or end during follow-up can be estimated inaccurately. | **Documented fitting-window limitation.** m206 recovered the delayed-benefit target of 0.741 using the unaffected fitting window. Adding a window during the effect gave 1.082 [1.022, 1.152]. §5.2 explains how fitting can absorb a mortality change and how a diagnostic can miss it. |
| J7 | The ordinary death-risk ratio and covariate-adjusted Cox provide comparisons. | **Comparison clarified.** The direct risk ratio covered the shared null in 197/208, versus 203/208 for m206. The paper’s Cox example explicitly uses a cohort-only Cox fit and tests KCOR inversion with known frailty. Joel’s detailed Cox comparator files were outside the supplied archive. |
| J8 | Older bootstrap refits often triggered zero-frailty fallback. | **Old fallback addressed in Joel’s replay.** All 479,520 m206 arm fits returned OK. The separate residual screen still flagged 93.8% of draws, with the fitted frailty retained. |
| J9 | The clean gamma example gave widely different fitted rates and variances in the two arms. | **Sampling uncertainty reflected in this example.** m206 recovered both parameters from exact expected counts. With sampled deaths, the fitted variances were 0.605 and 2.415, and the intervals for both rates and variances included their true values. |
| J10 | Joel’s simulations may differ from the Czech cohorts in the information available to estimate frailty. | **Scope covered in the paper.** §5.3 explains that precision depends on death counts and quiet windows. The Czech 1950–1959 dose-2 group had 272 opening deaths despite nearly 494,000 people. The matched coverage results apply to Joel’s study designs. |

[Null coverage and widths](<m206 results/null-summary.csv>) · [Replicate-level null results](<m206 results/null-replicates.csv>) · [April validation audit](<m206 results/april-validation-audit.csv>) · [One-window stress tests](<m206 results/one_window-results.csv>) · [Two-window stress tests](<m206 results/two_windows-results.csv>) · [Matched workbook checks](<m206 results/workbook-checks.txt>) · [Worked gamma example with both parameter intervals](<m206 results/shared-case-gamma-001.md>) · [Inputs, configuration and package provenance](<m206 results/provenance.json>)
