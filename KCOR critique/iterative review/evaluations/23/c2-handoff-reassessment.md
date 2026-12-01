# Scientific review of the updated KCOR edition

**I would retain KCOR as a retrospective, model-conditional comparison of fixed cohorts.** Its gamma-frailty inversion is correct, and the current fitter recovered known answers in the tests I ran. The most important corrections concern the Czech application: define eligibility using information available at enrollment, and establish how far death ascertainment is complete. The choice of reference week and the use of later deaths to calibrate earlier estimates also materially affect what the reported ratios mean. The Czech results do not establish how much mortality vaccination caused or prevented. [Manuscript §§1.6, 2.1–2.6][paper]

The revision makes two genuine improvements. Both new numerical examples in S6 reproduce, and the workbook now preserves fit warnings in two reporting paths that could lose them. I verified all six updated files against the supplied SHA-256 inventory and checked the new text in the combined PDF. The diff changes reporting and tests, while retaining the cohort eligibility rule, fitting objective, calibration windows, and archived study draws. [Revision diff][diff] · [Updated supplement, S6.1.2][s6notes] · [Workbook regression test][reporttest]

## 1. The inversion works. Attribution of the fitted curvature remains conditional.

In a closed cohort with complete death counts, summing \(-\log(1-D_w/N_w)\) over accumulating weeks gives \(H=-\log S\), measured from the post-skip origin. Under mean-one multiplicative gamma frailty with variance \(\theta\), the reference cumulative hazard is therefore
\[
G_\theta(t)=\frac{\exp\{\theta H(t)\}-1}{\theta},
\qquad G_0(t)=H(t).
\]
The implementation uses this identity. I ran the 24-case exact low-rate recovery test. In a separate noiseless test, I fitted two cohorts on 40 quiet weeks, then applied individual-hazard multipliers of 0.8 or 1.2 to one cohort for 60 weeks. The true anchored endpoints were 0.87610 and 1.12390. The current fitter recovered both to numerical precision. [Inversion][core] · [Solver recovery test][solver]

**The earlier identification finding stands.** For every chosen \(\theta\geq0\), the equation constructs a baseline that reproduces the same observed survival. The paper’s narrower proposition is valid: under proportional survivor history and a known Gompertz slope \(\gamma\), the exact instantaneous hazard satisfies \(h'=\gamma h-\theta h^2\). The observable hazard then identifies \(\theta\) *within that model*. The choice of baseline law does the identifying work. Also, \(Z=1\) denotes the mean at the post-skip origin within each cohort. The two reference hazards can incorporate different underlying health levels. [Manuscript §§2.4.1–2.4.4][ident]

I repeated the earlier counterexample. With \(G(t)=0.002(\exp(\gamma t)-1)/\gamma\) and \(\gamma=0.085/52\), the observed curves \(\log(1+4G)/4\) and \(G\) yield fitted variances of 4 and effectively zero, and normalized curves agreeing within \(3\times10^{-16}\). Homogeneous cohorts with individual hazards \(G'/(1+4G)\) and \(G'\) produce exactly the same weekly observations. Under that explanation the week-100 cumulative ratio is **0.720**, or **0.731** relative to week four. KCOR gives **1.000**. Even a perfect quiet-window fit cannot decide between those explanations. [Fitter][fitter] · [Supplement, S2][supp]

**Fix.** Keep the identification proposition and inversion. Use the manuscript’s wording “depletion-consistent effective frailty parameter” consistently, including in the S6 table note that currently says the fit quantifies unobserved heterogeneity. Show observed survival or cumulative hazard beside the fitted contrast. Stronger attribution requires independent support for the baseline law. Predictions on weeks withheld from fitting can expose failures that an in-sample curve comparison misses. [Manuscript §2.4.4][ident] · [S6 table notes][s6notes]

## 2. Future product history changes who enters the Czech cohorts

The converter drops a person with a disallowed product among the first four recorded doses **before** it forms the enrollment cohorts. A person who survives to receive such a product later can be removed retrospectively, while a person who dies before receiving it can remain. Freezing dose at enrollment preserves that selection. S6 discloses the rule. The archived age-shift controls and Table 8 predate it. [Product filter][filter] · [Enrollment logic][enrol] · [Supplement, S6.1.1][eligtext]

I rebuilt the ISO-week 2021-24 cohorts from the supplied compressed registry. Of 10,779,090 otherwise eligible people, **363,033** were excluded solely for a disallowed product in the enrollment week or later. **354,604** of them had no earlier recorded dose among the first four. I reproduced all seven published S6 anchored points, then repeated the fits using product history strictly before enrollment Monday, with the same frozen dose groups, post-skip origin, windows, and April 2024 endpoint. [Registry eligibility audit][elig] · [S6 fitting specification][s6fit]

| Age in 2024 | Observed endpoint ratio | Normalized reference ratio | Normalized endpoint ratio | Published anchored KCOR | Anchored KCOR with eligibility fixed at enrollment |
|---|---:|---:|---:|---:|---:|
| 40–49 | 0.783 | 0.508 | 0.766 | 1.5075 | 1.4869 |
| 50–59 | 0.640 | 0.424 | 0.520 | 1.2276 | 1.2066 |
| 60–69 | 0.509 | 0.299 | 0.388 | 1.2950 | 1.2785 |
| 70–79 | 0.469 | 0.258 | 0.336 | 1.3013 | 1.2789 |
| 80–89 | 0.545 | 0.345 | 0.415 | 1.2042 | 1.1798 |
| 90–99 | 0.667 | 0.538 | 0.545 | 1.0122 | 0.9971 |
| All eligible ages | 3.690 | 2.349 | 2.667 | 1.1356 | 1.1181 |

All ratios are dose 2 divided by dose 0 **at enrollment**. The first four numerical columns use published full-history eligibility. The switch in eligibility also moved the ages 40–49 dose-0 fitted variance from **63.87 to 37.75**. Thus the population definition matters, especially for the inferred frailty. It accounts for part of the all-ages departure from one. The last two columns are paired point sensitivities. I did not calculate confidence intervals for their differences. [Published S6 estimates and matched draws][s6results]

**Fix.** Use enrollment-time eligibility for results presented as comparisons of populations defined at entry. Rebuild the risk sets and bootstrap those populations. Retain the full-history population as a labeled sensitivity, and use “dose at enrollment” in captions. Later vaccination remains possible in either analysis. [Converter][enrol] · [S6 eligibility description][eligtext]

## 3. Terminal mortality follow-up lacks a demonstrated completeness date

The converter takes the latest recorded date to set the calendar’s end. I summed the disjoint pseudo-doses within the inclusive all-status group in the archived age-shift workbook. Deaths fell from **1,496 among 2,243,928 at risk** in 2024-25, to **209 among 2,227,515** in 2024-40, to **35 among 2,227,306** in 2024-41. The independent registry reconstruction showed the same pattern. In the product-restricted 2021-24 dose-0 cohort, weekly deaths fell from **581 to 19** between weeks 25 and 41, while the opening risk set remained above 5.73 million. [Calendar construction][calendar] · [Age-shift input workbook][t8input]

This is strong evidence against assuming complete follow-up through October 7. The counts establish neither the mechanism nor the exact last complete week. A cumulative curve can look stable when little new mortality enters either side. The 2022-26 all-ages dose-2 curve was 0.9970 on June 17, 0.9992 on July 29, and 1.0009 on October 7. This finding applies directly to the October figures. The demonstrated late collapse occurs after the April S6 table and after the last quiet week used for the December 2022 Table 8 points. [Archived trajectory][curve] · [Supplement, S5.6 and S6.1.3][supp]

**Fix.** Establish a common death-complete cutoff for this release. Until it is documented, truncate the affected curves or mark the terminal weeks provisional and show an earlier endpoint. Bootstrapping recorded histories cannot recover missing deaths. [Follow-up specification][supp]

## 4. The reference, calibration dates, and gap assumption each change interpretation

**Reference week — partly addressed.** Anchored KCOR is \(R(t)/R(t_0)\). A normalized ratio that stays at two throughout follow-up gives an anchored curve at one. The new ages 60–69 example communicates this well. I obtained **0.299287** at reference and **0.387589** at the endpoint. Their quotient is **1.295043**, with the published pointwise interval **[1.086, 1.577]**. The normalized ratio rose 29.5% from its early value while remaining below one. I also reproduced the new all-ages sensitivity: annual Gompertz slopes of 0.065, 0.085, and 0.105 gave **1.16909, 1.13555, and 1.12740**. All three are informative point sensitivities under the assumed family. Both all-ages dose groups triggered the residual screen at all three slopes. Report the reference ratio, endpoint ratio, and anchored result together for the principal comparisons. [Updated S6 notes][s6notes] · [S6 matched draws][s6draws]

**Choice of weeks — still consequential.** I recalculated the ranges in all 1,323 Czech sensitivity cells. **15 of 27** comparisons had point estimates on both sides of one. For the three displayed 2021-24 comparisons, shifting the quiet-window start at a fixed reference changed KCOR by at most **0.011**. Changing the reference length at a fixed quiet window changed it by up to **0.147**. The reference choice had the larger effect in that illustration. [Sensitivity cells][grid] · [Supplement, S4.4][supp]

**Later calibration — unchanged.** I reproduced all six primary Table 8 points and the first matched draw for each enrollment. I then held counts, weights, reference, and reporting week fixed and allowed only calibration weeks through December 26, 2022. For the 2022-06 enrollment, the 2/0 point moved from **1.0164 to 0.9350**, and 2/1 from **1.0094 to 0.9225**. Four designated quiet weeks were available by the endpoint, with 26 more afterward, through the week beginning April 1, 2024. The early fitting anchors also overlapped the marked epidemic wave in this module-off fit. A retrospective calibration is legitimate, and the as-of fit has limited information. Label the last calibration date beside the endpoint and provide an as-of fit when interpreting an earlier date. For validation, use outcome-independent windows. The Czech YAML itself records the historical preference for a period showing the “least vaccine harm” and acknowledges that the selection chronology is unknown. [Table 8 replay][t8fit] · [Czech configuration][yaml]

**Protective gaps — unchanged and already diagnosed.** The proportional fit constrains incremental excess exposure across a gap to be nonnegative. Protection can violate that assumption even with gamma frailty. In Table 9 the treated benefit arm had a signed first-pass offset of **−0.02274 [−0.04223, −0.00686]**. The manuscript correctly retains it for audit. In primary Table 8, 30 of 54 gap intervals were complete and none detected a deficit. The other 24 were unassessed. S6 had 30 complete and 12 unassessed. Keep the present rule where nonnegative excess is justified. If interpretation depends on a plausibly protective gap, withhold that interpretation or test a signed excess subject to nonnegative *total* hazard increments. [Gap model, §2.5][gapmodel] · [Table 9 gap results][gaps] · [Table 8 gap results][t8gaps]

## 5. What the reporting changes and validation establish

| Check | Result and scientific implication |
|---|---|
| **Revised workbook reporting** | The new regression passed. Legacy numeric draw sheets matched batched draws on estimates, arm statuses, residual flags, and both interval reports. A sensitivity fixture retained the numeric value **1.00689271** while labeling both arms `NOT_IDENTIFIED` and the estimate audit-only. The ordinary sensitivity regressions also passed in both module-off and forced-exponent modes, including withholding an inconsistent supplied total. These are real reporting fixes. One distinction still gets lost in the grid. I reproduced its Czech 2021-24, 2/0, four-week, zero-offset cell at **1.09913**. Both arm statuses were `OK` and **both residual screens flagged**. Export the residual flag separately beside the numerical fit status, as the ordinary workbook does. [Reporting regression][reporttest] · [Grid output code][gridcode] · [Archived cell data][grid] |
| **Empirical age-shift control** | I recalculated all 12 Table 8 primary and forced-exponent percentile intervals from the archived draws. All include one. The age-shift groups have no known exact null trajectory, and the pooled statistic combines two vaccination subgroups with their inclusive group. The matched person-bootstrap preserves that overlap. Every primary comparison had a contributing residual flag in the point fit and **999/999** draws. This supports numerical reproducibility. It leaves model adequacy and equivalence unresolved. The full forced-exponent interval archive uses the preceding seed implementation, as disclosed. [Table 8 and caption][t8paper] · [Contributing-fit diagnostics][t8diag] |
| **Positive controls and Cox comparison** | From the Table 9 draws I recovered **0.834 [0.774, 0.897]** for benefit and **1.162 [1.087, 1.248]** for harm. The generator multiplies the treated cohort’s *marginal* weekly hazard, so these check direction, with the benefit-gap qualification above. The Cox example supplies KCOR with the generating frailty variances. It checks inversion with known parameters. A Cox summary of hazards among survivors can differ from one under a fixed-frailty null, because the targets differ. [Positive-control generator][positive] · [Table 9 draws][t9draws] · [Cox specification][cox] |
| **Sampling uncertainty and misspecification** | From S9 replicate endpoints I recovered coverage of **98/100** for gamma, **99/100** for lognormal, **94/100** for two-point, **92/100** for bimodal, and **96/100** for correlated gamma with cluster resampling. These support the tested design. In S6, dose-2 frailty intervals round to **[0.00, 0.00]** in several bands, while the ages 40–49 interval spans approximately **0–168**. Retain refitting within draws and label boundary concentration and weak information. The pointwise intervals condition on eligibility, ascertainment, and the fitted model. [S9 replicate records][reps] · [S6 matched draws][s6draws] |
| **Optional nonlinear wave model** | The specified-exponent recovery test passed at frailty variances 2, 20, and 99. I verified all 300 archived S8 intervals. The consistent nonlinear fit covered the target in **90/100** main datasets and **48/50** stress datasets. In the Czech data, the two refitted survivor-law objectives minimized at **1.00** on the original grid and **0.70** on the wider grid, each time at the lower boundary. Keep the primary module off and label **1.18** as a forced sensitivity. Wave-spanning primary comparisons still assume proportional frailty action. [Wave recovery test][wave] · [S8 archive verification][s8] · [Wider exponent grid][alpha] |

## Minor corrections and scope

- The main algorithm table already says that \(k\) and \(\theta\) are jointly refitted. Add the early anchor weeks to its description of the fitted rows. Correct the YAML comments saying that the early mean fixes or pins \(k\). The early rate helps initialize the fit, and the early anchor observations also enter the proportional objective. [Algorithm table][algorithm] · [Fitting objective][gapmodel] · [YAML comments][yaml]
- Use **“end of the fourth accumulating week after the two-week skip”** wherever a caption currently says only “week 4.” Keep the historical estimator and the selection rule visible on the empirical intuition figure. Its code restricts final KCOR to 0.85–1.15 and favors reduced curvature differences. The manuscript already discloses this in the accompanying text. [Illustration and caption][illustrationtext] · [Selection code][illustration]
- Align the declarations with the actual data flow. Cohort construction and the eligibility audit process public record-level data. The fitter consumes aggregated weekly counts. [Declarations][declarations] · [Eligibility audit code][auditcode]

I used only the supplied edition, diff, inventory, and complete original report. I kept the source files read-only. The registry reconstructions, slope and calibration refits, and exact-data tests above were fresh calculations. For full-study confidence intervals and coverage, I recomputed the statistics from the supplied draws or replicate records rather than regenerating every simulation. **The priorities are enrollment-time eligibility and complete mortality follow-up, followed by reporting the reference ratio, calibration horizon, and fit qualifications beside each principal result.** The evidence supports keeping the core inversion and matched bootstrap for that narrower descriptive use.

[paper]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:85>
[diff]: <C:/Users/jasmi/AppData/Local/Temp/kc-comparison-tef4mslu/changes.diff>
[s6notes]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md:401>
[reporttest]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_round22_fit_reporting.py>
[core]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR.py:1012>
[solver]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_solver_scaling.py>
[ident]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:338>
[fitter]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR.py:10098>
[supp]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md>
[filter]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR_CMR.py:482>
[enrol]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR_CMR.py:713>
[eligtext]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md:350>
[elig]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/eligibility/counts.json>
[s6fit]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/solver_scaling/s6_replay.py:22>
[s6results]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/s6/s6-all-window.json>
[s6draws]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/s6/s6-all-window-draws.csv>
[calendar]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR_CMR.py:822>
[t8input]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/table8/input.xlsx>
[curve]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/s6-figures/trajectory--2.csv>
[grid]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/sensitivity/current/KCOR_SA_cells.csv>
[t8fit]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/table8/table8_bootstrap.py:61>
[yaml]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/Czech.yaml:24>
[gapmodel]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:365>
[gaps]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/table9/table9-gap-diagnostics.csv>
[t8gaps]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/finite_reference/table8-primary/gap-diagnostics.csv>
[gridcode]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR.py:6391>
[t8paper]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:1160>
[t8diag]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/table8_diagnostics/comparison-diagnostics.csv>
[positive]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/positive_control/code/generate_positive_control.py:114>
[t9draws]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/table9/table9-points-draws.npz>
[cox]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:645>
[reps]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/misspecification/study/replicates.csv>
[wave]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_quadrature_wave_recovery.py>
[s8]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/survivor_validation/verify_archive.py>
[alpha]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/alpha/wider-grid-summary.csv>
[algorithm]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:1133>
[illustrationtext]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:137>
[illustration]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/generate_kcor_empirical_intuition_figure.py:107>
[declarations]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:1018>
[auditcode]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/eligibility/audit.py>