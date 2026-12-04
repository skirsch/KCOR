# Scientific review of KCOR

**KCOR’s core calculation is valid for its stated gamma-frailty model. The principal limitation is that weekly mortality counts cannot establish that frailty caused the curvature being removed.** I reproduced the six primary Table 8 estimates and the seven Czech S6 age-group estimates. Two issues warrant changes to the empirical analysis: S6 eligibility depends on future vaccinations, and several figures extend into weeks with severely depleted death reporting. A separate, substantive restriction in the estimator is that exposure during a gap between fitting windows can exceed its projected baseline but cannot fall below it.

I would retain the core estimator as a model-conditional descriptive statistic, correct the cohort and follow-up definitions, and narrow the validation claims as detailed below.

## 1. What the method identifies

For a fixed cohort with complete death follow-up, the weekly increment \(q_t=-\log(1-D_t/N_t)\) gives cumulative hazard \(H(t)=-\log S(t)\). After the stabilization skip, survival is measured from the people alive at the new origin. If individual cumulative hazard is \(ZB(t)\), with mean-one gamma frailty of variance \(\theta\), then

\[
S(t)=(1+\theta B(t))^{-1/\theta},
\qquad
B(t)=\frac{\exp\{\theta H(t)\}-1}{\theta}.
\]

The limit at \(\theta=0\) is \(H(t)\). In a proportional quiet period with known Gompertz slope \(\gamma\), the instantaneous cohort hazard satisfies \(h'=\gamma h-\theta h^2\). Its level and slope therefore identify \(\theta\) in the exact model. The implementation fits integrated weekly increments. I ran its 24-case noiseless recovery test over weekly rates \(10^{-6}\) to \(10^{-3}\), variances 0.5 to 50, and windows of 12 or 52 weeks. All cases passed. [Methods §§2.3–2.5][methods] · [Production fitter][fitter] · [Recovery test][recovery]

**The same mortality history can nevertheless have two materially different explanations.** I constructed 104 weeks with \(G(t)=0.002\{\exp(\gamma t)-1\}/\gamma\), \(\gamma=0.085/52\). Cohort B had cumulative hazard \(G(t)\). Cohort A had observed cumulative hazard \(\log(1+4G(t))/4\). One explanation is gamma frailty of variance 4 in A with the same individual baseline as B. Another is a homogeneous A cohort in which everyone experiences a time-varying hazard multiplier \(1/(1+4G(t))\). The weekly survival probabilities are identical under the two explanations. The production fitter returned variances 4 and effectively 0, weekly root-mean-square residuals below \(3\times10^{-17}\), and KCOR 1.000. Under the homogeneous explanation, A’s actual cumulative hazard was **0.712** times B’s.

This qualifies the claim in §4.1 that the residual difference is what depletion cannot explain. The data establish what remains **after the chosen model attributes curvature to depletion**. They leave the underlying mechanism unresolved, even with perfect fit. Mean frailty can also enter the cohort-specific baseline rate \(k_d\). Thus \(Z=1\) is a reference on each cohort’s own mean-normalized scale. I would use that interpretation consistently in the abstract, tables, and discussion. The preprint already makes much of this distinction in §§2.4.4 and 5.2. [Identification proposition][methods] · [Discussion §4.1][discussion]

## 2. Two empirical problems that can be corrected directly

### Eligibility uses information acquired after enrollment

The Czech converter excludes a person if **any of the first four recorded products**, anywhere in the record, is outside Pfizer/Moderna. It subsequently freezes dose group at enrollment. Someone first receiving an excluded product months later had to survive until receipt to be excluded. An otherwise similar person dying beforehand stays eligible. Freezing the exposure label leaves this selection in place. The preprint acknowledges the issue and reports that the enrollment-time alternative had not been evaluated. [Converter][converter] · [Eligibility audit][eligibility] · [Supplement §S6.1.1][s6]

I reconstructed the 2021-W24 cohorts from the supplied record-level file. Under the published rule, **all 2,086 weekly opening-risk counts and all 2,086 weekly death counts** matched the S6 workbook across seven age rows, two doses and 149 weeks. I then changed only product eligibility, applying the exclusion to products recorded strictly before enrollment Monday, consistent with the converter’s start-of-week dose assignment. This restored **363,033 people**, including **354,604** to dose 0 and **4,851** to dose 2. I refitted the same windows, slope, skip and four-week reference, with the optional wave module off.

| Age in 2024 | Published eligibility, anchored dose 2/0 | Eligibility fixed at enrollment, anchored dose 2/0 |
|---|---:|---:|
| 40–49 | 1.507 | 1.487 |
| 50–59 | 1.228 | 1.207 |
| 60–69 | 1.295 | 1.279 |
| 70–79 | 1.301 | 1.279 |
| 80–89 | 1.204 | 1.180 |
| 90–99 | 1.012 | 0.997 |
| All eligible ages | 1.136 | 1.118 |

These are point estimates through 2024-W16. The eligibility change modestly lowered every anchored ratio. Its effect on fitted frailty was larger: dose-0 \(\hat\theta\) at ages 40–49 fell from **63.87 to 37.75**, and at ages 50–59 from **26.82 to 15.91**. Both all-ages fits still triggered the residual screen. The oldest group’s small crossing of one is well within the published sampling uncertainty. The published intervals apply to the original population. [S6 specification and published results][s6] · [Archived fits and draws][s6archive]

**Fix.** Use enrollment-time eligibility for the primary fixed-cohort comparison and rerun the existing person bootstrap on that population. Retain the full-history restriction as a separately labeled sensitivity analysis if that population is of interest. This change concerns S6. The archived age-shift controls and Table 8 predate the product restriction. Also label dose as **dose at enrollment** throughout. Among the 5,861,036 people in the published dose-0 cohort, I counted 924,453 with a recorded first dose by the end of the reference week and 1,989,621 by the endpoint. The fixed-group contrast remains well defined, but its interpretation as sustained exposure would be untenable. [Cohort construction][converter] · [Table 8 and S6 provenance][analyses]

### The October 2024 endpoints extend into an incomplete-looking mortality tail

I counted all-cause death weeks in the national source using the converter’s `Infekce <= 1` record rule, before product or age restrictions. Recorded deaths fell from **1,933 in 2024-W26** to **956 in W36, 633 in W39, 275 in W40 and 48 in W41**, the last recorded week. The corresponding W41 counts were 2,369 in 2022 and 2,288 in 2023. The same collapse is visible in the actual analysis inputs. For example, the 2022-W26 enrollment workbook records just **12, 5 and 21 deaths** in its dose-0, dose-2 and dose-3 all-ages groups in the final week, with millions still listed at risk. This is strong evidence against treating October 7, 2024 as the end of a fully ascertained mortality series. A death-only risk-set recurrence can balance perfectly when deaths are missing. [National source][registry] · [Cohort workbook][workbook] · [October figure specification][s6fig]

**Fix.** End these figures at a cutoff supported by the completeness of death registration, or use a mature extract. The supplied series does not establish the precise last complete week. The numerical impact on some cumulative ratios is modest. For the 2022-W26 all-ages dose-2/0 curve, I read **0.9891 at W16, 0.9984 at W26 and 1.0009 at W41**. The 20-year age-shift contrast was **1.0262 at W26 and 1.0271 at W41**. Late flattening carries little evidentiary weight when almost no deaths enter either cumulative curve. This finding directly affects the October figures. It supplies no basis for discarding the December 2022 Table 8 endpoints or attributing the April 2024 S6 result to the same collapse. [All-ages trajectory][trajectory] · [Age-shift trajectories][ageshift]

## 3. The gap constraint matters when mortality falls below baseline

At re-entry to a quiet window, the proportional fitter reconstructs excess cumulative exposure over the fitted Gompertz baseline and constrains its increment to be nonnegative. **Total cumulative exposure must be nondecreasing. Its excess over a projected baseline can decrease.** The stronger restriction is defensible for a design in which gaps add mortality. It is consequential if KCOR is used to assess either direction of departure. [Methods §2.5][methods] · [Gap implementation][gapcode]

I checked this using exact weekly hazards, with no sampling noise. I used 100 weeks, \(k=0.002\), \(\gamma=0.085/52\), variance 4 in the perturbed cohort, and fitting weeks 0–17 and 60–99. A multiplier of 1.5 during the gap gave the correct anchored endpoint, **1.2061**. A multiplier of 0.5 gave a true endpoint of **0.7939**. The production fit returned **0.7366**, estimated \(\theta=2.873\), and reported numerical status `ok`. Its signed first-pass offset was correctly negative. Allowing the signed deficit in this one-gap fit recovered \(k=0.002\) and \(\theta=4\). The published benefit control shows the same issue empirically within its simulation: its treated gap estimate is **−0.02274**, with matched bootstrap limits **[−0.04223, −0.00686]**. The authors appropriately mark that result audit-only. [Table 9 gap diagnostics][table9gap]

**Fix.** Keep the current fit for its declared nonnegative-excess domain and carry the signed-gap assessment alongside every substantive result. An unassessed gap provides no assurance. If protective gaps are part of the intended domain, the local change is to allow signed deviations while constraining **total exposure over the gap** to be nonnegative, then validate that version in matched benefit and harm simulations. The gamma inversion itself needs no change.

## 4. Anchoring, fit diagnostics and uncertainty limit what the results show

**Anchoring changes the scientific question.** At ages 60–69 in S6, I reproduced an unanchored dose-2/0 ratio of **0.2993** at reference and **0.3876** at the endpoint. Their quotient is **1.2950**. Both normalized cumulative hazards therefore tell a different story from a reading of “29.5% higher mortality.” The statistic measures growth in a ratio that started far below one. A constant proportional difference divides out exactly, and an acute effect confined to the skipped weeks is outside the measured contrast. In the supplied 1,323-cell sensitivity grid, **15 of 27** comparisons had values on both sides of one. For the three displayed 2021-W24 comparisons, changing the reference at a fixed quiet window moved the endpoint by up to **0.147**, versus **0.011** from moving the window start at a fixed reference. Report the reference ratio, endpoint ratio and anchored quotient together, in the same dose direction. [S6 results][s6] · [Sensitivity grid][grid]

**Numerical success and evidence for the quiet-window model should have separate labels.** All 14 S6 fits converged, yet six triggered the weekly count-residual screen. For dose 2 at ages 80–89, I obtained **2,872 deaths against 3,239 fitted** in the first quiet window, then **1,397 against 1,259** in the last. In the placement scan, 63 of 78 numerically accepted fits triggered the exploratory screen. For every primary Table 8 comparison, a contributing fit triggered it at the point estimate and in **999/999 draws**. Only **30/54** Table 8 signed-gap intervals were assessable. These are model discrepancies and missing assessments, not 999 independent replications of a formal rejection. The Czech configuration also records that 2023 historically showed the least vaccine harm. The chronology of window choice is unknown. Use outcome-independent windows for confirmatory work, show the existing omission and residual results, and label the current exercise exploratory. Later quiet windows can inform a retrospective estimate, but that estimate was unavailable as of the earlier reporting date. [Czech configuration][config] · [Placement scan][scan] · [Table 8 diagnostics][table8diag]

**A bootstrap interval describes only the uncertainty represented by its resampling design.** Resampling complete person histories and refitting is appropriate here. Rebuilding overlapping control groups from the same disjoint draws is also appropriate. These intervals condition on the chosen windows, model, population and, when forced, exponent. They are pointwise. At ages 40–49 the dose-2 raw frailty interval extends from effectively zero to **167.90**. At ages 50–59, **991/999** raw estimates were below \(10^{-6}\), although the model-conditional local standard error evaluated at \(\theta=0.5\) was about **14.2**. A displayed `[0.00, 0.00]` cannot support a claim of known homogeneity. Retain the boundary labels and distinguish precision of the endpoint from precision of the latent variance. [Bootstrap methods §2.9][bootstrap] · [S6 parameter and interval archive][s6archive]

## 5. What the validations support

- **The empirical negative controls reproduce.** I freshly refitted all six primary Table 8 points from the supplied input and recomputed the percentile limits for both columns from their archived draws. All twelve intervals include one. The age remapping removes a treatment-assignment contrast, but age-specific epidemic responses can still differ. Unity is therefore a conditional benchmark, and interval inclusion does not establish equivalence. Table 8 also combines two vaccination subgroups with their inclusive group. Its overlap-aware bootstrap preserves that dependence. The pooled result is a descriptive weighted combination, not an age-standardized population effect. [Table 8 input and replay][t8replay] · [Analysis provenance][analyses]
- **The positive controls show directional response.** From the Table 9 draws I recovered **0.834 [0.774, 0.897]** and **1.162 [1.087, 1.248]**. The generator multiplies the already-mixed cohort hazard in weeks 20–79; the matched raw anchored ratios were already **0.822** and **1.113**. This demonstrates that the pipeline retains a directional signal. It does not establish recovery of an individual hazard multiplier. Likewise, the Cox demonstration supplies KCOR with the generating frailty variances. It illustrates the difference between a marginal Cox summary and a fixed-frailty target, while leaving estimation of the variances untested in that comparison. [Positive-control generator][posgen] · [Table 9 results][posresults] · [Cox comparison §2.11.1][cox]
- **The current-fitter simulations give qualified support.** Recomputing S9 from the replicate rows gave mean anchored null endpoints of **0.994–1.005** and coverage of **92–99 out of 100** across the reported frailty and resampling configurations. That is evidence of useful endpoint behavior in those designs. For example, the noiseless lognormal case gave an endpoint of **0.99918** while the fitted first-cohort gamma variance was **0.872** against a generating variance of 1. A good endpoint need not imply correct recovery of heterogeneity. Historical fitters, deterministic examples and selected illustrations should retain their version and purpose labels. [Matched simulation study][misspec] · [Noiseless results][noiseless]
- **The optional nonlinear wave inversion works in the tested cases; the Czech exponent remains unidentified.** I ran the independent-integration and wave-recovery checks. Three noiseless nonlinear cases recovered their generating parameters and trajectories. Estimating the exponent from Czech all-cause counts is a different problem: the instantaneous *wave component among actual survivors* is unobserved, a weekly difference from dose 0 is a proxy, and an unknown intervention multiplier can absorb the cross-cohort difference. Both revised objectives minimize at **1.00** on the original grid and **0.70** on the wider grid, each time at its lower edge. Keep the primary module off and **1.18** explicitly labeled as a forced sensitivity. Even with an external effect scale, the weekly localization procedure needs validation under the full survivor law. [Wave recovery test][wave] · [Wider-grid objectives][alpha] · [Methods §2.7.2][nph]

## Minor corrections and verification scope

Update the Czech YAML comments saying that early weeks “pin” \(k\). The current fitter uses them in a joint fit. Use “cumulative hazard ratio” wherever “risk” could be read as an event probability, and label \(\theta\) as applying at the **post-skip origin**. For reproducibility, identify the input sheet as well as the workbook hash. The current CMR workbook hash differs from the one recorded in `analysis/s6/results.json`; the supplied manufacturer-status note documents replacement of unrelated sheets, and the S6 weekly counts matched the registry reconstruction exactly. These corrections do not change the reproduced points. [Configuration][config] · [Workbook provenance][mfg]

I used only the supplied tree for scientific inputs, kept it read-only, and disabled Python bytecode writes. The eligibility comparison and noiseless examples above are fresh point refits. I verified published intervals from saved draws, including the S8 archive, rather than regenerating every bootstrap or simulation. I did not estimate a new interval for the enrollment-time eligibility comparison. The quadrature regression passed all 960 integration comparisons, with one roundoff warning from the independent reference integrator and maximum absolute disagreement of \(3.7\times10^{-12}\) or less. The strongest warranted result is a reproducible comparison on a specified reference-frailty scale. Biological attribution, sustained-exposure effects, and late-2024 mortality require evidence beyond that calculation.

[methods]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:338>
[fitter]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR.py:10098>
[recovery]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_solver_scaling.py>
[discussion]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:860>
[converter]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR_CMR.py:470>
[eligibility]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/eligibility/counts.json>
[s6]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md:340>
[s6archive]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/s6/s6-all-window.json>
[analyses]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/README.md>
[registry]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/Otevrena-data-NR-26-30-COVID-19-prehled-populace-2024-01.csv.gz>
[workbook]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/KCOR_CMR.xlsx>
[s6fig]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md:442>
[trajectory]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/s6-figures/trajectory--2.csv>
[ageshift]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/age_shift/curves.csv>
[gapcode]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR.py:1562>
[table9gap]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/table9/table9-gap-diagnostics.csv>
[grid]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/sensitivity/current/KCOR_SA_cells.csv>
[config]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/Czech.yaml:24>
[scan]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/quiet_windows/summary.csv>
[table8diag]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md:487>
[bootstrap]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:560>
[t8replay]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/solver_scaling/table8_replay.py>
[posgen]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/positive_control/code/generate_positive_control.py:114>
[posresults]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/positive_control/results.json>
[cox]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:629>
[misspec]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/misspecification/study/replicates.csv>
[noiseless]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/misspecification/study/expected-counts.json>
[wave]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_quadrature_wave_recovery.py>
[alpha]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/alpha/wider-grid-summary.csv>
[nph]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:487>
[mfg]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/MANUFACTURER-STATUS.md>