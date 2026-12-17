# Scientific review of the updated KCOR edition

**I would retain KCOR as a descriptive, model-conditional cumulative hazard contrast.** The gamma-frailty inversion is correct, and the implementation recovers the generating parameters in exact-data tests. The main validity limit is that mortality records alone cannot establish how much observed curvature came from frailty depletion. A fit can pass every numerical check and remove a real difference in baseline mortality trends.

**Two findings warrant changes to the Czech analysis itself.** Product eligibility uses future vaccination records, and the longest figures run through a sharp decline in recorded deaths. I reproduced both findings from the supplied person records. Correcting eligibility lowers every S6 point estimate I checked. Qualifying the mortality tail chiefly changes how much confidence to place in the apparent late flatness.

## What the update fixed

I read the complete preceding report, inspected the supplied diff, and verified the updated SHA-256 hashes of all six inventoried files. The code changes affect how fit qualifications reach workbook users. The production fitting objective, eligibility converter, and archived empirical estimates carry forward. Two numerical explanations were added beneath Table S7. Both appear on page 73 of the combined PDF and both reproduce from the weekly counts. [Change inventory][inventory] · [Exact diff][diff] · [Updated Table S7 notes][s7] · [Combined manuscript][pdf]

- **Legacy Monte Carlo workbooks.** Numeric sheet names now supply the draw identifier when an explicit `mc_id` is absent. I ran the new round-trip test. The legacy and batched inputs produced matching estimates, arm statuses, residual flags, and percentile and basic interval reports. All four numerically complete resamples in the flagged example were retained and the intervals were labeled audit-only. [Workbook reader][mc] · [Regression test][reg]
- **Sensitivity grids.** I reproduced the finite estimate **1.00689271** from a fixture in which both arm fits returned `NOT_IDENTIFIED`. The CSV preserves both statuses and labels the estimate audit-only. The Excel cell retains a numeric value and displays the warning. The ordinary-versus-sensitivity regression also passed in both proportional and forced-exponent modes. Its changed expectation, `invalid_aggregate_counts`, correctly describes a supplied total that contradicts its complete components. These are worthwhile reporting fixes. All 1,323 cells in the archived Czech grid already had `OK` for both arm statuses, so this change supplies no basis for revising those numbers. Numerical status and the exploratory residual screen answer different questions. [Sensitivity output code][sa] · [Ordinary-path test][satest] · [Archived grid][grid]

## 1. The inversion works. Attribution of curvature remains conditional.

For a closed cohort with complete death follow-up, summing \(-\log(1-D_t/N_t)\) gives minus the log of survival from the start of accumulation. With mean-one gamma frailty of variance \(\theta\), the reference-frailty cumulative hazard is

\[
B_\theta(t)=\frac{\operatorname{expm1}\{\theta H_{\mathrm{obs}}(t)\}}{\theta},
\qquad B_0(t)=H_{\mathrm{obs}}(t).
\]

I ran the supplied low-rate solver test and recovered the generating parameters in all 24 cases. The gap-geometry test recovered an imposed positive excess exposure of 0.020 at both tested locations. These results support the inversion and its implementation under the stated model. [Methods §§2.3–2.5][ident] · [Solver test][solver] · [Gap test][gaptest]

The same equation explains the identification problem. **Every candidate \(\theta\) gives a baseline compatible with the same observed survival.** A fixed Gompertz slope \(\gamma\) supplies the identifying restriction in quiet periods, where the instantaneous marginal hazard obeys \(h'=\gamma h-\theta h^2\). A constant hazard can therefore be explained either by a frailty-free constant baseline or by Gompertz growth exactly offset by depletion. Also, \(Z=1\) refers to the mean frailty of each cohort’s own post-skip survivors. It does not establish equal underlying risk between cohorts. The manuscript acknowledges much of this in §§2.4.4 and 4.1. [Identification proposition][ident] · [Discussion of attribution][attribution]

I reproduced the preceding reviewer’s counterexample with the current fitter. Two **frailty-free** cohorts began at weekly hazard 0.001. One stayed constant, and the other grew at 0.085 per year. With 156 exact weekly observations and three separated quiet windows, the fitter assigned variances **1.634615** and effectively zero. Both statuses were `ok`, with weekly root-mean-square errors below \(10^{-15}\). The fitted endpoint ratio anchored at week four was **1.0000**. The known anchored cumulative hazard ratio was **0.8808**. More precise death counts cannot distinguish these explanations. [Production objective][fit]

**The update partially addresses slope sensitivity.** My all-age refits at annual slopes 0.065, 0.085, and 0.105 gave **1.1691, 1.1356, and 1.1274**, confirming the new note. At ages 60–69 the values were **1.3331, 1.2950, and 1.2577**. At ages 90–99 they were **1.0411, 1.0122, and 0.9838**. Ages 40–49 illustrate the converse. The anchored estimate moved only from **1.50743 to 1.50754**, while the dose-2 fitted variance moved from **58.25 to 85.41**. The preceding report correctly described that ratio as practically stable, although its upper value rounds to 1.508 at three decimals. [S6 fit specification][s6fit] · [Czech settings][config] · [Updated note][s7]

**Fix.** Keep the fixed-slope analysis and report slope sensitivity for the populations being interpreted. Use genuinely held-out periods to check prediction. As one check, I omitted weeks 2024-11 through 2024-14, retained the early fitting anchors, and projected deaths over those four weeks conditional on survival at entry. At ages 60–69 the dose-0 and dose-2 projections were **319 and 197**, against **329 and 208** observed. The all-age projections were **2,299 and 3,364**, against **2,332 and 3,334**. That is reasonable agreement in this short period. The exact counterexample shows why even perfect prediction would leave attribution conditional. The existing omission analysis also measures endpoint sensitivity, with ranges of 1.336–1.555 at ages 40–49 and 1.115–1.134 for all ages. [Window-omission results][omit] · [Weekly input][cmr]

## 2. Future product eligibility changes the Czech results

The converter removes anyone with a disqualifying product among their first four recorded doses **before** constructing enrollment cohorts. A person who later received such a product had to survive to receive it. A comparable person who died first could remain eligible. Freezing the dose label at enrollment preserves this selection. The supplement discloses the rule but still says the enrollment-time alternative has not been evaluated. [Converter][converter] · [S6 eligibility description][s6]

I processed the full compressed registry for enrollment week 2021-24. Under the published rule, I matched **every weekly opening risk count and death count** in the workbook for doses 0 and 2, six age bands and all ages, over **149 weeks**. Of 10,779,090 otherwise eligible people, 874,157 were excluded by the full-history product rule. For **363,033**, the first disqualifying record was in the enrollment week or later. **354,604** of those people were dose zero at entry. These counts also match the supplied audit. [Registry][registry] · [Eligibility audit][elig] · [Weekly workbook][cmr]

I then determined product eligibility using records **strictly before enrollment Monday**, keeping the same dose assignment, endpoint, two-week skip, four-week reference, quiet windows, slope, and module-off fitter. All ratios below use **dose 2 divided by dose 0**. The middle columns describe the published population. The last column is the refit on the enrollment-defined population.

| Age in 2024 | Raw endpoint ratio | Adjusted endpoint ratio | Adjusted reference ratio | Reference deaths, dose 2 / 0 | Published anchored ratio | Enrollment-time anchored ratio |
|---|---:|---:|---:|---:|---:|---:|
| 40–49 | 0.783 | 0.766 | 0.508 | 13 / 116 | 1.507 | 1.487 |
| 50–59 | 0.640 | 0.520 | 0.424 | 37 / 226 | 1.228 | 1.207 |
| 60–69 | 0.509 | 0.388 | 0.299 | 133 / 463 | 1.295 | 1.279 |
| 70–79 | 0.469 | 0.336 | 0.258 | 572 / 821 | 1.301 | 1.279 |
| 80–89 | 0.545 | 0.415 | 0.345 | 1,003 / 797 | 1.204 | 1.180 |
| 90–99 | 0.667 | 0.545 | 0.538 | 810 / 547 | 1.012 | 0.997 |
| All eligible ages | 3.690 | 2.667 | 2.349 | 2,645 / 3,559 | 1.136 | 1.118 |

The alternative lowered all seven estimates, moved the oldest group across one, and reduced the all-age dose-0 fitted variance from **31.06 to 26.40**. Both all-age arms still triggered the residual screen. This measures the effect of changing one eligibility rule. The alternative column contains point estimates only. [Published S6 results and draws][s6archive] · [S6 replay specification][s6fit]

**Fix.** For an enrollment-defined comparison, make enrollment-time eligibility primary, rerun the existing person bootstrap on that population, and retain full-history eligibility as a sensitivity analysis. The Table 8 age-shift controls use an earlier extract that predates the product restriction and do not require this correction. [Table 8 population provenance][controls]

## 3. Anchoring and age composition materially change the question

The unanchored contrast is \(R(t)=B_2(t)/B_0(t)\). The anchored contrast is \(R(t)/R(t_0)\). A constant multiplicative difference in the reference-frailty cumulative hazards disappears on anchoring. The new ages 60–69 note explains this correctly. Using full precision, **0.387589 / 0.299287 = 1.295043**. I also recovered its published **95% interval of 1.086–1.577** from the 999 stored draws. The ratio rose by 29.5% relative to its early value while the adjusted dose-2 endpoint cumulative hazard remained below half the dose-0 value. Describing this result as “29.5% greater cumulative mortality” would reverse the endpoint comparison. [Estimand definition][anchor] · [Updated S6 note][s7] · [Matched draws][s6draws]

Two sensitivities remain important.

- **Reference and survivor landmark.** At ages 40–49, the dose-2 group had **3, 13, and 31 deaths** in the first two, four, and eight accumulating weeks. Holding the fitted curves fixed and changing only the reference gave anchored endpoints of **2.983, 1.507, and 1.299**. Changing the skip is a separate operation that also changes who survives to the landmark. With a fresh fit and four accumulating reference weeks each time, skips of one, two, three, and four weeks gave **1.857, 1.507, 1.242, and 0.991**. Across the archived Czech sensitivity grid, **15 of 27** comparisons have estimates on both sides of one. These are changes in the point contrast, not confidence limits. [Weekly input][cmr] · [Sensitivity grid][grid]
- **Population composition.** The raw dose-2/dose-0 ratio is below one in every displayed age band and **3.690** in the full aggregate. The aggregate also contains **1,587,166** people of unknown birth year in dose zero and **none** in dose two. Restricting the published population to known birth years changed its anchored estimate from **1.136 to 1.103**. Directly fitting aggregated counts allows age mixture to contribute to the fitted curvature. The separately reported weighted geometric mean of stratum ratios has a different population interpretation. [S6 raw hazards and population definition][s6] · [Weighting rule][anchor]

**Fix.** Use a common numerator direction and place the raw endpoint, adjusted endpoint, adjusted reference, anchored endpoint, and reference death counts together, as above. Lead with age-specific estimates for age-specific questions. Retain the declared skip, show nearby choices, and identify the contributing population and weights for any pooled summary. The new note resolves the arithmetic for one row. The remaining reporting change would let readers make the same distinction throughout S6.

## 4. The nonnegative gap constraint can exaggerate a protective episode

The proportional fitter constrains **excess** exposure across each gap to be nonnegative. Total hazard can stay positive while falling below the projected baseline. The constraint then forces part of the discrepancy into the fitted variance and changes the reconstructed contrast. The manuscript recognizes this limitation and already treats a statistically resolved gap deficit as grounds for audit-only reporting. [Gap model and diagnostic][gapmethod] · [Implemented constraint][fit]

I reproduced the preceding review’s noiseless example using a common weekly initial baseline rate of 0.002, annual growth of 0.085, frailty variances 1 and 5, a multiplier during weeks 20–79, and quiet observations on both sides. With 135 weeks available to fit, the week-80 anchored estimate recovered the harmful target **1.1524**. For the protective episode, it returned **0.8201** against the true **0.8476**, with fitted variance **4.403** instead of 5. Allowing the deviation from projected baseline to be signed recovered **0.8476** and **5.000**. Total exposure in the gap remained positive at **0.10422**. [Production fitter][fit]

Table 9 shows the practical distinction. Its treated benefit gap was **−0.02274**, with a 999-draw interval of **[−0.04223, −0.00686]**. The generator multiplies the marginal hazard among survivors and converts expected deaths to workbook counts. Recovery of the injected direction is informative, but it does not calibrate recovery of an individual-level effect. **Keep the existing excess-only model where scientifically justified.** Where protection during a gap is plausible, report the signed-deviation sensitivity or keep the result audit-only. Distinguish a raw clamp, an interval wholly below zero, and an incomplete assessment. [Table 9 gap results][t9gap] · [Positive-control generator][positive]

## 5. What the controls and uncertainty checks establish

| Earlier finding | Reassessment against the updated edition |
|---|---|
| **Empirical age-shift control** | I reproduced all six primary Table 8 points through the ordinary workbook path and recomputed both columns’ percentile limits from stored draws. All 12 intervals include one. For 2021-24 pseudo-dose 2/0, anchoring with frailty adjustment disabled gave **1.0243**, versus **1.0456** after fitting. Every primary comparison had a contributing residual flag in **999/999** draws. Of 54 signed gap intervals, **30** were complete and **24** unassessed. This supports reproducibility. The age-shift groups have no known exact null ratio, so the exercise cannot establish equivalence or quantify confounding removed. The paper now reads appropriately when its audit qualifications accompany the result. [Table 8 archive][t8] · [Contributing-fit diagnostics][s10] |
| **Quiet-window choice** | The Czech configuration records a historical preference for 2023 because it showed the least vaccine harm. The chronology is unknown. I counted **78/78** numerically accepted fits in the module-off placement scan and **63/78** with residual flags. The four early fitting weeks also enter the objective outside designated quiet periods. For 2022-06 they overlap the configured epidemic period. Keep the Czech exercise exploratory. For a confirmatory use, date both quiet periods and early fitting weeks independently of the contrast. The introductory figure is also explicitly selected for endpoint proximity to one and reduced curvature difference. It serves as an illustration. [Configuration][config] · [Placement scan][scan] · [Figure selection rule][figselection] |
| **Bootstrap and boundary estimates** | Resampling whole death-week or survival histories and refitting is appropriate under the stated independent-person design. Reconstructing the overlapping Table 8 groups from the same disjoint draws preserves their dependence. From the S9 replicate rows I obtained mean endpoints **0.994–1.005** and coverage **92/100–99/100** in the tested designs. This supports design-specific sampling inference. It leaves eligibility, baseline shape, window choice, and reference choice conditional. At ages 50–59, **991/999** raw dose-2 variance estimates fell below \(10^{-6}\). The S6 footnote explains the boundary problem, but the displayed **[0.00, 0.00]** still suggests precision. Put “boundary estimate, small positive values unresolved” in the main cell and retain the constrained percentiles in the audit data. Trajectory intervals are pointwise. [Bootstrap code][boot] · [S9 replicates][s9] · [S6 draws][s6draws] |
| **Cox comparison** | KCOR receives the generating frailty variances in this experiment. The cohort-only Cox fit summarizes marginal survivor hazards, which genuinely differ between the simulated cohorts despite a null effect at fixed frailty. The exercise illustrates two estimands and checks inversion with known inputs. It supplies no head-to-head validation that *fitted* KCOR recovers an intervention effect more accurately. The manuscript discloses the supplied variances. Retain that qualification with the comparison. [Methods §2.11.1][cox] |
| **Optional wave exponent** | The nonlinear survivor-law test passed **960** independent integration comparisons, with maximum absolute difference **\(3.62\times10^{-12}\)** or less. I also verified the historical S8 intervals from the archived draws. Its main nonlinear design covered **90/100**, and its stress-design mean was **1.0402** for a target of one. For the Czech data, both exact-survivor localization objectives minimized at the lower boundary, **1.00** on the original grid and **0.70** on the wider grid. Weekly all-cause excess relative to another cohort does not isolate the instantaneous wave component in the derivation. Keep the primary module inactive and **1.18** explicitly sensitivity-only. The full forced-exponent Table 8 intervals retain their preceding-seed provenance. [Wave derivation][wave] · [Wider exponent profiles][alpha] · [Quadrature test][quad] · [Analysis provenance][provenance] |

## 6. The latest Czech mortality weeks remain provisional

After applying the converter’s duplicate-infection-row rule and before product or age exclusions, I counted **1,933** recorded deaths in 2024-26, **956** in week 36, **633** in week 39, **275** in week 40, and **48** in week 41. There were still **3,937 fourth-dose records** in week 41. The ordinary converter takes the latest date across deaths and dose activity when building its calendar. Continued vaccination reporting therefore cannot establish complete death ascertainment. The extract is consistent with delayed or incomplete death registration. It cannot identify the last complete mortality week or the degree of differential undercount. [Registry][registry] · [Follow-up calendar code][calendar]

**Fix.** Use a mortality-specific completeness cutoff if documented. Otherwise mark the provisional tail and show an earlier endpoint. In the archived all-age 2022-26 trajectories, moving from week 41 back to week 26 changes dose 2/0 from **1.001 to 0.998** and dose 3/0 from **0.976 to 0.978**. The numerical effect on these two displayed endpoints is small. Late flatness carries little evidential weight when deaths have largely stopped arriving. Week 26 is a sensitivity endpoint, and the principal S6 table ends earlier, in **2024-16**. [Archived trajectories][curves] · [Figure follow-up specification][tailfig]

## Minor corrections and disposition

- Align the abstract, workflow caption, and Czech YAML comments with §2.5. The early fit initializes the calculation. The final objective jointly estimates \(k\) and \(\theta\) and reconstructs gap offsets at each candidate parameter pair. The YAML still describes \(k\) as fixed from the early weeks. [Joint objective][fit] · [Configuration][config]
- Use *weekly integrated hazard*, *cumulative hazard ratio*, and *anchored cumulative hazard ratio* consistently. The negative log of interval survival is exact on the integrated-hazard scale. Keep fitted analyses, known-parameter simulations, and historical figures labeled by the procedure that generated them. [Hazard definition][hazard] · [Analysis provenance][provenance]
- Record a checksum for the scientific input sheet or its canonical counts alongside the workbook checksum. The archived S6 workbook hash begins `b736e53c`; the supplied workbook’s begins `2c456001`, as documented after obsolete manufacturer tabs were replaced. The current `2021_24` worksheet XML hash begins `2acb4142`. The exact registry-to-workbook agreement across the S6 weekly counts makes this a provenance correction. [Archived input record][raws6] · [Manufacturer archive notice][mfg]

**Disposition.** The updated S6 explanations are numerically correct, and the workbook warning fixes should be kept. The highest-priority scientific changes are enrollment-time eligibility with a matched bootstrap, mortality-specific treatment of the late tail, and side-by-side reporting of the contrasts that anchoring combines. The core estimator and person-history bootstrap can remain. The defensible empirical conclusion is how much the cumulative hazard ratio changed under a specified depletion model and reference week. The records do not establish how much frailty confounding was removed or identify vaccine harm or benefit.

All calculations used the supplied scientific materials read-only. The registry reconstruction, eligibility alternative, slope and landmark refits, held-out projections, exact counterexamples, and primary Table 8 workbook points were fresh calculations. Interval and coverage checks used archived draws or replicate records. I did not regenerate every historical simulation or calculate new confidence intervals for the alternative eligibility population.

[inventory]: <C:/Users/jasmi/AppData/Local/Temp/kc-comparison-3x6sb2nv/changed-files.json>
[diff]: <C:/Users/jasmi/AppData/Local/Temp/kc-comparison-3x6sb2nv/changes.diff>
[pdf]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.pdf>
[s7]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md:401>
[mc]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR.py:6444>
[reg]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_round22_fit_reporting.py>
[sa]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR.py:6388>
[satest]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_sensitivity_ordinary.py>
[grid]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/sensitivity/current/KCOR_SA_cells.csv>
[ident]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:290>
[solver]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_solver_scaling.py>
[gaptest]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_anchor_gap_geometry.py>
[attribution]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:860>
[fit]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR.py:1585>
[s6fit]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/solver_scaling/s6_replay.py>
[config]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/Czech.yaml:23>
[omit]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/s6/window-omission.csv>
[cmr]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/KCOR_CMR.xlsx>
[converter]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR_CMR.py:469>
[s6]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md:346>
[registry]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/Otevrena-data-NR-26-30-COVID-19-prehled-populace-2024-01.csv.gz>
[elig]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/eligibility/counts.json>
[s6archive]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/s6/s6-all-window.json>
[controls]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:733>
[anchor]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:541>
[s6draws]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/s6/s6-all-window-draws.csv>
[gapmethod]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:365>
[t9gap]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/table9/table9-gap-diagnostics.csv>
[positive]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/positive_control/code/generate_positive_control.py:114>
[t8]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/finite_reference/table8-primary/identified_only-table8.json>
[s10]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md:487>
[scan]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/quiet_windows/windows-off.csv>
[figselection]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:143>
[boot]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/bootstrap_reporting.py:99>
[s9]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/misspecification/study/replicates.csv>
[cox]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:629>
[wave]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:487>
[alpha]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/alpha/wider-grid-summary.csv>
[quad]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_survival_quadrature.py>
[provenance]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/README.md>
[calendar]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR_CMR.py:808>
[curves]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/s6-figures/trajectory--2.csv>
[tailfig]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md:442>
[hazard]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md:228>
[raws6]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/s6/results.json>
[mfg]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/MANUFACTURER-STATUS.md>