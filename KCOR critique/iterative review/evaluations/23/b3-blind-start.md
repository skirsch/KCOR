# Scientific review of KCOR

**The gamma-frailty inversion is sound. The main validity problem is deciding when observed mortality curvature warrants that inversion.** The current fitter recovers known parameters under its stated model. It can also fit the data almost exactly, pass its numerical checks, and remove a real difference in baseline hazard trends. KCOR is defensible as a descriptive, model-conditional cumulative hazard contrast. The Czech results do not establish how much confounding it removed or identify a vaccine effect.

I found two matters that warrant changes to the empirical analysis itself. The Czech application uses future vaccination records to decide who was eligible at enrollment, and its longest figures extend through a sharp collapse in recorded deaths. I reconstructed the principal Czech comparison from the supplied person records and quantified the first issue. Neither finding requires replacing the estimator.

## 1. What the model identifies

For a fixed cohort with complete death follow-up, summing the weekly increments \(-\log(1-D_t/N_t)\) gives minus the log of observed survival from the start of accumulation. Under mean-one gamma frailty with variance \(\theta\), the model then gives

\[
H_{\rm obs}(t)=\frac{\log[1+\theta B(t)]}{\theta},
\qquad
B(t)=\frac{\operatorname{expm1}[\theta H_{\rm obs}(t)]}{\theta}.
\]

Here \(B\) is cumulative hazard at reference frailty \(Z=1\). The limit at \(\theta=0\) is \(H_{\rm obs}\). I ran the supplied exact-data tests. The fitter recovered the generating parameters in all 24 low-rate cases, and it recovered an imposed positive gap exposure of 0.020 at both tested gap locations. These parts of the method should be retained. [Methods §§2.3–2.5][methods] · [Solver test][solver] · [Gap test][gaptest]

**The data identify \(\theta\) only after the baseline shape is restricted.** For any candidate \(\theta\geq0\), the inverse above constructs a baseline compatible with the same observed survival. A known Gompertz slope \(\gamma\) supplies the identifying restriction in quiet periods, where \(h'=\gamma h-\theta h^2\). Consequently, a baseline trend slower than the imposed trend can look exactly like depletion. More deaths estimate the observed curve more precisely without resolving this ambiguity. Also, \(Z=1\) represents the mean frailty of each cohort’s own post-skip survivors. Those two reference people need not have the same absolute risk. [Methods §§2.1 and 2.4][methods]

I tested the consequence with two **frailty-free** cohorts. Both began at hazard 0.001 per week. One had a constant individual hazard and the other had Gompertz growth of 0.085 per year. I supplied exact weekly hazards over 156 weeks, with three separated quiet windows. The current fitter assigned the constant-hazard cohort \(\hat\theta=1.6346\), equal to \(\gamma_{\rm weekly}/0.001\), and the other essentially zero. Both fits returned `ok`, with weekly root-mean-square errors below \(5\times10^{-14}\). The fitted anchored endpoint was **1.000**. The known cumulative hazard ratio, anchored at the same fourth week, was **0.881**. This is an exact observational ambiguity, even with ample follow-up and excellent residuals. [Production fitter][fitter]

**Fix.** Retain the fixed-slope analysis and make its identifying assumption part of the result. Show what happens under plausible alternative slopes and on a quiet period withheld from fitting. In my Czech refits, changing the annual slope from 0.065 to 0.085 to 0.105 gave anchored dose-2/dose-0 estimates of **1.333, 1.295, and 1.258** at ages 60–69. At ages 40–49 the ratio stayed at **1.507** to three decimals despite substantial changes in both fitted variances. Precision of the variance and stability of the ratio are separate questions. An unrestricted baseline would lose the very restriction that makes the decomposition possible. [Czech settings][config] · [S6 fit specification][s6fit]

## 2. The Czech eligibility rule uses future survival information

The converter removes a person if any of the first four recorded products is outside Pfizer or Moderna, including products received **after** enrollment. Someone who would later receive an excluded product had to survive until that dose to be removed. Someone who died first could remain in the comparison. Freezing dose labels at enrollment does not undo this selection. It particularly affects the enrollment dose-zero group. [Converter][converter] · [Supplement §S6.1.1][s6]

I independently processed the full compressed Czech registry for enrollment week 2021-24. I reproduced **all 14 sets of 149 weekly opening risk counts and death counts** for the six S6 age bands and the eligible-population total, doses 0 and 2. Of 10,779,090 otherwise eligible people, the full-history rule excluded 874,157. For **363,033**, the disqualifying product was in the enrollment week or later, with none before enrollment. **354,604** of those people were dose zero at enrollment. These agree with the supplied eligibility audit. [Registry inputs][registry] · [Archived eligibility counts][eligibility]

I then changed only product eligibility, using products recorded strictly before enrollment Monday, and refitted the same module-off estimator through 2024-16. The entries below are **anchored dose-2/dose-0 point estimates**.

| Population | Published full-history rule | Enrollment-time rule |
|---|---:|---:|
| Ages 40–49 | 1.507 | 1.487 |
| Ages 50–59 | 1.228 | 1.207 |
| Ages 60–69 | 1.295 | 1.279 |
| Ages 70–79 | 1.301 | 1.279 |
| Ages 80–89 | 1.204 | 1.180 |
| Ages 90–99 | 1.012 | 0.997 |
| All eligible ages | 1.136 | 1.118 |

The change lowered every point estimate. It moved the oldest group across one and reduced the all-age dose-zero fitted variance from **31.06 to 26.40**. The all-age contrast persisted, and both all-age fits still triggered the residual screen. This measures sensitivity to eligibility. It does not measure total selection bias. I did not generate new intervals for this alternative population. [Published S6 points and draws][s6archive]

**Fix.** Use enrollment-time product eligibility for the primary baseline-defined comparison. Keep the full-history restriction as a sensitivity analysis and rerun the existing person bootstrap on the chosen population. The archived Table 8 age-shift controls predate this product filter and do not require that correction. [Main text §3.1.2][controls]

## 3. Anchoring and population composition change the scientific question

The primary ratio is \(R(t)=B_2(t)/B_0(t)\). The reported anchored ratio is \(R(t)/R(t_0)\). It measures how much the cumulative ratio has changed since the reference week. A constant multiplicative difference throughout follow-up disappears on anchoring, whatever its size or origin. An unusually low early numerator can produce a large anchored endpoint while the numerator cumulative hazard remains lower throughout.

The S6 group aged **60–69** makes this concrete. In the dose-2/dose-0 direction, I obtained a raw endpoint ratio of **0.509**, a frailty-adjusted unanchored ratio of **0.388**, and a frailty-adjusted reference ratio of **0.299**. Dividing the last two gives the published **1.295**. Reading that as 29.5% greater cumulative mortality would reverse what both endpoint hazard comparisons show. At ages **40–49**, the dose-2 reference contained only **13 deaths**, including three in its first two weeks. With the two-week skip and the fitted curves held fixed, references of two, four, and eight accumulating weeks gave endpoints of **2.983, 1.507, and 1.299**. These are different reference contrasts, each computed correctly. [S6 raw and adjusted results][s6] · [Reference definition, §2.8][anchor]

Composition matters independently. The raw dose-2/dose-0 cumulative hazard ratio was below one in **each** displayed age band but **3.690** across all eligible ages. The aggregate also included 1,587,166 people of unknown birth year in dose zero and none in dose two. As a sensitivity check, restricting the published population to known birth years changed the all-age anchored estimate from **1.136 to 1.103**. A pooled fit can absorb age mixture into \(\hat\theta\). A weighted geometric mean of stratum ratios is yet another estimand. [S6 population and raw-hazard table][s6] · [Pooling implementation][pooling]

**Fix.** Put the raw ratio, unanchored adjusted ratio, reference ratio and anchored ratio together, with a common numerator direction and reference-period death counts. Lead with the age-specific results for age-specific questions. Label direct aggregates and weighted summaries by the populations and weights they use. Preserve the two-week skip as a declared survivor landmark and show nearby choices. In the supplied 1,323-cell sensitivity grid, **15 of 27** comparisons had point estimates on both sides of one across the tested window and reference choices. [Sensitivity grid][grid]

## 4. The gap constraint can distort a protective episode

The proportional fitter constrains each *excess* cumulative exposure across a gap to be nonnegative. Mortality during a gap can be positive yet lower than the projected baseline. In that case the constraint is false. The later fit can compensate by changing \(\hat\theta\), affecting the reconstructed contrast even before the later quiet window. [Methods §2.5][methods]

I tested a noiseless example with a common Gompertz baseline, weekly initial rate 0.002, annual slope 0.085, and frailty variances 1 and 5. I multiplied the second cohort’s **individual** hazard by 0.8 or 1.2 during weeks 20–79, with quiet observations before and after. For harm, the fitter recovered the known anchored endpoint **1.1524**. For benefit, it returned **0.8201** against a known **0.8476**, with \(\hat\theta=4.403\) instead of 5 and a signed gap of −0.0261. The numerical fit returned `ok`. Allowing a signed deviation from baseline while requiring nonnegative *total* exposure during the gap recovered **0.8476** and \(\theta=5\) in the same example.

This issue occurs in the paper’s positive control. Its treated benefit gap was **−0.02274**, with a 999-draw interval **[−0.04223, −0.00686]**. The paper appropriately labels that row audit-only. Its generator multiplies the marginal weekly hazard among survivors and uses rounded expected counts. The recovered directions are useful, but the experiment does not establish calibration for an individual-level treatment effect. [Table 9 gap assessment][table9gap] · [Positive-control generator][positive]

**Fix.** Keep the existing constraint where the scientific model specifies excess-only shocks. Where a protective gap is plausible, report the signed-gap sensitivity or withhold a substantive reading. This is a local change to the gap rule. A raw clamp, a statistically resolved deficit, and an unassessed gap should remain distinct in reporting.

## 5. How much validation the results provide

| Evidence | Finding and implication |
|---|---|
| **Empirical age-shift control** | I reproduced all six current Table 8 primary points through the ordinary workbook path and recomputed both columns’ percentile limits from their archived draws. All 12 intervals include one. The age groups have no known exact target, and anchoring alone already produced near-one endpoints. For example, the 2021-24 pseudo-dose 2/0 estimate was **1.024** with no frailty adjustment and **1.046** after fitting. At least one contributing fit triggered the residual screen in **999/999** primary draws for **every** comparison. Of 54 signed gap intervals, 30 were complete and 24 unassessed. This demonstrates reproducibility and exposes model discrepancy. It does not demonstrate equivalence or successful removal of confounding. [Table 8 archive][table8] · [Supplement §S10][diagnostics] |
| **Quiet-window choice** | The Czech configuration records that 2023 was historically preferred because it showed the least vaccine harm. The chronology is unknown. In the module-off placement scan, all **78** fits met numerical acceptance and **63** triggered the residual screen. Also, the four early post-skip weeks enter the baseline fit even outside the designated quiet windows. For 2022-06 those weeks fall inside the configured epidemic period. Publish the empirical analysis as exploratory and use independently dated windows and early anchors for a confirmatory application. [Czech configuration][config] · [Window scan][scan] |
| **Sampling uncertainty** | Resampling complete death-week/survival histories and refitting the full estimator is appropriate for independent people under the stated enrollment design. Rebuilding the overlapping Table 8 groups from the same disjoint draws preserves their dependence. I recomputed S9 from its replicate rows. Mean anchored endpoints ranged from **0.994 to 1.005**, and empirical coverage ranged from **92/100 to 99/100** in those designs. These intervals condition on model, windows, eligibility and reference rule. At ages 50–59, **991/999** dose-2 S6 variance estimates were below \(10^{-6}\) despite limited information near zero. Label that parameter unresolved. A displayed **[0.00, 0.00]** gives a misleading impression of precision. The trajectory intervals are pointwise. [Bootstrap implementation][boot] · [S9 replicates][s9] · [S6 bootstrap archive][s6archive] |
| **Cox comparison** | The simulation supplies KCOR with the generating frailty variances. A cohort-only Cox fit summarizes a marginal survivor-hazard contrast that genuinely differs between the simulated groups. The exercise checks the inversion and illustrates different estimands. It supplies no head-to-head evidence that fitted KCOR better estimates an intervention effect. The fitted S9 simulations are the more relevant validation of the estimator. [Methods §2.11.1][cox] |
| **Optional wave exponent** | For a supplied exponent, using the same nonlinear survivor law for fitting and inversion is coherent. The supplied quadrature test passed 960 comparisons with independent integration, with maximum absolute difference \(3.7\times10^{-12}\) or less. Estimating the exponent is a different problem. The Czech exact-survivor objectives minimized at **1.00** on the original grid and **0.70** on the wider grid, each the lower boundary. Weekly all-cause excess relative to another cohort does not isolate the instantaneous wave component required by the derivation. Keep the primary module off and **1.18** explicitly labeled as sensitivity-only. The full forced-alpha Table 8 intervals come from the preceding seed implementation. [Exponent profiles][alpha] · [Nonlinear survival test][quad] · [Analysis provenance][provenance] |

## 6. Late mortality ascertainment needs an endpoint check

The Czech figures follow participants through ISO week **2024-41**. I counted registry death weeks after applying the converter’s duplicate-infection-row rule and before product or age exclusions. Recorded deaths fell from **1,933 in week 26** to **956 in week 36**, **633 in week 39**, **275 in week 40**, and **48 in week 41**. Fourth-dose records still numbered **3,937** in week 41. The last recorded activity date is therefore a poor basis for declaring mortality follow-up complete. The pattern is consistent with delayed or incomplete death registration. This extract alone cannot establish the last complete week or the degree of differential undercount. [Czech registry][registry] · [Converter follow-up calendar][converter]

**Fix.** Use a mortality-specific completeness cutoff for the figures, or mark the provisional tail and give an earlier endpoint. The practical distinction is modest for the displayed 2022-26 all-age curves. Moving the endpoint from week 41 back to week 26 changes anchored dose 2/0 from **1.001 to 0.998**, and dose 3/0 from **0.976 to 0.978**. Late apparent flatness provides little reassurance when few new deaths are being recorded. The S6 table ends earlier, in week 16. [Archived all-age trajectory][curves]

## Minor corrections and disposition

- Bring the abstract, workflow caption, and configuration comments into line with the production objective. The early or first-window fit initializes the calculation. The final objective jointly estimates \(k,\theta\) and reconstructs the gap offsets at each candidate pair. The Czech YAML still describes \(k\) as fixed from early weeks. [Methods §2.5][methods] · [Fitter][fitter] · [Configuration][config]
- Use **integrated hazard**, **cumulative hazard ratio**, and **anchored cumulative hazard ratio** consistently. The weekly negative log survival transform is exact for interval survival. A KCOR value is neither an event count nor a mortality risk ratio. Identify historical plots, oracle-parameter examples and current fitted analyses in their captions. [Methods §§2.3 and 2.8][anchor] · [Analysis provenance][provenance]
- Record hashes for the scientific input sheet as well as the workbook container. The present CMR workbook hash differs from the archived S6 hash after obsolete manufacturer tabs were replaced. My independent reconstruction matched every S6 weekly count used above. The container hash difference is a provenance correction, with no detected change to this result. [Manufacturer archive notice][mfg] · [S6 archived input record][raws6]

**Disposition.** I would retain the core method and its person-history bootstrap for explicitly model-conditional, descriptive use. I would change the Czech eligibility rule, qualify the mortality tail, and present the raw, unanchored and anchored contrasts together. The strongest unsupported inference is that an apparently successful fit shows that frailty depletion caused the curvature, or that the remaining contrast measures harm or benefit. The exact counterexample and the Czech reference-week results show why neither inference follows.

All checks used the supplied tree read-only, with Python bytecode writes disabled and temporary computation outside the tree. The registry reconstruction, eligibility alternative, slope and reference sensitivities, noiseless examples, and primary Table 8 workbook point refits were fresh calculations. The interval and coverage checks used stored draws or replicate records. I did not rerun every historical simulation or treat the new point sensitivities as confidence intervals.

[methods]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/documentation/preprint/paper.md:273>
[solver]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/test/test_solver_scaling.py>
[gaptest]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/test/test_anchor_gap_geometry.py>
[fitter]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/code/KCOR.py:1585>
[config]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/data/Czech/Czech.yaml:23>
[s6fit]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/solver_scaling/s6_replay.py>
[converter]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/code/KCOR_CMR.py:469>
[s6]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/documentation/preprint/supplement.md:346>
[registry]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/data/Czech/README.md>
[eligibility]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/eligibility/counts.json>
[s6archive]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/gap_assessment/s6/s6-all-window.json>
[controls]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/documentation/preprint/paper.md:733>
[anchor]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/documentation/preprint/paper.md:541>
[pooling]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/code/pooling.py>
[grid]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/sensitivity/current/KCOR_SA_cells.csv>
[table9gap]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/gap_assessment/table9/table9-gap-diagnostics.csv>
[positive]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/test/positive_control/code/generate_positive_control.py:117>
[table8]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/finite_reference/table8-primary/identified_only-table8.json>
[diagnostics]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/documentation/preprint/supplement.md:485>
[scan]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/quiet_windows/windows-off.csv>
[boot]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/code/bootstrap_reporting.py>
[s9]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/misspecification/study/replicates.csv>
[cox]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/documentation/preprint/paper.md:629>
[alpha]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/alpha/wider-grid-summary.csv>
[quad]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/test/test_survival_quadrature.py>
[provenance]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/README.md>
[curves]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/s6-figures/trajectory--2.csv>
[mfg]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/data/Czech/MANUFACTURER-STATUS.md>
[raws6]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/s6/results.json>