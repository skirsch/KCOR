# Scientific review of the updated KCOR edition

**I would retain KCOR for retrospective, model-conditional comparisons of fixed cohorts.** Its gamma-frailty inversion is correct, and the implementation recovers known answers when the identifying assumptions hold. The two issues most consequential for the Czech application are **eligibility determined using future vaccination records** and **a collapse in recorded deaths near the end of follow-up**. The update improves the interpretation of anchored ratios and the reporting of flagged fits. Both empirical issues remain.

I verified the SHA-256 hashes of all six files in the supplied change inventory. The scientific additions are two numerical statements in Supplement S6, both present on page 73 of the updated PDF. The code changes concern sensitivity-grid warnings and the handling of draw identifiers in legacy Monte Carlo workbooks. The inventory contains no change to the estimator equations, registry converter, or archived scientific results. [Change inventory][inventory] · [Exact diff][diff] · [Updated supplement][si] · [Rendered paper][pdf]

## Reassessment of the substantive findings

### 1. The inversion works. Attribution of curvature to frailty remains conditional.

For a closed cohort with complete death ascertainment, the sum of \(-\log(1-D_t/N_t)\) equals the negative log of survival from the post-skip origin. With mean-one gamma frailty of variance \(\theta\), the reference cumulative hazard is
\[
G(t)=\frac{\exp\{\theta H_{\rm obs}(t)\}-1}{\theta},
\]
with limit \(H_{\rm obs}(t)\) at zero variance. The paper’s identification result also holds under its assumptions. In a quiet interval with proportional survivor history and known Gompertz slope \(\gamma\), the instantaneous cohort hazard satisfies \(h'=\gamma h-\theta h^2\). The observed trajectory can then determine \(\theta\). Whether these people experienced that baseline law is the empirical question. The reference frailty \(Z=1\) is also the mean **within each cohort**, so its underlying health level can differ between cohorts. [Preprint, §§2.4–2.6][paper] · [Implementation][core]

I reran the 24 exact low-rate recovery cases and two independent, noiseless effect injections. With 40 quiet weeks followed by 60 weeks of an individual hazard multiplier of 0.8 or 1.2, the true anchored endpoints were 0.87610 and 1.12390. KCOR recovered both to numerical precision.

I also repeated the observational-equivalence check. For \(G(t)=0.002[\exp(\gamma t)-1]/\gamma\), with \(\gamma=0.085/52\), I supplied 100 weekly intervals from cumulative hazards \(\log(1+4G)/4\) and \(G\). The fitted frailty variances were 4 and effectively zero, and the normalized curves agreed within \(6\times10^{-17}\). Two homogeneous cohorts with actual hazards \(G'/(1+4G)\) and \(G'\) generate exactly those observations. Under that explanation, their week-100 cumulative ratio is **0.720**, or **0.731** relative to week four. KCOR gives **1.000**. A perfect fit cannot distinguish those explanations. [Fitter and inversion][core] · [Supplied recovery test][solver]

**Implication.** Keep the estimator and its explicit working assumptions. Call empirical \(\hat\theta\) the amount of depletion attributed by the fitted model. A stronger attribution requires independent support for the baseline trend or predictive checks outside the fitting periods. The preprint already limits the estimand to a descriptive contrast.

### 2. Future product eligibility changes the Czech S6 results

The converter examines products among the first four recorded doses over the available history before assigning enrollment cohorts. A person who survives to receive a disallowed product later can be removed at baseline. A person who dies before receiving it can remain. The supplement discloses the rule. Its consequence depends on the intended population. It defines a legitimate retrospective subgroup, but it uses information unavailable when identifying an enrollment-eligible population. The archival age-shift controls and Table 8 predate this restriction. [Converter, product filter][filter] · [Supplement, §S6.1.1][si]

I rebuilt the 2021-24 cohorts from the updated edition’s compressed registry and reproduced all seven published S6 anchored point estimates to displayed precision. I independently counted **363,033** people excluded solely because of a product recorded in the enrollment week or later, including **354,604** with no earlier dose among the first four. I then changed only the eligibility date, applying the product rule to doses recorded strictly before enrollment and retaining the fixed dose groups thereafter. [Registry input description][data] · [Eligibility audit][elig] · [S6 analysis specification][s6]

| S6 result through 2024-16 | Full-history eligibility | Eligibility fixed at enrollment |
|---|---:|---:|
| All ages, anchored dose 2/dose 0 | 1.136 | 1.118 |
| Ages 70–79, anchored dose 2/dose 0 | 1.301 | 1.279 |
| Ages 90–99, anchored dose 2/dose 0 | 1.012 | 0.997 |
| Ages 40–49, fitted dose-0 frailty variance | 63.87 | 37.75 |

The eligibility rule matters especially for the inferred frailty in some strata. The all-ages endpoint moves less and remains above one under both definitions. These are point sensitivities. I did not estimate intervals for their differences.

**Fix.** For an enrollment-defined population, use enrollment-time product eligibility for the primary analysis and bootstrap that population. Keep the full-history definition as a labeled sensitivity. Describe exposure as *dose at enrollment*, since people can receive subsequent doses during follow-up.

### 3. The October 2024 mortality follow-up is inadequately supported

The converter extends its calendar to the latest recorded date. That establishes the presence of a record, while completeness requires a separate check. In the archived age-shift input, the inclusive all-status group had **1,496 deaths among 2,243,928 people at risk in 2024-25**, **209 among 2,227,515 in 2024-40**, and **35 among 2,227,306 in 2024-41**. My reconstruction of the product-restricted 2021-24 population, summed over enrollment doses, also fell from **1,626 to 227 to 39** deaths in those weeks. Ordinary depletion of the risk sets cannot account for that decline. [Calendar construction][calendar] · [Archived control input][controlinput]

The supplies do not establish the mechanism or the exact last complete week. The issue matters for figures extending to October 7. A cumulative curve can look stable precisely because few additional deaths enter either arm. The all-ages 2022-26 dose-2 curve, for example, went from 0.9992 on July 29 to 1.0009 on October 7. The demonstrated terminal taper occurs after the S6 table endpoint and after the final configured quiet window used for Table 8. [Published trajectory][curve] · [Czech window configuration][yaml]

**Fix.** Use a documented death-complete administrative cutoff for both arms. Until one is established, mark the terminal weeks provisional and show the late curves through an earlier supported date. Resampling recorded deaths cannot repair incomplete ascertainment.

### 4. The new anchoring explanation is correct. Calibration dates still materially affect estimates.

I verified both new S6 statements. At ages 60–69, the normalized dose-2/dose-0 ratio was **0.29929 at reference** and **0.38759 at the endpoint**. Their quotient was **1.29504**, with archived percentile limits **[1.08579, 1.57675]**. Thus the normalized ratio rose by about 30% relative to its early value while remaining below one. For all ages, refitting annual Gompertz slopes of 0.065, 0.085 and 0.105 gave anchored endpoints of **1.16909, 1.13555 and 1.12740**. The update answers the earlier interpretive concern for this example and gives a measured slope sensitivity for the aggregate. Reporting the reference and endpoint levels together would give the other anchored results the same clarity. [New S6 notes][newnotes] · [Matched S6 draws][s6draws]

The **last date used for fitting** is equally important. I reproduced all six primary Table 8 points and the first matched bootstrap draw for each enrollment. I then kept the population, reference, weights and reporting week fixed and fitted only through the week beginning December 26, 2022. For the 2022-06 enrollment, pseudo-dose **2/0 moved from 1.0164 to 0.9350**, and **2/1 from 1.0094 to 0.9225**. Four designated quiet weeks were available by the reporting week. The published retrospective fit used another 26 afterward. Its early fitting anchors also fell inside a marked epidemic wave. These are point comparisons, with no new intervals for the truncated fits. [Table 8 replay][t8] · [Window and wave dates][yaml]

The configuration records that 2023 historically showed the “least vaccine harm.” It also says the chronology of that choice is unknown. The retained dates can support a transparent retrospective illustration. Independent validation of window selection requires outcome-independent dates or held-out periods. **Fix:** state the last calibration date beside the reporting date, and give a through-reporting-week fit when readers might interpret a value as an estimate available at that time. [Czech configuration][yaml] · [Preprint, §3.1.2][paper]

### 5. A protective gap violates a real restriction of the fitter

The proportional gap fit constrains incremental excess exposure to be nonnegative. A genuine reduction in hazard during an intervening gap can violate that assumption. The Table 9 benefit case demonstrates it directly. I verified the treated signed gap estimate of **−0.02274 [−0.04223, −0.00686]**. Its anchored endpoint was **0.834 [0.774, 0.897]**. The harm endpoint was **1.162 [1.087, 1.248]**. The generator multiplies the treated cohort’s *marginal* weekly hazard, and its quiet fit starts after the week-80 endpoint. These are directional checks. The authors appropriately retain the benefit case for audit. In primary Table 8, 30 of 54 gap intervals were complete and detected no deficit. The remaining 24 were unassessed. [Signed-gap results][gaps] · [Positive-control generator][pos] · [Preprint, §§2.5 and 3.2][paper]

**Fix.** Keep the current rule where nonnegative excess is defensible. Where a protective gap is scientifically plausible, qualify the result or run a signed-excess sensitivity that still requires nonnegative *total* exposure. The evidence does not call for replacing the fitter across all applications.

## What the reporting update fixes, and what the validation shows

**Fit warnings now survive two important workbook paths.** I ran both changed regression tests. Legacy numeric Monte Carlo sheets and batched draws agreed on estimates, arm statuses, residual flags and interval reports. A sensitivity cell with two `NOT_IDENTIFIED` arms retained its numeric value of **1.00689271** and displayed an audit-only warning in Excel and the CSV. In both the proportional and forced-wave modes, the sensitivity sweep matched ordinary calculations across the tested references, and an inconsistent supplied total correctly yielded an unavailable result. [Changed reporting code][diff] · [Workbook regression test][reg]

**A numerical fit warning and a weekly residual flag answer different questions.** In a fresh reconstruction of all seven Czech enrollments, every one of the **189 dose-pair/window combinations** had at least one arm trigger the exploratory weekly-death residual screen. Each combination supplies seven reference choices, giving 1,323 cells. The numerical arm fits returned OK. I checked one case through both workbook paths: for 2021-24, dose 2/0, reference length four and zero window offset, the ordinary row reported **1.099128** and `residual_screen_flag=True`. The sensitivity CSV reported the same value with `status=ok` and an empty fit warning. Repeated flags on the same data are not independent hypothesis tests, and this screen is exploratory. They do establish that `ok` alone gives an incomplete account of model fit. Carry the existing residual flag into the sensitivity CSV and figure alongside the numerical status. [Residual-screen implementation][screen] · [Sensitivity-grid output][grid]

**The archived grid also needs a small numerical refresh.** My recalculation agreed within \(10^{-6}\) for **1,274 of 1,323 cells**. All 49 larger differences were at enrollment 2022-47 and zero window offset. I checked the underlying dose-specific weekly risks and deaths against the supplied workbook and reproduced the largest discrepancy through the workbook calculation: **1.030606** versus archived **1.032380** for dose 4/0 with a two-week reference. One near-unity cell changed sides. The overall finding remained **15 of 27 comparisons** with points on both sides of one across settings. Regenerate the archived grid with the current exporter and record the version. I found no basis for treating this small discrepancy as a change to the scientific conclusion. [Archived cells][grid] · [Grid reproduction script][gridreplay]

| Earlier validation finding | Reassessment |
|---|---|
| **Empirical age-shift control** | I recalculated all 12 Table 8 primary and forced-\(\alpha\) percentile intervals from the 999 matched draws per enrollment. All include one. Every primary comparison had a contributing residual flag in all 999 draws. The matched resampling preserves the subgroup overlap, but these age contrasts have no known exact null trajectory. They cannot establish equivalence or demonstrate removal of confounding. [Analysis provenance][analysis] · [Supplement, §S10][si] |
| **Cox comparison** | The simulation supplies KCOR with the generating frailty variances. It verifies inversion with known inputs. Cox also targets a different survivor-hazard summary. This comparison does not establish that estimating frailty from registry counts outperforms Cox for a common target. [Preprint, §2.11.1][paper] |
| **Uncertainty and misspecification** | From S9 replicate records, coverage was 98/100 for gamma, 99/100 for lognormal, 94/100 for two-point, 92/100 for bimodal, and 96/100 for correlated gamma with cluster resampling. Those results support the bootstrap in the tested designs. Boundary-piled S6 frailty intervals and the broad 40–49 estimate still require qualification. Sampling intervals do not encompass uncertainty about eligibility, death ascertainment or the baseline law. [S9 replicates][reps] · [Supplement, §§S6 and S9][si] |
| **Optional wave correction** | The nonlinear recovery test passed at frailty variances 2, 20 and 99. I verified all 300 archived S8 intervals. The consistent nonlinear fit covered the target in 90/100 main-design and 48/50 stress-design datasets. In the Czech localization exercise both revised objectives minimized at the lower grid boundary, including after widening the grid to 0.70. Even setting \(\alpha=1\) while marking the wave changed the 2022-06 Table 8 2/0 point to **1.0289**, because marking the wave also changes calibration. Keep the primary extension inactive and label 1.18 a forced sensitivity. [Wave test][wave] · [Exponent results][alpha] · [Supplement, §S8][si] |

## Minor corrections and priorities

The methods text and algorithm table already describe a joint final fit of \(k\) and \(\theta\). My earlier criticism of the table was too broad. The stale Czech YAML comments saying the early weeks *fix* \(k\) should be corrected. The selected near-unity illustration already discloses its selection rule and can remain a teaching example. The data declaration should distinguish record-level cohort construction and eligibility auditing from fitting on aggregated counts. [Configuration comments][yaml] · [Preprint, §§2.5 and 2.10, figure selection and declarations][paper]

**The priorities are enrollment-time eligibility, a defensible mortality cutoff, and visible calibration dates and diagnostics beside the affected estimates.** The gamma inversion and matched person-bootstrap machinery can remain. I used the supplied edition and comparison files, kept the sources read-only, and disabled Python bytecode writes. The registry reconstructions, calibration sensitivities and recovery checks above were fresh calculations. For the full published bootstrap studies I verified the archived draws or replicate records rather than claiming a new simulation of every dataset.

[inventory]: <C:/Users/jasmi/AppData/Local/Temp/kc-comparison-tef4mslu/changed-files.json>
[diff]: <C:/Users/jasmi/AppData/Local/Temp/kc-comparison-tef4mslu/changes.diff>
[paper]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.md>
[si]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md>
[pdf]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/paper.pdf>
[newnotes]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/documentation/preprint/supplement.md:417>
[core]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR.py:1012>
[solver]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_solver_scaling.py>
[filter]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR_CMR.py:482>
[data]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/README.md>
[elig]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/eligibility/counts.json>
[s6]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/s6/replay.py>
[s6draws]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/s6/s6-all-window-draws.csv>
[calendar]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/KCOR_CMR.py:822>
[controlinput]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/table8/input.xlsx>
[curve]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/s6-figures/trajectory--2.csv>
[yaml]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/data/Czech/Czech.yaml:24>
[t8]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/table8/table8_bootstrap.py>
[gaps]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/gap_assessment/table9/table9-gap-diagnostics.csv>
[pos]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/positive_control/code/generate_positive_control.py:115>
[reg]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_round22_fit_reporting.py>
[screen]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/code/bootstrap_reporting.py:163>
[grid]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/sensitivity/current/KCOR_SA_cells.csv>
[gridreplay]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/sensitivity/replay.py>
[analysis]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/README.md>
[reps]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/misspecification/study/replicates.csv>
[wave]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/test/test_quadrature_wave_recovery.py>
[alpha]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-lzy56go7/materials/analysis/alpha/wider-grid-summary.csv>