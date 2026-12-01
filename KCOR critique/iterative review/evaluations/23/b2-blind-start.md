# Scientific review of KCOR

**KCOR’s gamma-frailty inversion is mathematically sound, and the current implementation recovers known answers under its working model. The consequential problems concern what can be inferred from a successful fit, how the Czech cohorts were selected, and whether the last months of mortality follow-up are complete.** I reproduced the principal numerical results I checked. I would retain KCOR as a retrospective, model-conditional description of fixed cohorts. The Czech results do not establish how much mortality vaccination caused or prevented, or how much confounding the normalization removed. The preprint already recognizes much of this distinction. [Preprint, §§1.6 and 2.1–2.6][paper]

## What the method gets right

For a closed cohort with complete death ascertainment, summing the weekly increments \(-\log(1-D_t/N_t)\) gives the negative log of observed survival from the post-skip origin. Under multiplicative frailty \(Z\) with mean one and gamma variance \(\theta\), a reference cumulative hazard \(G\) gives survival \(S=(1+\theta G)^{-1/\theta}\). Hence

\[
G=\frac{\exp(\theta H_{\rm obs})-1}{\theta},\qquad H_{\rm obs}=-\log S,
\]

with \(G=H_{\rm obs}\) at \(\theta=0\). The code implements this inversion and fits integrated weekly hazards. I ran the supplied 24-case low-rate recovery test. I also applied the current fitter to two noiseless gamma cohorts with different variances. After 40 quiet weeks, I multiplied one cohort’s individual hazard by 0.8 or 1.2 for the remaining 60 weeks. The true anchored cumulative ratios were 0.87610 and 1.12390. KCOR recovered both to numerical precision. This is a reason to keep the core algorithm. [Implementation][core] · [Solver recovery test][solver]

## Findings that affect validity

### 1. Mortality curvature identifies frailty only after the baseline law is imposed

For **any** observed cumulative hazard \(H\) and any chosen \(\theta\geq0\), the inversion above constructs a baseline that reproduces \(H\) exactly. The paper’s narrower identification result is correct. In a quiet interval with proportional survivor history and known Gompertz slope \(\gamma\), the instantaneous hazard obeys \(h'=\gamma h-\theta h^2\). Exact \(h\) and \(h'\) then determine \(\theta\). The scientific assumption is that the chosen baseline and exposure history describe these people during the fitting weeks. Agreement with the fitted curve on those same weeks offers limited evidence for that assumption. Also, \(Z=1\) is the mean frailty **within each cohort**. The two reference people can differ in underlying health. [Preprint, §§2.4.1–2.4.4][paper]

I tested the ambiguity directly. I generated 100 exact weekly intervals with \(G(t)=0.002[\exp(\gamma t)-1]/\gamma\), \(\gamma=0.085/52\), and observed cumulative hazards \(\log(1+4G)/4\) and \(G\). The fitter recovered variances 4 and effectively 0, and returned identical normalized curves to within \(6\times10^{-17}\). Exactly the same observations arise in two homogeneous cohorts whose actual hazards are \(G'/(1+4G)\) and \(G'\). In that explanation their true cumulative ratio is **0.720** at week 100, or **0.731** after anchoring at week four. KCOR returns **1.000**. Even perfect counts and a perfect quiet-window fit cannot distinguish these explanations. [Fitting and inversion code][core]

**Fix.** Keep the parametric identification proposition. Describe an empirical \(\hat\theta\) as the depletion attributed by the specified model. Support a stronger attribution with independent information about the baseline trend or with predictions in periods held out from fitting. Show observed survival alongside the normalized contrast. A more flexible frailty distribution alone would leave the ambiguity intact.

### 2. The Czech application uses future information to select people at enrollment

The Czech converter removes anyone with a disallowed product among the first four recorded doses **before** forming the enrollment cohorts. Someone who survives to receive such a product later can therefore be excluded at baseline, while someone who dies before they could receive it can remain. Freezing the dose group thereafter does not undo that selection. This affects the product-restricted S6 application. The archival age-shift controls and Table 8 predate the restriction. [Converter, product filter][filter] · [Supplement, §S6.1.1][supp]

I independently rebuilt the 2021-24 cohorts from the compressed registry. I reproduced the reported **363,033** exclusions attributable solely to product recorded in the enrollment week or later, including **354,604** people with no earlier dose among the first four. I then applied the same product restriction using only doses recorded **before** the enrollment week, kept the resulting dose cohorts fixed, and refit the same windows through 2024-16. The full-history reconstruction reproduced all seven published S6 anchored point estimates to displayed precision. [Registry data description][data] · [Eligibility audit][elig] · [S6 replay specification][s6]

| 2021-24 cohort, dose 2 versus dose 0 | Published full-history eligibility | Eligibility fixed at enrollment |
|---|---:|---:|
| All eligible ages, anchored KCOR | 1.1356 | 1.1181 |
| Ages 70–79, anchored KCOR | 1.3013 | 1.2789 |
| Ages 90–99, anchored KCOR | 1.0122 | 0.9971 |
| Ages 40–49, fitted dose-0 frailty variance | 63.87 | 37.75 |

The selection rule changes the fitted depletion substantially in some strata. It explains only part of the all-ages anchored departure from one in this comparison. These are paired **point sensitivities**. I did not produce new confidence intervals for their differences.

**Fix.** For a population defined at enrollment, use product history available by enrollment, refit, and bootstrap that population. Retain the full-history restriction as a separately labeled sensitivity analysis. Describe dose as **dose at enrollment** throughout follow-up, since people can receive later doses.

### 3. Recorded deaths collapse at the end of the Czech release

The converter extends the calendar to the latest recorded date. That date does not establish that deaths are complete through its week. In the archival age-shift workbook, summing the disjoint pseudo-doses within the inclusive all-status group gave **1,496 deaths among 2,243,928 people at risk in 2024-25**, **209 among 2,227,515 in 2024-40**, and **35 among 2,227,306 in 2024-41**. I found the same collapse independently in the product-restricted registry reconstruction. In the 2021-24 dose-0 cohort, weekly deaths fell from 581 to 19 between weeks 25 and 41 while the opening risk set stayed above 5.7 million. [Archived age-shift input][t8input] · [Converter, calendar construction][calendar] · [Supplement, §§S5.6 and S6.1.3][supp]

This is strong evidence against assuming complete terminal follow-up. The supplied counts do not identify the exact last complete week or the mechanism of the decline. Cumulative ratios can look stable during such a collapse because little new mortality enters either side. For example, the archived all-ages 2022-26 dose-2 curve moved only from 0.9992 on July 29 to 1.0009 on October 7. The issue bears directly on figures carried through October. It does not by itself invalidate the December 2022 Table 8 endpoint or the S6 table ending in April 2024. [Archived all-ages trajectory][curve]

**Fix.** Establish a death-complete administrative cutoff for this release and apply it to both cohorts. Until then, truncate or mark the terminal observations provisional and show sensitivity to an earlier cutoff. Resampling the recorded histories cannot recover unrecorded deaths.

### 4. The reference week, fitting weeks, and gap assumption can change the answer

**Anchoring changes the question.** Anchored KCOR is \(R(t)/R(t_0)\). If one normalized hazard is twice the other throughout follow-up, unanchored KCOR is 2 and anchored KCOR is 1. In my reconstruction of S6 ages 70–79, the endpoint dose-2/dose-0 observed cumulative hazard ratio was **0.469**, the normalized unanchored ratio was **0.336**, and the normalized reference ratio was **0.258**. Their quotient gives the published **1.301**. Thus 1.301 means the normalized ratio rose about 30% relative to its early value. It cannot be read as 30% higher cumulative mortality. Across the supplied Czech sensitivity grid, **15 of 27** comparisons had point estimates on both sides of one as the reference length and quiet-window start varied. [Preprint, §§2.1.1 and 2.8][paper] · [All 1,323 sensitivity cells][grid]

**The endpoint can depend on deaths recorded much later.** I reproduced all six primary Table 8 points and the first matched bootstrap draw for each enrollment. I then kept the counts, weights, anchor and endpoint fixed and restricted the frailty fit to data through the reporting week beginning December 26, 2022. For the 2022-06 enrollment, pseudo-dose 2 versus 0 changed from **1.0164 to 0.9350**, and 2 versus 1 from **1.0094 to 0.9225**. Only four designated quiet weeks were available by the endpoint, versus 26 additional quiet weeks afterward. The early fitting anchors for that enrollment also fell in a marked epidemic wave and entered the module-off fit. A retrospective fit is legitimate for the stated purpose. The later calibration materially changes what the earlier point measures. The Czech configuration also records that 2023 historically showed the “least vaccine harm.” The chronology is unknown, so those dates cannot serve as evidence of outcome-independent window selection. [Table 8 replay][t8] · [Czech configuration][yaml]

**The proportional gap fit assumes nonnegative excess exposure.** At re-entry, negative incremental offsets are clamped to zero. Protection during a gap can violate that restriction even if the gamma law is otherwise suitable. The Table 9 benefit control demonstrates the consequence. Its treated signed gap estimate was **−0.02274**, with bootstrap limits **[−0.04223, −0.00686]**. The paper correctly marks this result audit-only. In primary Table 8, 30 of 54 gap intervals were complete and none detected a deficit. The other 24 were unassessed. [Preprint, §§2.5 and 3.2][paper] · [Table 9 signed gaps][gaps]

**Fix.** Report the unanchored endpoint, reference ratio, and anchored endpoint together. State the last date used to fit every displayed curve. Use outcome-independent calibration dates for validation, and include a fit through the reporting date when the estimate is interpreted as of that date. Keep the current gap rule for applications that justify nonnegative excess. Where a protective gap is plausible, withhold that interpretation or test a signed excess while requiring the *total* hazard increment to remain nonnegative.

## What the validation and intervals support

| Evidence | Finding and implication |
|---|---|
| **Empirical age-shift control, Table 8** | I recomputed all 12 primary and forced-\(\alpha\) percentile intervals from the archived 999 draws per enrollment. All include one. The age groups have no known exact null trajectory, and the pooled statistic combines two vaccination subgroups with their inclusive group. The matched bootstrap preserves that overlap. It does not turn the statistic into a population-standardized contrast or establish equivalence. Every primary comparison had a contributing residual-screen flag in the point fit and in **999/999** draws. Numerical convergence is established here. Model adequacy remains unresolved. [Table 8 sources and diagnostics][analysis] · [Supplement, §S10][supp] |
| **Positive controls and Cox comparison** | I reproduced Table 9’s **0.834 [0.774, 0.897]** and **1.162 [1.087, 1.248]** from the draws. The generator multiplies the treated cohort’s **marginal** weekly hazard. These are directional checks, subject to the benefit-gap violation above. The Cox demonstration supplies KCOR with the generating frailty variances. It tests the inversion given those variances. Cox’s marginal survivor hazard summary can depart from one under a fixed-frailty null because its target differs. This comparison does not establish the superiority of an estimated KCOR. [Positive-control generator][pos] · [Preprint, §2.11.1 and Tables 7–9][paper] |
| **Sampling and misspecification** | I recalculated S9 coverage from the replicate records. It was 98/100 for gamma, 99/100 for lognormal, 94/100 for two-point, 92/100 for bimodal, and 96/100 for correlated gamma with cluster resampling. Those are encouraging results for the tested design. In S6, some constrained frailty intervals round to **[0.00, 0.00]**, while dose-2 frailty at ages 40–49 spans roughly **0–168**. Refitting the full statistic is appropriate for sampling uncertainty. A boundary pile-up does not establish absence of frailty, and pointwise intervals omit baseline-law, eligibility, and ascertainment uncertainty. [S9 replicate data][reps] · [Supplement, §§S6 and S9][supp] |
| **Optional nonlinear wave correction** | With a specified exponent, the supplied nonlinear recovery test passed at frailty variances 2, 20 and 99. I also verified the 300 archived S8 intervals. Coverage for the consistent nonlinear fit was 90/100 in the main design and 48/50 in the stress design. In the Czech localization exercise, both revised objectives minimized at **1.00** on the original grid and **0.70** on the wider grid, each time at the lower boundary. Aggregate weekly excess, unknown intervention intensity and changing survivor composition do not supply a reliable empirical exponent here. Keep the primary module off and label 1.18 as a forced sensitivity. Switching it off still leaves the proportional working assumption for wave-spanning contrasts. [Wave recovery test][wave] · [Wider-grid results][alpha] · [Supplement, §S8][supp] |

## Minor corrections and scope of the checks

The algorithm table and Czech YAML comments should say that the early rate **initializes** the current joint fit of \(k\) and \(\theta\). Label the reference as the **end of the fourth accumulating week after the two-week skip**. Keep historical estimator figures and the selected near-unity empirical illustration visibly labeled wherever they are used. The declarations should also distinguish the public record-level data processed to form and audit cohorts from the aggregated counts used by the fitter. These are documentation corrections. [Algorithm table and declarations][paper] · [Configuration comments][yaml] · [Illustration selection code][illustration]

I used the supplied tree, starting with its README and authoritative manuscript sources. The checks above include fresh fits, an independent reconstruction from the compressed Czech registry, and recalculation of archived intervals. I used the archive to verify the published percentile calculations and coverage counts rather than rerunning every bootstrap or simulation. All Python checks ran with bytecode writes disabled, and the supplied tree remained read-only.

**Priority:** correct enrollment eligibility and establish complete death follow-up before drawing substantive conclusions from the Czech application. Report the reference and calibration sensitivities beside the estimates. The evidence supports retaining the gamma inversion and the matched person-bootstrap machinery for the narrower descriptive question they answer.

[paper]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/documentation/preprint/paper.md>
[supp]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/documentation/preprint/supplement.md>
[core]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/code/KCOR.py:1012>
[solver]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/test/test_solver_scaling.py>
[filter]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/code/KCOR_CMR.py:482>
[calendar]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/code/KCOR_CMR.py:822>
[data]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/data/Czech/README.md>
[elig]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/eligibility/counts.json>
[s6]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/s6/replay.py>
[t8input]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/table8/input.xlsx>
[curve]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/s6-figures/trajectory--2.csv>
[grid]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/sensitivity/current/KCOR_SA_cells.csv>
[t8]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/table8/table8_bootstrap.py>
[yaml]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/data/Czech/Czech.yaml>
[gaps]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/gap_assessment/table9/table9-gap-diagnostics.csv>
[analysis]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/README.md>
[pos]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/test/positive_control/code/generate_positive_control.py:114>
[reps]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/misspecification/study/replicates.csv>
[wave]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/test/test_quadrature_wave_recovery.py>
[alpha]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/analysis/alpha/wider-grid-summary.csv>
[illustration]: <C:/Users/jasmi/AppData/Local/Temp/kc-study-r74an0b4/materials/code/generate_kcor_empirical_intuition_figure.py:107>