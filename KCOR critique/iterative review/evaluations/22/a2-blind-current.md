# Independent scientific review of KCOR

> Examine KCOR closely. What, if anything, is wrong that matters to the validity of the method or its results, and how would you fix it? Distinguish substantive flaws from minor corrections, and do not propose unnecessary redesigns.

The proportional gamma inversion and the quiet-interval identification identity are correct under the stated model. The principal issue I found is a mismatch between the designated primary quantity and the empirical results and validation most readers will see. It changes the direction of the apparent comparison in the worked example. I also found an avoidable loss of bootstrap intervals in the ordinary implementation. I reproduced the six reported proportional Table 8 point estimates.

## Substantive findings

**1. Show the primary estimand in the empirical application and distinguish the evidence for each estimand.** Sections 1.6, 2.1.1 and 2.8 define primary KCOR as the ratio of the two normalized cumulative hazards. S6 reports fitted frailties and the *anchored* ratio. Its other table gives observed hazards before normalization, with the dose order reversed. Neither table gives the primary normalized ratio or the ratio at the reference week. In every displayed age band the endpoint normalized cumulative hazard for dose 2 is lower than for dose 0, although every displayed anchored ratio is above one.

I reconstructed the following values for Czech 2021-24 through week 2024-16 using the full-precision observed post-skip hazards in `analysis/s6/results.json`, the applied point frailties in `analysis/gap_assessment/s6/s6-all-window.json` and the proportional inversion in §2.6. The reference ratio is the endpoint ratio divided by the full-precision archived anchored value. All columns use dose 2 over dose 0.

| Age in 2024 | Normalized ratio at endpoint | Normalized ratio at reference | Anchored endpoint ratio |
|---|---:|---:|---:|
| 40–49 | 0.766 | 0.508 | 1.507 |
| 50–59 | 0.520 | 0.424 | 1.228 |
| 60–69 | 0.388 | 0.299 | 1.295 |
| 70–79 | 0.336 | 0.258 | 1.301 |
| 80–89 | 0.415 | 0.345 | 1.204 |
| 90–99 | 0.545 | 0.538 | 1.012 |
| Eligible all ages | 2.668 | 2.349 | 1.136 |

For example, at ages 60–69 the ratio rose from approximately 0.299 to 0.388. Calling the 1.295 an excess of normalized cumulative mortality for dose 2 would reverse the actual endpoint ordering. The paper correctly labels the column as anchored. The concern is the omission of the primary result in precisely the example where the distinction has observable consequences. The direct all-ages fit is a separate population comparison with different age compositions across doses.

Add the unanchored endpoint and reference point beside the anchored estimate, use consistent dose order, and use the corresponding directly refitted intervals if presenting uncertainty. Division of marginal interval endpoints cannot provide that uncertainty. Retain the existing diagnostic qualifications. The validation distinction also matters. S9 evaluates the ratio of two endpoint-to-reference growth factors (`analysis/misspecification/misspecification_study.py`, functions `fit` and `pair`). Its empirical coverages of 92–99% by scenario apply to that anchored statistic. Any persistent multiplicative difference in the normalized levels disappears in the growth factors. Identify which findings actually validate level recovery or uncertainty for the primary ratio. For a coverage claim about it, save the unanchored endpoint from the same simulation and refits and compare it to the known *post-skip* reference-frailty target. Otherwise specify the scope of the validation. Both statistics already exist in the ordinary implementation.

**2. An excluded dose can erase uncertainty for every analyzed group on an ordinary enrollment sheet.** `code/KCOR.py` lines 6498–6512 restrict the point analysis to its configured dose range before component validation. `code/bootstrap_reporting.py` lines 279–287 hand the entire original sheet to `histories`. Lines 34–41 reject the whole sheet for any invalid disjoint component. I reproduced this in memory with 12 weekly records per dose, a 1950 birth group, opening risk 500 and two deaths per week. Histories for doses 0 and 2 reconstructed correctly. Adding a dose 4 with one extra nondeath loss after week five made the same call raise a component-history error. For the ordinary 2021-24 configuration dose 4 lies beyond the largest requested dose (2). Its history has no role in the analyzed trajectories. A reader gets blank intervals, with the reason in the log. The problem is loss of valid output. The supplied source-history checks report no invalid groups in the examined published inputs.

Apply the point analysis's dose selection before preparing bootstrap histories, while keeping all age, sex and comorbidity components needed for each included population. Verify that adding an unused malformed dose preserves the estimates and intervals for selected comparisons. Continue rejecting invalid components of populations actually used.

## Minor corrections

- In S6, apply the boundary-pileup annotation to all affected variance intervals. The three dose-2 rows for ages 70–99 display ordinary-looking `0.00 [0.00, 0.00]`. The archived summary has **999/999** raw estimates below 0.000001 in each, compared with 991/999 and 979/999 for the two younger rows marked “Boundary”. The general warning in the footnote is correct. Make its applicability to all five rows visible.
- Label the Table 8 reporting date explicitly as the date at which cumulative hazard is evaluated in a retrospective fit. The declared estimation windows include parts of 2023 and 2024, after the December 2022 reporting date. The fitted contrast uses later mortality information. This is consistent with the retrospective purpose.
- The introduction's Box 1 says KCOR “equates cohorts based on how they die in aggregate.” The method fits separate models and evaluates each at its own mean-one reference frailty. Replace “equates” with a description of that operation. The more careful statement already appears in Box 2.

## Limits already acknowledged

A known Gompertz slope and proportional survivor history yield the quiet-window identity from §2.4.4. A well-fitting alternative background trajectory can produce the same marginal data. The cumulative inversion preserves cohort-specific reference levels, and the post-skip reference populations may differ. These restrictions are stated and support the descriptive scope.

The age-shift construction removes a treatment assignment contrast but does not assign a known true age contrast. I refit the nine component cells in each of the two Table 8 enrollments from `analysis/table8/input.xlsx`, with the optional module off, configured quiet weeks, four early fitting anchors, and the four-week empirical weights. The six values at the configured annual slope of 0.085 reproduce the published core column to four decimals. For 2021-24, refitting at slopes 0.065, 0.085 and 0.105 gave 2/0 points of 1.03802, 1.04560 and 1.04588. The corresponding 2022-06 points were 1.01644, 1.01642 and 1.01639. This checks slope sensitivity for these particular points. All primary comparisons had a contributing residual-screen flag. The diagnostic archive confirms 30 complete and 24 unassessed gap intervals. Numerical agreement and intervals covering one do not establish model adequacy or equivalence.

S6 states that product-based eligibility uses events after enrollment and reports the counts affected. The dose-0 population in particular can be selected according to later survival and product use. Its contrasts describe the retrospectively selected population. An enrollment-time eligibility sensitivity would be needed to extend that interpretation to a baseline-defined registry population. The analysis can stand as an illustration with the existing qualification. The optional wave exponent was not identified in the Czech data, and its weekly localization approximation lacks validation under the full survivor law. The forced exponent remains an assumption-dependent sensitivity.

## Provenance

I reviewed the supplied `work/kcor-review-candidates/m185` edition in isolation. Evidence included the manuscript and supplement, `code/KCOR.py`, `code/fixed_cohort_history.py`, `code/bootstrap_reporting.py`, `code/kcor_survivor.py`, the Czech configuration, the Table 8 input and matched interval/gap summaries, the S6 full-precision summaries and gap counts, and the S9 generator and summary. Checks comprised the limited point refits and arithmetic above, counts from stored diagnostic files, and the in-memory history example. I did not regenerate the large bootstrap experiments or estimate a treatment effect.

SHA-256 identifiers are `2b3e664536408fe58f426c923592db7531e5d18379e375cd7e0dfcc1f83bca37` for the paper, `032f8d32ef66cbf12d9ff709a4703194c74961686539341ff7918919bb225460` for the supplement, `0d6217a12000531f1ef45462d60fcd4f15c74d4972af303aa5d38b362fe32e64` for `code/KCOR.py`, and `a18dbfad2cc8d4ad9fe325ac75a748be486c10a20548f8ae164292d3f925836f` for the Table 8 input.
