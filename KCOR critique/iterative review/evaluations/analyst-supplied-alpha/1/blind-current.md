# Independent scientific review of KCOR

The proportional gamma-frailty inversion is correct. With a known Gompertz slope and proportional survivor history, the quiet-period identity $h'=\gamma h-\theta h^2$ also identifies the variance in the exact working model. I found consequential limits to the evidence for depletion adjustment under other frailty distributions, a mismatch between the stated and fitted wave models, and a measurable effect of using future vaccination information to define the Czech cohorts. The proportional estimator can be retained with a narrower interpretation of its validation.

## Substantive findings

### 1. At high frailty heterogeneity the fitted adjustment can create a large contrast under a known null

SI S9 reports generally good performance for variances 1.0 and 0.3 and one two-point example with variances 31 and 0.3 in which KCOR was 1.271. The latter result deserves more prominence. I used the supplied S9 two-point survival law, baseline of 0.002 per week, annual Gompertz slope 0.085, 120 weeks, the same skip, anchor and quiet weeks, and the current fitter. Both arms share the individual baseline. After rebasing, any change in mean surviving frailty acts as a constant within-arm scale and cancels in the anchored reference-frailty contrast. Its target is 1.

| Starting variances | Anchored KCOR from expected counts | Expected 120-week mortality in the first arm |
|---|---:|---:|
| 1 and 0.3 | 1.00008 | 20.68% |
| 31 and 0.3 | 1.32335 | 7.08% |

For the second row I then drew 200 independent pairs of 100,000-person multinomial death histories using NumPy generator seed 271828 and the frozen `analysis/misspecification/misspecification_study.py` functions `probabilities` and `pair(..., point=True)`. Mean KCOR was 1.3202, with Monte Carlo SE 0.0046. Every point fit was numerically accepted. In 59 of the 200 datasets neither arm triggered the weekly death-count residual flag. The mean in those 59 was 1.3088. These counts concern that particular screen. I did not test every diagnostic in the manuscript or estimate repeated-sample interval coverage in this extension.

The discrepancy already exists with noiseless counts. More precise measurement of the same mortality curve does not remove it. Calling this a “higher-mortality extension” also directs attention to the wrong variable. At the same baseline rate, the higher heterogeneity *decreases* first-arm mortality over follow-up. Place the deterministic result alongside the favorable comparisons in §3.3.1, identify the altered variance and frailty shape, and qualify the failure-signaling language in §§3 and 6. S6 has some large fitted effective variances, but this experiment alone cannot determine the direction or size of distortion in the Czech results.

### 2. The optional wave analysis fits different exposure histories to cohorts described as sharing one intensity

Section 2.7.1 writes the instantaneous wave component as $A(t)E_d[Z^\alpha\mid t]$ with common $A(t)$. This implies common integrated wave exposure over the same calendar window. Section 2.7.3 and `code/kcor_survivor.py` instead reconstruct a separate nonnegative wave increment from each cohort's observed deaths. This works as a cohort-specific decomposition. The reported KCOR sensitivity can then reflect differences in attributed wave exposure as well as differences in survivor frailty. In particular, the cancellation in §2.7.1 requires a restriction absent from the numerical fit. Each cohort also defines unit frailty relative to its own mean, so common external conditions alone do not ensure equal absolute wave hazard at those reference values.

For the actual §3.4 comparison of dose 2 and dose 0 among 1950–1959 births, I refitted the two histories through the specified quiet windows and extracted `post_wave_exposure` for 2021-W41 through 2022-W12. At $\alpha=1.18$, total exposure was **0.005423 for dose 0 and 0.001161 for dose 2**. Neither point fit had a deficit week. The difference was 0.004262. A conditional 95% percentile interval was 0.00363–0.00490 using the first 199 matched draws of the worked example, its stored dose-0 fits, fresh dose-2 fits and the same weekly inversion. Fresh dose-0 checks at draws 0, 99 and 198 reproduced the archived parameters. The dose-2 fit carries the manuscript's residual flag. These calculations establish a mismatch within the fitted decomposition. They do not measure actual infection pressure in either group.

The smallest fix is to write the implemented model with $A_d(t)$, report reconstructed wave totals and deficits for the worked comparison, and present the common-intensity cancellation as a special case requiring separate evidence. If the scientific interpretation specifically requires common intensity, check that restriction before using it in an interpretation. No change to module-off KCOR follows from this issue.

### 3. Future product eligibility changes the Czech S6 fit, especially the fitted frailty variance

SI S6.1.1 discloses that the converter excludes a person with a disqualifying product anywhere among their first four doses, including after enrollment. To receive a later product a person must survive until receipt. This can selectively remove early survivors from an enrollment group even though the dose-group assignment itself is frozen.

I rebuilt the 2021-W24 histories from the supplied national registry gzip. I kept the known-birth-year restriction, infection-record and date-consistency rules, start-of-week dose assignment, calendar, reference and S6 proportional fitter. The complete-history product rule reproduced all seven published point estimates to the precision of the archived JSON. I then applied exactly the same product rule only to doses dated strictly before the enrollment week.

| Age in 2024 | Full-history eligibility, anchored KCOR | Enrollment-time eligibility, anchored KCOR | Dose-0 fitted variance, full history → enrollment time |
|---|---:|---:|---:|
| All known ages | 1.103 | 1.088 | 31.38 → 26.63 |
| 40–49 | 1.507 | 1.487 | 63.87 → 37.75 |
| 50–59 | 1.228 | 1.207 | 26.82 → 15.91 |
| 60–69 | 1.295 | 1.279 | 11.47 → 8.37 |
| 70–79 | 1.301 | 1.279 | 5.16 → 4.39 |
| 80–89 | 1.204 | 1.180 | 1.70 → 1.48 |
| 90–99 | 1.012 | 0.997 | 0.51 → 0.44 |

The alternative adds 354,604 known-age dose-0 and 4,851 dose-2 records. In 399 paired person-bootstrap draws stratified by five-year birth group, dose and original versus newly eligible status (seed 314159), the pooled change was −0.0151 with percentile interval −0.0199 to −0.0100. The alternative pooled interval was 1.036–1.144 under this resampling design. The oldest group's original published interval includes 1, so its point moving across 1 supplies little evidence about direction. These results quantify sensitivity to one eligibility choice, with modest changes in the anchored estimates and larger changes in several fitted variances. They do not establish a mortality effect of vaccination.

Use enrollment-time eligibility for an illustration intended to represent cohorts defined at enrollment, or retain the historical population and include the alternative in S6. The age-shift controls use a different extract and require no correction on these grounds. The reconstruction is reproducible by tabulating enrollment counts and deaths by ISO week, five-year birth group and starting dose, then passing opening risk sets and deaths to `analysis/solver_scaling/s6_replay.py::estimate` with the original S6 weeks.

### 4. The current positive controls establish direction in particular constructed histories

In §3.2 and SI S3 the injected multiplier acts on the *marginal hazard among survivors*. The generator resets that hazard to its original time path after the effect window. A multiplier applied at fixed individual frailty changes the surviving population and generally changes subsequent marginal hazards as well. Table 9’s expected direction is a reasonable check for its construction. It supplies no known magnitude against which to assess recovery of the individual reference-frailty contrast. The benefit row also violates the gap assumption, as the paper correctly reports. Under identical skip and anchor settings the archived raw anchored ratios already point in the injected directions, 0.822 for benefit and 1.113 for harm, versus fitted 0.834 and 1.162.

A short known-target control would address the validation claim in §§1.5 and 6. I checked the current fitter with exact gamma–Gompertz expected deaths, weekly initial rate 0.002, annual slope 0.085, rebased variances 0.5 and 2, quiet weeks 0–17 and 26–47, and an individual-level multiplier in the second arm on weeks 50–99. Anchoring at the end of week index 3, evaluating at the end of index 99, and using multipliers 0.8, 1 and 1.2 gave analytical targets **0.895916, 1 and 1.104084**. All three fitted answers agreed within rounding. This verifies noiseless recovery in one in-model setting. A sampling or coverage claim would require independent datasets. Either add such a compact control or limit the existing claim to direction under the stated injection.

## Other limits and minor corrections

- The empirical age-shift comparisons do not have a known null target. Proportional underlying trajectories are an additional assumption. Table 8 also uses overlapping groups, later quiet weeks, and has a contributing residual flag in every primary point comparison. The manuscript discloses these issues. That supports its descriptive-audit interpretation, and does not establish out-of-sample model adequacy or equivalence.
- The person bootstrap propagates sampling variation for a particular fit, quiet-window specification and supplied exponent. The sensitivity and negative-control results above concern assumptions outside that variation. Degenerate frailty percentile intervals at the boundary also deserve the caution already given in S6.
- Section 5.2 reports six flagged S6 fits. The S6 diagnostic table has **five of 14**. In §2.1.3 replace “excluded from normalization” for epidemic-wave periods with the intended description of exclusion from baseline fitting. Sections 2.6–2.7 apply the inversion across the trajectory.
- Label the Table 7 KCOR column as using the generating frailty variance. Section 2.11.1 already explains this, but the table can be read independently. The comparison illustrates the different marginal and reference-frailty targets.

I read the frozen manuscript and supplement, checked the relevant generators, fitter and validation outputs, and ran the independent reconstructions described above. I did not rerun every historical figure, the complete Table 8 bootstrap, or all archived simulation grids. The empirical and simulated findings warrant targeted changes to the scientific claims and reporting. They do not invalidate the proportional inversion under its stated law.
