# KCOR independent methods review

The conditional method is coherent. Under proportional mean-one gamma frailty and a correctly specified quiet-period Gompertz slope, the population hazard identifies the working variance, and the cumulative inversion recovers the reference-frailty hazard. The main unresolved empirical issue I found is the sensitivity of the Czech worked example to the two-week stabilization choice. It materially changes some reported point estimates. The optional wave-exponent calculation in §3.4 reproduces.

## Substantive objection

1. **The manuscript says it evaluated stabilization-skip sensitivity, but the reported Czech analyses vary a different setting.** Main §2.7 says the skip is evaluated by sensitivity analysis, SI S4.4 says skip weeks were perturbed, and main §5.2 describes shorter or zero skips as addressing the exclusion of acute mortality. The empirical grid in S4.4 varies the length of the anchoring period and the quiet-window start. The S6 window-omission runner holds the skip fixed. The separate script `test/sim_grid/code/generate_skip_weeks_sensitivity.py` uses a synthetic cohort and an earlier single-window fitter.

   I refitted the 2021-W24 dose-2 versus dose-0 comparison from `data/Czech/KCOR_CMR.xlsx`, through 2024-W16. I used the S6 known-birth-year population, original calendar quiet windows, four early fitting weeks, annual slope 0.085 and module-off joint fitter. For each skip I anchored at the end of the fourth accumulating week, as in the published definition. The two-week column independently reproduces the published results.

   | S6 population | Skip 0 weeks | Skip 1 week | Skip 2 weeks | Skip 3 weeks | Skip 4 weeks |
   |---|---:|---:|---:|---:|---:|
   | All known birth years | 1.179 | 1.117 | 1.103 | 1.051 | 1.020 |
   | Ages 40–49 in 2024 | 2.044 | 1.857 | 1.507 | 1.242 | 0.991 |
   | Ages 70–79 in 2024 | 1.472 | 1.324 | 1.301 | 1.204 | 1.109 |

   These are point sensitivities. Changing the skip changes the survivor population at the origin, the deaths accumulated and the calendar reference week. At ages 40–49, the direction relative to one changes across these specifications. The two-week estimate itself is correctly calculated, and its published interval already includes one. **Smallest fix.** Add the short skip-sensitivity table to S6, identify which time origin and reference each column uses, and limit any robustness claim to the settings evaluated. An acute-effect analysis would answer a different question and is unnecessary for the stated descriptive estimand.

## Minor reporting corrections

2. **Specify the population of the §3.4 exponent example.** That section identifies the birth bands and enrollment but omits the full-history product eligibility rule. Section 3.1.2 distinguishes the unrestricted archived age-shift data from the restricted S6 data. The §3.4 replay, `analysis/alpha/czech-w24-example/replay.py` and `contrast_intervals.py`, reads the same product-restricted workbook as S6. Eligibility can therefore depend on a vaccine received after enrollment. The S6 pooled product-rule sensitivity is evidence that this distinction can matter, although it does not measure the effect on the §3.4 age-specific estimate. **Smallest fix.** Add one sentence identifying the extract and referencing S6.1.1 for its eligibility rule.

3. **Identify the source of randomness in the Table 9 intervals.** Main §3.2 and the Table 9 caption report that both 95% intervals exclude one. The caption mentions rounded counts. In `test/positive_control/code/generate_positive_control.py`, the generator sets weekly deaths equal to their expectation and truncates the two sex-specific count columns to integers. The 999 draws in `analysis/positive_control/replay.py` then sample reconstructed histories from those fixed counts. The endpoint directions are a valid check on those two constructed datasets. The exclusion of one describes the resampling experiment and supplies no repeated-dataset evidence about power or coverage. **Smallest fix.** Describe the table inputs as deterministic expected counts rounded to integers, and the intervals as conditional on the resulting synthetic histories. Keep the estimates and the benefit-row gap warning.

## Checks that passed

- In an independent noiseless 120-week proportional test I used weekly baseline rate 0.002, annual slope 0.085, frailty variance 2.5, three separated quiet windows and two positive cumulative exposure increments. The current fitter recovered 0.0020000000000000005 and 2.499999999999997. Maximum absolute error in the inverted trajectory was below 2 × 10⁻¹⁶. The fixed-slope Riccati identity in §2.4.4 follows from the same survival law. Its applicability is explicitly conditional on the baseline and frailty assumptions.
- For §3.4 I reconstructed weekly death histories from the registry workbook and refitted both dose groups. Anchored week-52 KCOR was 1.3061735, 1.3703781 and 1.4390482 at exponents 1.00, 1.18 and 1.40. The corresponding unanchored endpoint ratios were 0.30271, 0.31762 and 0.33357. Thus “above one” correctly describes growth relative to the early reference. The dose-2 residual screen flagged each fit. The 999 archived matched draws give the stated conditional intervals at 1.00 and 1.18 and the paired change interval [0.05573, 0.07503]. I checked those percentiles from the draws, without generating 999 new datasets.
- The age-shift control has no known exact target, Table 8 flags the model discrepancy in the contributing fits, and S9 shows that frailty-law misspecification can escape a residual screen. The paper already discloses these limits. They restrict empirical interpretation without invalidating the conditional inversion or requiring a new estimator.
