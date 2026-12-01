# Round 4 of the analyst-supplied wave-exponent edition

One fresh GPT-6.2 Astra reviewer at xhigh reasoning effort received the frozen m197 scientific edition. Earlier reports, conversations, redlines and change lists were withheld.

> Examine KCOR closely. What, if anything, is wrong that matters to the validity of the method or its results, and how would you fix it? Distinguish substantive flaws from minor corrections, and do not propose unnecessary redesigns.

[Frozen input inventory](input-manifest.json) · [Original blind review](blind-current.md)

| ID | Evidence | Proposed fix and relation to earlier work |
|---|---|---|
| 4.1 | The Czech figures run through 2024-W41. In the known-age dose 0, 2 and 3 series, records show 1,508 weekly deaths in W25, 210 in W40 and 36 in W41, with nearly 8 million still at risk. The report compares pointwise intervals at W25 and W41. | Returns to the late-2024 recording artifact discussed in the earlier series. Establish the last complete mortality week and trim the affected figures there. Mark the late tail as provisional if a completeness cutoff cannot be verified. Table 8 and its last fitting window precede this tail. |
| 4.2 | A marked wave **within** the fitting history at α = 1 suppresses the signed diagnostic for a distinct, unmarked gap. The reviewer found a gap interval of [−0.025350, −0.024817] using the proportional diagnostic. | Keep the proportional assessment for unmarked gaps at α = 1. This differs from Round 3’s case of a marked wave **after** all fitting weeks. |
| 4.3 | SI S4.3 claims recovery of timing and stability outside the injection window. Under the generator's marginal-hazard injection, gamma-inverted increments remain 2.21% higher for simulated harm and 2.16% lower for simulated benefit after that window. | Limit the claim to the endpoint direction tested by Table 9. This is a specific wording error within the previously discussed scope of the positive control. |
| 4.4 | The Czech sensitivity example omits the requested deficit-week counts. The reviewer found 0 of 24 marked weeks below the fitted conditional baseline in both cohorts at α = 1.00 and 1.18. | Report the counts and final quiet fitting week, 2024-W14, beside the week-52 contrast. The fit uses quiet weeks after the June 2022 endpoint. |

The reviewer reproduced the Czech sensitivity points at α = 1.00 and 1.18.

## Corrections in m198

- **4.1.** The [Czech source catalog](https://www.nzip.cz/data/2135-covid-19-prehled-populace) lists coverage through August 31, 2024, partway through ISO week 35. A mortality-specific completeness week could not be verified for the archived extract. The two age-shift figures and four S6 trajectories now stop at ISO week 34. They shade ISO weeks 26–34 as provisional and withhold endpoint interpretation in that segment. This is a display boundary based on nominal coverage. The existing points and intervals were replotted from their archives. [Age-shift plotter](../../../candidates/m200/overlay/analysis/age_shift/plot.py) · [S6 plotter](../../../candidates/m200/overlay/analysis/s6-figures/plot.py)
- **4.2.** The α = 1 branch reports the proportional signed diagnostic on gaps containing no marked weeks, using the matched fitting rows. The regression exercises this branch with a point fit and 19 person resamples. It also checks the nonlinear diagnostic remains unavailable in that synthetic case. [Regression checks](../../../candidates/m200/overlay/test/test_round3_wave_diagnostics.py)
- **4.3.** Supplement §S4.3 limits Table 9 to the direction of the anchored week-80 response to the marginal hazard injection.
- **4.4.** Section 3.4 reports zero of 24 marked weeks below the fitted conditional baseline for each cohort at both α = 1.00 and 1.18, and records the last quiet fitting week, 2024-W14.
