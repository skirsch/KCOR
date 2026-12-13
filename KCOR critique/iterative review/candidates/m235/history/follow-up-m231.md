# m231 follow-up to the m230 review

December 12, 2026. m231 follows m230 and applies the 17 approved corrections from Rounds 50–55, plus the proportional gap-boundary search correction. The frozen m230 review inputs are preserved. [Decision register](m230-review-decisions.md)

| Findings | Before | Change and rationale |
|---|---|---|
| 50.1, 52.5, 52.6, 53.2, 55.2, 55.3 | Blank rows or a rejected subtotal could still supply auxiliary counts or rates. | Validate the underlying histories and withhold dependent values from the first affected week. Preserve the valid history and independently valid groups. |
| 50.2, 50.3 | Marginal totals could conceal impossible subgroup histories, and the unknown-sex capacity could cover multiple shortfalls. | Check shared, comparable sex and comorbidity cells for the Table 8 inputs. Allocate the available unknown-sex capacity only once per comparable event or survivor cell. |
| 51.1, 54.1, 55.4, following 32.1 and 39.2 | A grid bracket could cross a change in the active gap constraint and miss a lower loss. | Evaluate the switches as candidates and refine the smooth pieces on either side under the existing objective. Both point and bootstrap fits use the corrected search. |
| 51.2 | Quadrature could miss a sharp transition in the optional wave integral. | Split and verify the integral around the transition before accepting an inverted exposure. |
| 51.3, 51.4, 52.2–52.4, 53.3, 54.2, 55.1 | The workbook could report a shifted enrollment, accept invalid source birth years or draw coverage, drop an explicitly selected population, or conflate membership and fitter warnings. | Use the dated producer sheet, validate literal birth years and the weekly calendar, preserve explicit groups, check source support in the draws, and count fit warnings independently. |
| 52.1 | The Table 8 description implied the baseline grouping used pre-enrollment doses only. | State the actual through-enrollment-week cutoff. The historical grouping rule is retained. |
| 53.1 | Japan2 dose dates could disappear with missing brand information, and unresolved records could enter fixed-cohort conversion. | Preserve dated events independently of manufacturer and reject invalid or unresolved event records. |
| 53.4–53.6 | A reference line was misidentified, the diagnostic example did not match a verified fit, and a supplement cross-reference pointed to the wrong figure. | Correct the Figure S1 labels, report the verified 2021-W24 dose-0 fit for the 1950–1959 cohort in S5.1, and point S4.2.2 to Figure S5. |

## Verification

- In the gap-boundary fixture, m230 selected the higher-loss solution and gave KCOR 0.974094. m231 gives 1.045023 at both tested search ceilings, 450 and 500. Its loss is 1.82274659 × 10⁻⁶, down from 1.83206844 × 10⁻⁶. This deterministic replay yields no confidence interval.
- For the extreme optional-wave fixture at α = 80, total corrected exposure is 1.55269137884, in agreement with independent integration. The α = 1.18 comparison also agrees.
- Thirteen focused repository tests passed. The targeted checks also exercised the Monte Carlo CLI, incomplete source histories, Table 8 subgroup feasibility, and the Japan2 converter.

The near-tie reporting rule is still open. Findings from Rounds 56–59 are outside this checkpoint’s approved scope.

## Matched Czech replays

- Table 8. All six point estimates and 95% intervals match m230 at four decimal places, with 999 person-bootstrap draws per enrollment. All six intervals include 1. The largest absolute change in a reported bound before rounding was 5.5e-10. Two subgroup-level gap-clamp flags changed among the 2022 draws. The comparison-level flags and contributors match m230.
- S6. All seven age rows at the default skip and the 14 alternative-skip rows match m230 at three decimal places. The same draw with no dose-2 deaths in the four reference weeks leaves the ages 40-49 zero-skip interval unavailable. The largest absolute change in an available bound before rounding was 1.3e-8.

## Round 55.4 bootstrap follow-up

December 12, 2026. The original synthetic example gives anchored KCOR **1.0450 [0.6423, 1.3429]** with a 95% percentile interval from 999 fixed-size person-bootstrap draws. Each arm starts with 5,000 people. Each replicate independently resamples the death-week or survivor outcome within each arm, refits both arms using m231 with waves off, and contributes the KCOR from the production-selected fits once. All 999 draws returned finite KCOR and `ok` for both fits. The bootstrap median was 0.9739 and 541 draws were below 1. Seed 55104.

| Scope | Zero gap offset wins | Positive gap offset wins |
|---|---:|---:|
| All 999 draws | 408 | 591 |
| 219 draws with a detected interior minimum on both sides | 104 | 115 |

The second row uses a numerical scan of the numerator's loss at 0.25 variance increments, augmented by the selected variance and the exact offset switch. The scan has no influence on the refits. The branch counts are conditional on this synthetic history and describe the offset choice in the numerator. The percentile interval already reflects both branches. A new warning threshold is still open. The follow-up does not change the fitter or manuscript.

[Replay script](<../../../../work/kcor-m231-revision/gap_bootstrap.py>) | [Summary](<../../../../work/kcor-m231-revision/gap-bootstrap-summary.json>) | [All draws](<../../../../work/kcor-m231-revision/gap-bootstrap-draws.csv>)

## Deliverables

- [Clean paper](<../../../../work/kcor-review-candidates/m231/documentation/preprint/paper.pdf>)
- [Redline of changed passages](<../../../../work/kcor-review-candidates/m231/documentation/preprint/KCOR-redline.pdf>)
- [Matched Czech results, provenance and evidence](<../../../../work/kcor-review-candidates/m231/analysis/m231_matched/README.md>)
- [Checkpoint manifest](m231-manifest.json)
