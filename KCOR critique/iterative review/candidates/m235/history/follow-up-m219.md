# m219 — 19.1 quiet-window shape diagnostic

2026-12-11. Parent [m218](follow-up-m218.md). The user approved the correction after asking that the diagnostic preserve its purpose.

Section 2.6.2 describes a check of the **observed normalized trajectory** against the fitted cumulative Gompertz curve within each designated quiet window. The check is descriptive. The old workbook supplied the narrower frailty-fit week list, so the four opening calibration weeks were excluded even if designated quiet. Matching four-week survival leaves within-period deviations possible. [Original finding and controlled mortality histories](19/adjudication.md#191-shape-deviations-during-calibration).

The report now uses the designated quiet weeks after stabilization, including eligible opening calibration weeks. Active marked wave weeks and weeks without an observed risk set are excluded. The ordinary per-age and direct all-ages reports follow the same rule. Each contiguous window still uses its own entry as the origin. The section now explicitly says opening calibration weeks are checked when they are designated quiet. The existing calibration and frailty fit, weekly residual screen, normalized curves, anchoring and uncertainty calculations are preserved.

In the review fixture, the affected report previously checked 7 weeks and showed a maximum deviation of 0.00000005149. It now checks 11 and reports 0.01383510, detecting the deviation in the opening weeks. The test also checks the direct aggregate, the exclusion of an active marked wave and the handling of nonquiet, skipped and exhausted weeks.

## Verification

- Before and after workbook replays matched all 39 KCOR rows, normalized trajectories, fitted parameters, fit statuses and binomial residual outputs exactly in each of the proportional and forced proportional-wave cases. The shape report alone changes. In the wave case it covers weeks 2–7 and 10–12, omitting the marked weeks 8–9.
- The Czech 2021-W24, 1940–1949, dose 2 versus 0, end-of-2022 replay gave 1.1310805069 [1.0433915196, 1.2309199694]. The point summary and all 999 matched bootstrap draws are byte-identical to the prior replay.
- All 18 targeted tests passed, including the three new checks. The sole pytest warning is the existing invalid-escape warning in the KCOR module docstring. The clean PDF and redline were rendered and checked. The redline links the new sentence to 19.1.

**Disposition.** Implemented locally. Independent confirmation pending. 15.2 and 15.6 remain open in this batch.

[Evidence](m219-verification/) · [Clean PDF](../../../../work/kcor-review-candidates/m219/documentation/preprint/paper.pdf) · [Linked redline](../../../../work/kcor-review-candidates/m219/documentation/preprint/KCOR-redline.pdf) · [Manifest](m219-manifest.json).


See [m220](follow-up-m220.md) for the implementation of 15.2.
