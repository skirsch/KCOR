# Round 3 of the analyst-supplied wave-exponent edition

One fresh GPT-6.2 Astra reviewer at xhigh reasoning effort received the frozen m196 scientific edition. Earlier reports, conversations, redlines and change lists were withheld.

> Examine KCOR closely. What, if anything, is wrong that matters to the validity of the method or its results, and how would you fix it? Distinguish substantive flaws from minor corrections, and do not propose unnecessary redesigns.

[Frozen input inventory](input-manifest.json) · [Original blind review](blind-current.md)

## Objections

| ID | Problem | Smallest fix |
|---|---|---|
| 3.1 | A marked wave after the last fitting week can change an earlier signed gap diagnostic from a confirmed deficit to unassessed. The reviewer reproduced this on 99 matched draws. | Use the proportional fitting and diagnostic route when the wave follows every eligible fitting week. Apply the supplied wave law during inversion as configured. |
| 3.2 | Section 3.3.2 gives the ratio of underlying baselines as 1. The added deaths also change the generating reference-frailty all-cause ratio. For the reported dynamic example, the reviewer's generator-based benchmark changes from 0.790 to 2.202 when moving the reference from week five to week four. | Report the generating all-cause benchmark beside each fitted mean used to interpret bias. Keep the baseline-only benchmark identified as such. |
| 3.3 | An active wave configuration accepts a start after its end, leading to an empty mask and proportional fitting. | Reject reversed dates. |
| 3.4 | The §3.4 intervals condition on the cohort counts after the two-week skip. The worked example does not state this beside the intervals. | Add the conditioning statement. |
| 3.5 | The exact hazard-scaling identity in §2.4.4 needs its proportional gamma scope stated explicitly. | State the scope where the identity is presented. |

The reviewer reproduced the Czech week-52 point estimates at α = 1.00, 1.18 and 1.40 and recomputed the reported intervals from stored draws. The Czech estimates and removal of exponent estimation from the main paper raised no new objection in this review.

## Corrections in m197

- **3.1 and 3.3.** The late-wave fit preserves proportional gap diagnostics. The active configuration rejects reversed dates. Tests compare fits and signed offsets across 99 matched draws, exercise a wave between fitting windows, and check a valid one-week wave. [Regression checks](../../../candidates/m200/overlay/test/test_round3_wave_diagnostics.py)
- **3.2.** Section 3.3.2 gives the generating reference-frailty all-cause benchmark alongside the fitted means. The original Monte Carlo means remain the fitted results. [Benchmark replay](../../../candidates/m200/overlay/analysis/contamination/generating_benchmark.py) · [Full benchmark grid](../../../candidates/m200/overlay/analysis/contamination/generating-targets.csv)
- **3.4 and 3.5.** Sections 3.4 and 2.4.4 explicitly state the post-skip bootstrap conditioning and the proportional gamma scope of hazard scaling. The redline links all three manuscript corrections to their objection IDs.
