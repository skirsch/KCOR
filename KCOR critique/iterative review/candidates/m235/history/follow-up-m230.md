# m230 · Straightforward findings through Round 40

December 12, 2026. Parent [m229](follow-up-m229.md). [Original review register](eight-round-m229.md) · [Round 40 adjudication](40/adjudication.md) · [Change manifest](m230-manifest.json).

| Finding | Before | Correction and reason |
|---|---|---|
| 32.2, 32.3 | A mixed-format batch could drop deaths, and the dose pivot alone stripped ID whitespace. | Parse recorded deaths individually and reject invalid nonempty dates. Use the same source ID for demographic, dose and death records so they join consistently. |
| 32.4 | A decedent could transfer to a next-week risk set before enrollment. | Require survival through the transition week. The enrollment reset retains its own population definition. |
| 33.2, 40.5 | The ordinary reader rebuilt a missing redundant younger subtotal, while a dedicated Monte Carlo draw lost the comparison. | Apply the same disjoint reconstruction to each dedicated draw. Preserve the rule that an interval requires all planned draws. |
| 33.3, 39.3 | An age label or top-dose cap could disappear from the Monte Carlo output. | Carry the actual population label into the log and identify capped arms in the standalone workbook and fit diagnostics. |
| 34.1, 40.1, 40.4 | Entirely absent opening donor histories could escape validation. Invalid total rows could displace valid weeks in the weighting window. | Enumerate expected donor histories before checking opening rows, and use the same four enrollment-relative dates for validation and weights. |
| 35.1, 39.1 | A better minimum in the last interval could be missed when another grid point had lower sampled loss. | Refine any improving endpoint interval and keep the lowest candidate under the existing objective. |
| 35.3, 35.A1 | Week-200 deaths could be dropped, and an out-of-window event could break numeric assignment. | Count week-200 deaths explicitly and preserve numeric missing values for out-of-window events. |
| 36.2 | Manufacturer histories could reconcile in aggregate while individual histories ended early or gained members. | Validate the separate histories before using their reconciled counts for estimation and bootstrap. |
| 38.1 | A valid same-dose control depended on the existence of at least one unrelated cross-dose comparison. | Enumerate controls from per-dose histories and handle empty cross-dose bootstrap arrays. |
| 38.2–38.4 | Sensitivity exports omitted age coverage or wave deficit counts. A pooled summary could lose a contributor's fit status. | Carry existing coverage and deficit diagnostics to the sensitivity output and evaluate the fit-status field over actual pooled contributors. |
| 39.4–39.5, 40.2 | Aggregation could hide a missing component week. A missing decline assessment could be described as a negative finding. | Mask affected cumulative outputs from the first gap. Report the diagnostic as unassessed when all candidate values are missing. |
| 40.3 | One pooled subgroup disabled checks on sex-resolved groups within the inclusive Table 8 population. | Check the resolved subgroups against sex-specific capacity and retain the existing all-sex reconciliation. |
| 40.6 | Displaying fewer ages changed the pooled raw comparator printed in the log. | Use the actual pooled contributors and weights with the unfiltered raw series. |

32.1 and 39.2 remain open for discussion. These concern gap-constraint switches and sensitivity among near-tied fits. The distinct smooth endpoint defect is corrected above. The code changes do not supply new Czech estimates. The paper and redline PDFs are inherited from m229.

## Verification

Thirteen selected regression tests passed. Targeted replays checked Japan2 conversion through the ordinary CMR workbook, same-dose controls with or without bootstrap setup, sensitivity diagnostics, the capped Monte Carlo comparison, week-200 and out-of-window events, the final variance search interval, missing source-component counts, the pooled raw comparator and the sex-resolved overlap checks. The matched Monte Carlo subtotal replay retained all four draws and reproduced the same synthetic interval, [0.8191, 0.8803], with or without the redundant subtotal.

[Replacement review plan](ten-round-m230-plan.md). Rounds 50–59 use the frozen m230 edition. Completed m229 results remain archived with their original IDs. The m229 extension stopped after Round 40 adjudication and the Round 41 blind pair.
