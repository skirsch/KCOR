# m229 — Round 31 corrections

2026-12-12. Parent [m228](follow-up-m228.md). The user approved all five corrections from [Round 31](31/adjudication.md).

| Finding | Correction | Reason |
|---|---|---|
| 31.1 | Keep observed enrollment doses for the reference weights in each dedicated Monte Carlo draw. Filter reported comparisons separately. | The same comparison should use the same reference weights regardless of other requested comparisons. |
| 31.2 | Use finite observed cumulative hazard for nonlinear wave correction from wave entry. Preserve the requirements for a valid pre-wave history and genuinely observed follow-up. | A proportional inversion can overflow when the nonlinear result is representable. |
| 31.3 | Validate the source cells feeding age-pooling weights. Report dependent pooled estimates with invalid inputs as unavailable. | Invalid counts can otherwise affect a comparison even when the invalid dose is outside its two arms. |
| 31.4 | Revalidate the selected Japan2 extracts on every explicit fixed-cohort build. | A deleted file or an older added one must change the assessed population. |
| 31.5 | Reconstruct the missing dose of an explicitly supplied born-1960-or-later total in an exhaustive disjoint birth-year extract. Apply the same reconstruction to point and bootstrap inputs. | Complete eligible components determine the subtotal. |

[Verification and replays](../../../../work/kcor-m229-revision/) · [Checkpoint manifest](m229-manifest.json).

The paper and redline are inherited from m228. No full Czech analysis was rerun.


## Verification

The 17 selected regressions passed. The Round 31 workbook replay confirmed that each dedicated Monte Carlo draw kept the same pooled estimate across dose menus, invalid donor counts withheld the affected pool, and the reconstructed subtotal reproduced both the original point and matched person-bootstrap counts. The nonlinear fixture returned the independently calculated finite ratio. The Japan2 Make replay used the correct population after a source was removed and rejected an older added source with unverified coverage.
