# m225 — 24.1, preserve Japan2 doses used for enrollment

2026-12-11. Parent [m224](follow-up-m224.md). The user approved preserving full recorded vaccine histories for KCOR while retaining the standalone Japan2 export filter. [Original finding](24/adjudication.md#241-a-later-japan2-dose-cutoff-erases-the-exposure-history-used-at-enrollment).

## Before and after

The standalone date filter was introduced with the Japan2 converter in commit `5357395d` on 2026-01-05. It intentionally exported just the doses in the requested date window. The pipeline reused that same export for fixed-cohort dose assignment. A late start date erased earlier doses and could make a vaccinated person appear unvaccinated at enrollment.

The Japan2 KCOR and CMR Make routes now regenerate and use `krf_kcor.csv`, which preserves recorded dose dates and manufacturers regardless of the standalone export bounds. The standalone converter still honors its bounds and labels the CSV if it drops any recorded dose. The adapter rejects marked files before writing an adapted CSV. Older exports have no reliable loss marker, so regenerate them from the original source for fixed-cohort analysis.

## Verification

The reviewer’s three-person example assigns one person each to dose 0, 2 and 3 under the full-history path. The corresponding filtered export retains the dated dose the filter was asked to keep but is rejected at import. A separate check verifies that filtering late doses also marks the history as incomplete. The Make checks verify that both public count entry points request the separate full-history file.

All four Japan2 regression tests passed. The Makinohara replay matched all 91,938 weekly risk and death rows across the five bundled enrollments and the additional 2022-W06 review enrollment. The KCOR estimator and paper are inherited from m224.

[Makinohara counts](../../../../work/kcor-m225-revision/makinohara-replay.json) · [Regression test](../../../../work/kcor-review-candidates/m225/test/test_japan2_dose_history.py) · [Make verification](../../../../work/kcor-m225-revision/verify_make.py) · [Manifest](m225-manifest.json).

**Disposition.** 24.1 is implemented locally. All 15 distinct objections from the [rounds 20–24 register](five-round-m221.md) now have local implementations.

The [subsequent five-round evaluation](five-round-m225.md) independently verified all 15 assigned prior fixes and recorded the new findings separately.
