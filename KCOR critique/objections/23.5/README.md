# 23.5 · Recorded birth years in the pooled Czech S6 comparison

The earliest converter retained a separate unknown-year group. The November 2025 ordinary KCOR “All Ages” analysis applied a valid birth-year range before pooling. In January 2026 the ordinary converter began writing a total that summed all exported strata, including unknown birth year. The ordinary KCOR birth-year filter removed that supplied total at the time. [Original ordinary pooling](https://github.com/skirsch/KCOR/commit/e0f77e0d886f4e8c13faa615896157a9d4e7c096) · [January converter change](https://github.com/skirsch/KCOR/commit/a2ff42b620d9762c51a16897d9881dec58945306)

The May 2026 commit introduced the “born in 1960 or later” output and deliberately preserved special aggregates through the birth-year filter. It preserved the existing all-ages row at the same time. The same diff explicitly built fallback totals and fit frailty from positive birth years. The commit message and companion changes record the new 1960+ output. The inconsistent population between supplied and reconstructed totals is evidence that including unknown-age records was a side effect. I found no recorded scientific decision to include those records. [May Git diff](https://github.com/skirsch/KCOR/commit/98a35f9836f08d63adacc09249d28ebcbdc71687)

Our later fix to [6.1](../6.1/README.md) aligned the populations for fitting and hazard accumulation by accepting the inclusive converter total for both. Candidate m189 keeps that consistency rule and supplies a recorded-birth-year population for Czech S6. The S6 scripts sum eligible positive birth years before fitting and accumulating hazards. The same birth-year strata supply the 999 person-bootstrap draws. The raw converter totals are preserved for audit. This application-level rule covers the pooled **2021-W24** tables and pooled **2022-W26** figure in S6.

The issue is missing input information. In the Czech 2021-W24 dose-0 group, all 1,587,166 records with unknown birth year had no recorded dose date and 1,576,017 had no recorded sex. The registry cannot establish the actual dose status of those records. [Registry audit](../23.4/unknown_age_audit.json)

| Czech 2021-W24 dose 2 vs 0 through 2024-W16 | Point | 95% percentile interval |
|---|---:|---:|
| Prior S6 estimate with the inclusive total | 1.1356 | 1.0860 to 1.1887 |
| Revised S6 estimate using recorded birth years | 1.1029 | 1.0534 to 1.1565 |
| Revised minus prior, paired by birth-stratum resample | −0.0326 | −0.0453 to −0.0202 |

The revised fit includes 4,273,870 dose-0 and 1,838,302 dose-2 members at enrollment. In the same 2023 held-out window as Round 23, the earlier-window fit now predicts 10,531 dose-0 deaths versus 10,873 recorded, a shortfall of 342 [95% paired bootstrap interval −544 to +1,151]. The original shortfall was 1,636 [577 to 2,535]. The age-specific S6 endpoint draws agreed exactly with m188. [Original forecast audit](../23.4/README.md) · [Revised S6 results](../../../work/kcor-review-candidates/m189/analysis/gap_assessment/s6/s6-all-window.json) · [Revised forecast](../../../work/kcor-review-candidates/m189/analysis/s6/known-age-forecast/)

In the 2022-W26 pooled figure at 2024-W41, revised dose-2 versus dose-0 KCOR is 0.9925 [0.9559, 1.0324], and dose-3 versus dose-0 KCOR is 0.9679 [0.9386, 0.9977]. The revised figure retains its exploratory residual-screen qualifications. [Revised trajectories](../../../work/kcor-review-candidates/m189/analysis/s6-figures/trajectory--2.csv)

To regenerate from the m189 candidate, run `python analysis/s6/replay.py`, `python analysis/solver_scaling/s6_replay.py . --output-dir analysis/gap_assessment/s6`, `python analysis/s6/window-omission.py .`, and `python analysis/s6-figures/replay.py`. The forecast replay is `diagnose_forecast.py --candidate <m189> --known-age <output directory>` from [23.4](../23.4/README.md). [Clean manuscript](../../iterative%20review/KCOR-clean.pdf) · [Linked redline](../../iterative%20review/KCOR-redline.pdf)
