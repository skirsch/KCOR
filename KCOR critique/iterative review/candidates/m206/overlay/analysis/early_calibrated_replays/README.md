# Czech early-calibrated replays

These runs preserve the m204 data, quiet windows, comparison reference, endpoints, eligibility, and resampling seeds. Each fit now calibrates the opening rate at each candidate frailty variance. The primary Czech comparisons run with optional wave adjustment inactive.

- [Table 8 endpoints and intervals](table8/identified_only-table8.json) and [signed-gap diagnostics](table8-gaps/summary.json).
- [S6 2021-W24 estimates](s6/s6-all-window.json), [bootstrap estimates](s6/s6-all-window-draws.csv), and [signed-gap diagnostics](s6/s6-gap-diagnostics.csv).
- [Czech age-shift curves](age-shift/curves.csv) and [fit diagnostics](age-shift/diagnostics.json).
- [S6 2022-W26 trajectory summary](s6-figures/summary.json).
- [Czech sensitivity grid](../sensitivity/current/KCOR_SA_cells.csv) and [input provenance](../sensitivity/current/provenance.json).

Table 8 and S6 use 999 bootstrap draws per estimate. The signed-gap diagnostic for Table 8 in 2022-W06 has too few independent pre-gap residual weeks for the variance used in that diagnostic. Its KCOR and residual-screen results are available.

The historical fixed-rate estimates are in [the preceding fit archive](../fixed_rate_replays/README.md).
