# Current KCOR review state

**m201 restores the early fixed-rate fitter for the candidate.** The reported baseline rate comes from the first four accumulating weeks. Later quiet weeks estimate frailty without refitting the baseline. The [m201 dependency record](<iterative review/candidates/m201/README.md>) lists the retained corrections and completed empirical replays.

- [m201 materializer](<iterative review/candidates/m201/README.md>) and [preserved m200](<iterative review/candidates/m200/README.md>).
- [Clean manuscript](<iterative review/KCOR-clean.pdf>) and [fitter rollback redline](<iterative review/KCOR-redline.pdf>).
- The [updated two-stage no-wave check](<iterative review/candidates/m201/README.md#updated-two-stage-no-wave-check>) covers the true KCOR of 1 in 98 of 100 datasets. The first four weeks calibrate the initial rate. The other 21 weeks of the first quiet window and all 18 weeks of the second fit frailty.
- [Full fixed-rate Table 8 and Czech S6 replays](<iterative review/candidates/m201/overlay/analysis/fixed_rate_replays/README.md>) with 999 person-bootstrap draws per comparison.
- The historical fixed-rate check covered 1 in 78 of 100 datasets. Checking the same historical intervals against the exact-count fitted value gave 93 of 100 as a diagnostic. The operational m201 fitter still uses the early fixed-rate strategy.

- [Fixed-rate Czech January endpoint study](analysis/czech-fitted-reference/january-fixed-rate/README.md) compares both anchors on matched W20–W35 draws.
- [Czech quiet-baseline diagnostic](analysis/czech-quiet-baseline/README.md) gives the observed and corrected hazards, the residual slope by age and the W47 winter calibration.

The most recent blind review evaluated m199. [m200 implemented 6.2 and 6.3](<iterative review/evaluations/analyst-supplied-alpha/6/README.md>). Finding 6.1, stabilization-skip sensitivity, remains open.

Start with the [lead-author briefing](PR-BRIEFING.md). The [objection lineage](OBJECTION-LINEAGE.md) records the earlier findings and decisions.
