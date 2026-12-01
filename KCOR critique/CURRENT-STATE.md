# Current KCOR review state

**m200 is the candidate for lead-author review.** Start with the [lead-author briefing](PR-BRIEFING.md) for the proposed changes in order of scientific importance.

## What changed since m185

- The optional nonlinear-wave analysis now takes an exponent supplied by the analyst and reports sensitivity of the KCOR contrast. The Czech example uses the same full-history product eligibility rule as S6. The earlier analysis of sensitivity in the fitted parameters is available in the [project notes](<iterative review/author-proposals/alpha-parameter-sensitivity-archive.md>).
- The Czech S6 example discloses its calendar reference, eligibility, and Gompertz slope sensitivity. It restores the known-birth-year population for the pooled illustration. The S6 and age-shift plots stop at the nominal data-coverage boundary and mark the potentially incomplete weeks.
- Table 8 gives the quiet-period calibration dates. Table 9 identifies the synthetic histories on which the bootstrap intervals condition. The supplement describes a gamma-frailty stress test in which extrapolation error appeared at high heterogeneity and accumulated mortality.
- Output and diagnostic changes carry fit warnings through supported readers, identify residual warnings in the sensitivity grid, and preserve the proportional gap diagnostic for eligible gaps. Tests accompany the changes.

## Review and choose an edition

- [m200 sources, manifest and materializer](<iterative review/candidates/m200/README.md>) and the preserved [m185 package](<iterative review/candidates/m185/README.md>).
- [Clean paper](<iterative review/KCOR-clean.pdf>) and [cumulative linked redline](<iterative review/KCOR-redline.pdf>).
- Original series [rounds 22](<iterative review/evaluations/22/README.md>), [23](<iterative review/evaluations/23/README.md>) and [24](<iterative review/evaluations/24/README.md>) and the [six analyst-supplied-exponent reviews](<iterative review/evaluations/analyst-supplied-alpha/README.md>).
- [Scientific presentation](PR-PRESENTATION.md), [evidence companion](PR-SCIENTIFIC-EVIDENCE.md) and [objection lineage](OBJECTION-LINEAGE.md).

The most recent blind review evaluated m199. [m200 implements 6.2 and 6.3](<iterative review/evaluations/analyst-supplied-alpha/6/README.md>). Finding 6.1, stabilization-skip sensitivity, is open for discussion. The submitted edition uses the fourth accumulating week as the reference. The draft branch packages the candidate for review, with production code and manuscript available at the repository root.
