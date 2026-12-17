# m224 — 22.4, verify each weekly wave inversion on the hazard scale

2026-12-11. Parent [m223](follow-up-m223.md). The user approved the numerical correction to the optional nonlinear wave model. [Original finding](22/adjudication.md#224-the-optional-wave-root-can-pass-with-a-material-survival-residual).

## Before and after

The fitter and reporting correction used different fixed absolute tolerances in units of exposure. A biologically strong wave response at high exponent could make an exposure smaller than either tolerance materially affect the modeled deaths. Both solvers returned zero for a known positive exposure in the reviewer’s noiseless case.

They now use a shared root solve with relative precision on exposure, followed by verification of the implied hazard. The verification scales with the hazard assigned to the solved increment and allows for floating-point limits. A failed verification rejects that fitting candidate. The reporting path marks the affected week and subsequent correction unavailable. The existing gap clamp and wave-deficit attribution rules are preserved.

## Verification

| Reviewer’s exact case, α = 6 and θ = 100 | Target weekly hazard | Previous implied weekly hazard | Revised implied weekly hazard |
|---|---:|---:|---:|
| Wave increment 10⁻¹⁵ | 0.000254380451 | 0.000094869354 | 0.000254380451 |

Both fitting and reporting recovered the independent positive exposure in the 10⁻¹⁵ and 2 × 10⁻¹⁵ cases. The no-wave control still recovered the generating curve. All 11 wave regression tests passed. The existing independent quadrature test reported a roundoff warning in its reference integral. These are deterministic tests. The Czech sensitivity sweep and published Czech estimates were not regenerated. The manuscript and PDF are inherited from m223.

[Independent replay results](../../../../work/kcor-m224-revision/wave.json) · [Replay script](../../../../work/kcor-m224-revision/replay_review_case.py) · [Regression test log](../../../../work/kcor-m224-revision/pytest-wave.txt) · [Manifest](m224-manifest.json).

**Disposition.** 22.4 is implemented in the local revision. [24.1](24/adjudication.md#241-a-later-japan2-dose-cutoff-erases-the-exposure-history-used-at-enrollment) remains open.

[m225](follow-up-m225.md) subsequently implements 24.1.
