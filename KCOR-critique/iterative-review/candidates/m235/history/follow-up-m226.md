# m226 — Approved follow-up to rounds 25–29

2026-12-12. Parent [m225](follow-up-m225.md). The user approved all the [distinct findings](five-round-m225.md) and confirmed the Furst runs are unsupported.

| ID | Prior behavior | Approved correction |
|---|---|---|
| [25.1](25/adjudication.md) | Selecting an extra displayed comparison could move an already requested age-pooled KCOR. | Keep the original dose population for the published expected-deaths weights in each point and refit. |
| [25.2](25/adjudication.md) | Hiding an age hid fit flags for an age that still contributed to pooling. | Collect all contributing flags before the display selection. |
| [25.3](25/adjudication.md) | The enrollment-freeze bypass mixed future opening information with fixed follow-up groups. | Reject the bypass for fixed CMR and refer variable-cohort work to the dedicated target. |
| [25.4](25/adjudication.md) | A death outside the final full observed week aborted dedicated MC. | Reconcile the sampled deaths within the declared output calendar. |
| [25.5](25/adjudication.md) | A failed municipal extract could produce a successful partial KCOR export. | Abort the full-history conversion before replacing existing output and name the failed file. |
| [26.1](26/adjudication.md) | The optional inverse could saturate at a representable post-wave endpoint. | Solve in log gamma-scale coordinates and check the reconstructed hazard. |
| [26.2](26/adjudication.md) | An invalid redundant total sex code suppressed valid independent age intervals. | Validate the actual resampling population and withhold its malformed redundant totals separately. |
| [26.3](26/adjudication.md) | Recorded-age aggregates could omit unequal dose coverage. | Report the actual supplied bands and zero-enrollment bands for each dose and compare coverage. |
| [26.4](26/adjudication.md) | A same-dose negative-control endpoint could be marked OK after a signed-gap violation. | Carry the signed-gap qualification into endpoint status. |
| [27.1](27/adjudication.md) | The Cox figure reproduction command omitted the seven published intervals. | Use the archived matched intervals and interval-aware renderer for the manuscript destination. |
| [27.2](27/adjudication.md) | The archive reported 1 for 39 undefined opening ratios. | Blank undefined points in the generator and cited archive, preserving all defined values. |
| [27.3](27/adjudication.md) | The optional nonlinear correction could treat small positive variance as exact zero at an extreme exponent. | Reserve the variance identity for zero. Existing analyst-supplied exponent validation is retained. Unreliable numerical combinations are reported unavailable. |
| [27.4](27/adjudication.md) | An explicit dedicated MC request could reuse results for a different model or risk policy. | Rerun the final estimator on explicit requests while allowing unchanged count inputs to be reused. |
| [27.5](27/adjudication.md) | Dedicated MC summary output overwrote the ordinary summary workbook. | Write dedicated output to `KCOR_MC_summary.xlsx`. |
| [28.3](28/adjudication.md) | Narrow MC reader selections could show wider birth labels. | Derive individual labels from the bucket, producer frame and requested reader frame. |
| [28.7](28/adjudication.md) | Mixed Japan2 folders could silently omit plain CSV inputs. | Discover both formats and fail explicitly on ambiguous duplicate extract names. |
| [29.2](29/adjudication.md) | Finite wave entry could overflow before a zero wave was recognized and erase the valid pre-wave trajectory. | Evaluate zero wave exactly, stabilize nonlinear terms in log space and preserve earlier valid observations if a later result is unavailable. |
| [29.3](29/adjudication.md) | Two standalone plotters defaulted to stale data for six current figures. | Default to current early-calibrated replays and retain explicit historical input selection. |
| [26.C1](26/closure-audit.md) | Furst documentation advertised KCOR builds whose scientific configuration was absent. | Mark the analyses unsupported and keep the historical fixtures and standalone conversion available for information. |

## Verification

All 33 selected regression tests passed. The existing reference quadrature test emitted a roundoff warning. [Regression log](../../../../work/kcor-m226-revision/pytest.txt).

- The reviewer?s age-pooled point agreed under both dose menus. All three flagged draws remained qualified with or without the contributing age displayed.
- Fixed CMR rejects the bypass. Both calendar cutoffs reconcile in dedicated MC. Japan2 includes distinct mixed-format extracts, rejects duplicate copies, and leaves the original KRF intact on a read failure.
- Certified age-specific intervals survive malformed redundant totals. Recorded-age coverage identifies unequal dose populations, and a same-dose signed-gap violation is carried into its endpoint status.
- The exact post-wave case recovers the independently bracketed ratio with or without wave exposure. The zero-death wave-entry replay retains the pre-wave history. The extreme positive-variance case is explicitly unavailable when the integral cannot be verified.
- The final MC estimator reruns after a policy switch and its companion summary leaves the ordinary summary intact. The narrow birth-band fixture labels the population actually read.
- The two age-shift and four S6 default renders matched the released images pixel for pixel. The Cox interval renderer matched the released image. The 39 undefined S7 entries are blank and every defined ratio still reproduces.
- The Czech cohort analyses were not rerun end to end in this implementation checkpoint. The pooled-rate change can affect a result when the requested comparison used to cut off other observed doses.

[Checkpoint file manifest](m226-manifest.json) · [Replay and test outputs](../../../../work/kcor-m226-revision/).

The clean manuscript and linked redline are inherited because the corrected reproduction paths target the released figures and the S7 archive correction concerns undefined opening cells. The next evaluation uses a separately frozen snapshot.

