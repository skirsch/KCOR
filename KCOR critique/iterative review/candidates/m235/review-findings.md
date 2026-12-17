# KCOR m235 review findings

Sol High rounds 76–79 evaluated frozen m233. m234 implemented twelve fixes from rounds 70–75. m235 implements the ten remaining distinct fixes. The starting-rate calibration, four-week reporting anchor and full-refit person bootstrap remain the reference implementation.

| Objection | Category | Before | Correction | Effect on KCOR |
|---|---|---|---|---|
| <a id="761"></a>76.1 | Input integrity | A malformed vaccination date could become a missing dose, and a nonexistent event week could roll over or disappear. | Check nonblank calendar dates before dose assignment, validate native ISO weeks, and report the field and row before rejecting the input. | Prevents incorrect risk sets, dose membership and death counts on affected inputs. |
| <a id="762"></a>76.2 | Calendar and enrollment | Both converters could accept 2021-W53 while the reader rejected it. | Validate the same ISO calendar in the ordinary and Monte Carlo converters and reader. Accept valid weeks such as 2020-W53. | Prevents an invalid enrollment from producing results for another week. |
| <a id="763"></a>76.3 | Publication status | Required workbook failures could appear to succeed, and the sensitivity CSV could follow a failed workbook write. | Propagate publication errors and interactive cancellation. Write the sensitivity CSV after its workbook succeeds. | Output and exit status only. |
| <a id="764"></a>76.4 | Output paths | Two named modes ignored the requested workbook path; the ordinary summary could overwrite the detailed workbook. | Honor the requested workbook path in named sensitivity and same-dose control modes. Reject path collisions before writing. | Output only. |
| <a id="765"></a>76.5 | Paper reproducibility | Direct PDF targets could use stale sensitivity results. | Verify or refresh the sensitivity grid and its dependency fingerprint before rendering the canonical supplement. | Build only. |
| <a id="766"></a>76.6 | Build environment | Three Make wrappers bypassed the configured Python. | Pass the configured interpreter to CMR, monte_carlo and sensitivity with explicit overrides preserved. | Build only. |
| <a id="771"></a>77.1 / 79.2 | Diagnostic interpretation | Exit-capable analyses did not spell out the ordering assumed by the weekly hazard. | Document opening-risk accounting and the assumption that deaths precede exits. Explain the weekly quantity if ordering is unknown. | Interpretation only. |
| <a id="772"></a>77.2 | Manuscript | The Results introduction omitted baseline aging as a source of cumulative-hazard curvature. | List baseline Gompertz growth alongside depletion and external hazards. | Wording only. |
| <a id="781"></a>78.1 | Mortality observation | Conversion could infer the native Czech follow-up horizon from the last event. | Require a documented mortality endpoint for fresh native Czech conversion. Both workbook modes use the complete-week cutoff. | Can shorten supported follow-up, change estimates that depend on the tail, or withhold them when coverage is unknown. |
| <a id="782"></a>78.2 | Public command | The Czech convert target delegated to a directory without a converter Makefile. | Dispatch to the native records preparation rule. | Build only. |

For fresh native Czech conversion, set **KRF_OBSERVATION_SIDECAR** to the path of a YAML file containing **observationEndDate: YYYY-MM-DD** with the verified inclusive date through which death reporting is complete. This revision makes no inference about the Czech cutoff. The published replay uses the existing archived counts workbook.

Rounds 77.3, 78.3 and 79.1 repeat findings handled in m234. Round 79.3 was dismissed. The count of ten excludes those four items.

## Verification

- All 35 selected regression tests passed. The broader run found five failures reproduced on m234 and three fixture assertions updated in the focused rerun.
- Both converters reject a nonexistent enrollment week and accept 2020-W53. The synthetic native conversion without coverage metadata exits with an error. With the documented cutoff, it stops at the last complete week. The publication checks cover the named modes, collisions, blocked writes and required output status. [Verification readback](verification.json)
- Dry runs confirmed provenance runs before all three documented PDF render targets and that all four Make wrappers forward Python overrides. [Build wiring](build-wiring.json)
- Two recurring numerical cases passed on m235. The finite nonlinear-wave trajectory matched the independent reference to within 7 × 10⁻¹⁸, and the proportional fixture recovered frailty variance 450.00015 for 450. [Recurrence readback](recurrences.json)
- The full sensitivity grid replay compared 1,323 cells with m234. 84 sensitivity-grid KCOR values changed by more than 10⁻¹² (maximum difference 3.28017e-09); 0 cells changed availability. Both grids had 15 of 27 comparisons straddling 1. [Comparison](sensitivity-comparison.json)
- The clean paper and redline were regenerated. The redline links the paper changes to 77.1, 79.2 and 77.2.

