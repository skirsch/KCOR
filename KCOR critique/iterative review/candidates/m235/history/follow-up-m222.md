# m222 — Straightforward corrections from rounds 20–24

2026-12-11. Parent [m221](follow-up-m221.md). Applied the 12 approved corrections from the [combined findings](five-round-m221.md). The m221 checkpoint and frozen review inputs are preserved.

| ID | Before | Correction and reason |
|---|---|---|
| [15.2](23/adjudication.md) | Sensitivity mode accepted Japan2 workbooks with proxy birth years that ordinary analysis rejected. | Validate the original workbook with the same recorded-age check before passing the sheet to the sensitivity estimator. |
| [15.3](20/adjudication.md#201-missing-japan2-manufacturer-codes) | The Japan2 producer coded a missing manufacturer as a known other product. | Preserve blank and missing codes through conversion so an unknown brand does not itself trigger product exclusion. |
| [20.3](20/adjudication.md#203-the-monte-carlo-workbook-omits-deficit-frequencies) | Dedicated Monte Carlo calculated wave deficits but omitted their counts from the workbook. | Export counts and fractions by enrollment, draw, population and dose, including runs with α = 1. |
| [20.4](20/adjudication.md#204-recorded-comorbidity-disappears-in-generic-krf-conversion) | Generic KRF import reported all DCCI values as unknown. | Preserve supplied DCCI values and retain the existing CMR categorization. |
| [20.5](20/adjudication.md#205-invalid-bounds-in-an-active-wave-configuration-silently-disable-adjustment) | A missing or invalid bound could silently disable the requested wave adjustment. | Validate both bounds when an exponent activates the model, and stop with an error if either is invalid. |
| [21.1](21/adjudication.md#211-first-furst-source-row-is-a-person) | Each headerless Furst input lost its first person. | Read the first line as data unless it explicitly names the two fields. Both regenerated KRFs contain 1,000,000 people. |
| [21.2](21/adjudication.md#212-integer-day-assignment-aborts-on-pandas-3) | Furst converters wrote integers back into string columns, causing pandas 3 to abort. | Convert the date-offset columns to numeric series before constructing dates. |
| [21.5](21/adjudication.md#215-figure-1s-signed-gap-status-contradicts-its-archived-draws) | Figure 1 and its verification record said the signed-gap check was unassessed. | Use the corresponding S6 archive. No deficit was detected at the three assessed re-entries for either dose. |
| [21.6](21/adjudication.md#216-changing-ordinary-analysis-options-can-reuse-a-previous-workbook) | Make could reuse a count or estimate workbook after relevant settings changed. | Track the CMR settings and inputs. Recompute the estimate on explicit KCOR requests so runtime options take effect. |
| [22.6](22/adjudication.md) | Accepted week spellings could select different configured dose pairs for the same enrollment. | Canonicalize both the YAML keys and lookup labels while preserving workbook sheet names. |
| [23.2](23/adjudication.md) | A public sensitivity build could reuse a grid calculated for another sweep or dataset. | Regenerate the workbook on each explicit sensitivity build. The shared output path holds the latest requested result. |
| [23.4](23/adjudication.md) | Sensitivity plots lost audit-only qualifications present in the workbook. | Mark the cells in the heatmap and omit them from distribution summaries. The reported cell values remain available for inspection. |

## Verification

The selected regression suite passed 31 tests. Targeted replays exercised actual YAML loading, the identity-wave Monte Carlo workbook, the unsupported sensitivity cell, build freshness, and both original-data Furst converters. The Furst histories after the restored first row match m221 apart from regenerated row IDs. The existing Czech fits were not rerun for these scoped changes. Figure 1's numeric results and graphic are unchanged.

- [Clean paper](../../../../work/kcor-review-candidates/m222/documentation/preprint/paper.pdf) and [redline with 21.5 link](../../../../work/kcor-review-candidates/m222/documentation/preprint/KCOR-redline.pdf)
- [Checkpoint manifest](m222-manifest.json)
- [Conversion, Make and sensitivity checks](../../../../work/kcor-m222-revision/verify.py), [Monte Carlo wave replay](../../../../work/kcor-m222-revision/verify_wave.py) and [YAML and PDF checks](../../../../work/kcor-m222-revision/verify_yaml_pdf.py)

## Open for discussion

- [20.2](20/adjudication.md#202-the-last-event-truncates-observed-krf-follow-up) — Define the last fully observed week for KRF when the final recorded event occurs earlier. Keep the existing early-exit guard and use the same verified calendar for the original and Monte Carlo draws.
- [22.4](22/adjudication.md) — Accuracy at extreme optional wave parameters.
- [24.1](24/adjudication.md) — Japan2 dose histories under a later cutoff.

[m223](follow-up-m223.md) subsequently implements 20.2.
