# m232 follow-up to the m230 review

December 12, 2026. Parent [m231](follow-up-m231.md). This checkpoint applies the seven remaining approved corrections. [Rounds 50 through 59](eight-round-m230.md)

| Finding | Before | Change and reason |
|---|---|---|
| [56.2](56/adjudication.md) | An inherited Monte Carlo setting could build an ordinary count workbook from a filtered population. Its completion stamp then let ordinary requests reuse it. | The ordinary conversion and analysis recipes explicitly run in ordinary mode. The completion stamp records that mode, forcing one refresh of older stamps. The dedicated Monte Carlo rules retain their own mode and outputs. |
| [56.4](56/adjudication.md) | Repeated synthetic negative-control requests could reuse a prior sheet or reference setting. | Each explicit build regenerates the synthetic workbook and reruns the analysis with the requested settings. |
| [57.2](57/adjudication.md) | The ordinary console and log omitted the interval warnings already present in the workbooks. | Print the interval method, point-fit flag and flagged draw count out of valid draws beside the limits. |
| [58.1](58/adjudication.md) | A gap in recorded dose slots could leave one person counted in two pre-enrollment risk sets. | Use the first week a person reached at least each recorded dose. A direct move to dose 3 crosses the intervening thresholds together. A death during the week stays assigned to the opening dose. The existing enrollment reset still defines the fixed cohorts. |
| [58.2](58/adjudication.md) | The historical Japan2 manufacturer partition omitted the common mortality cutoff. | Copy the effective cutoff from the ordinary history into the reconciled partition. The full-week coverage check still applies. |
| [58.5](58/adjudication.md) | The historical Figure S3 description did not identify the fitting horizon. | Give the exact weeks 0 through 250 inclusive and `--max_week 250` in Table S4, S4.2.1 and the caption. |
| [39.3 recurrence](58/closure-audit.md#393-the-fit-sheet-still-omits-the-dose-cap) | The comparison summary carried `3+`, while column selection dropped the label and cap from `gamma_frailty_fit`. | Retain `dose_label` and `MCDoseCap` in the fit diagnostics. |

## Reviewer scope

The Japan2 converter, pipeline, worksheets and outputs are historical material for information only. Future reviewers exclude these from routine review and count only errors in any specific current manuscript claim that depends on a Japan2 result. The converter fix above preserves that historical route. [Canonical review protocol](../evidence-gated-review-protocol.md#scope-for-subsequent-kcor-reviews)

The optional near-tie warning remains a separate decision. The bootstrap follow-up is recorded in [m231](follow-up-m231.md#round-554-bootstrap-follow-up).

## Targeted verification

- The ordinary count target rebuilt from the legacy stamp with inherited Monte Carlo mode and retained both people. Switching the inherited mode left the completed ordinary workbook reusable. [Readback](<../../../../work/kcor-m232-revision/56/ordinary.json>)
- The synthetic negative-control target regenerated the requested sheet and reference on successive requests. [Readback](<../../../../work/kcor-m232-revision/56/negative.json>)
- The logged and printed bootstrap warning reported three flagged draws out of five, with the same limits as the workbooks. The capped-dose replay retained `3+` in the fit sheet. [Interval readback](<../../../../work/kcor-m232-revision/57/interval.json>) | [Dose label readback](<../../../../work/kcor-m232-revision/58/cap.json>)
- The skipped-slot Czech replay had one survivor, in dose 3, at the W46 opening. The consecutive-slot and same-week death controls also passed. [Readback](<../../../../work/kcor-m232-revision/58/czech.json>)
- The historical Japan2 manufacturer replay retained the effective cutoff, giving KCOR 1 for identical histories. The same endpoint was withheld when coverage was shortened by one day. [Readback](<../../../../work/kcor-m232-revision/58/manufacturers.json>)
- Figure S3, its caption and the two other supplement references were rendered and checked. The full Czech cohorts were outside these targeted replays.

## Deliverables

- [Clean paper](<../../../../work/kcor-review-candidates/m232/documentation/preprint/paper.pdf>)
- [Redline with objection links](<../../../../work/kcor-review-candidates/m232/documentation/preprint/KCOR-redline.pdf>)
- [Checkpoint manifest](m232-manifest.json)
