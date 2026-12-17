# m223 — 20.2, keep documented event-free observation weeks

2026-12-11. Parent [m222](follow-up-m222.md). The user approved extending the count calendar through complete weeks with documented mortality follow-up. [Original finding](20/adjudication.md#202-the-last-event-truncates-observed-krf-follow-up) and recurrences [21.3](21/adjudication.md), [22.5](22/adjudication.md) and [24.2](24/adjudication.md).

## Before and after

Ordinary conversion and the dedicated Monte Carlo converter used the latest recorded vaccination or death to end the count workbook. In the review fixture, a July 8 death ended the workbook in 2021-W27, although the four survivors were observed through Sunday, August 15.

The converter now retains W28 through W32 in that fixture. Each of the five added weeks has four people at risk and zero deaths in the original cohorts. Genuinely observed weeks with small surviving risk sets remain valid inputs. Their counts together with fit diagnostics and intervals determine what can be inferred from them.

When every survivor has an explicit observation end, the earliest of those ends bounds the extension. An explicitly designated registry-wide cutoff is also supported. In either case added weeks must be observed through Sunday. When proof of additional follow-up is incomplete, the converter falls back to the event-based horizon. The existing guard still rejects individual exits inside the included calendar, and the dedicated Monte Carlo converter establishes that calendar on the original cohort before sampling.

## Registry-wide cutoff

For a sidecar whose `observationEndDate` represents complete mortality ascertainment for the KRF extract, pass its absolute path as `KRF_OBSERVATION_SIDECAR`. The value is inclusive. For example:

```sh
make KCOR DATASET=my_krf KRF_OBSERVATION_SIDECAR=/data/my_krf/krf.sidecar.yaml
make monte_carlo DATASET=my_krf KRF_OBSERVATION_SIDECAR=/data/my_krf/krf.sidecar.yaml
```

Direct `KCOR_CMR.py` runs read the same environment variable. The converter leaves sidecar selection explicit because some historical sidecars contain a generated placeholder date. Make tracks selection and file changes in both count stages.

## Verification

- [Matched five-person replay](../../../../work/kcor-m223-revision/reviewer-five-people-comparison.csv) compares m222 and m223 and checks earlier counts for equality. The ordinary workbook, original Monte Carlo iteration and two resampled iterations end in W32 under m223.
- [Observation tests](../../../../work/kcor-review-candidates/m223/test/test_krf_observation_guard.py) passed all 23 cases, including fully and partially observed tails, undocumented coverage, administrative cutoffs, early exits and an event-free cohort. [Make and sidecar checks](../../../../work/kcor-m223-revision/verify_make.py) cover changes to the selected cutoff file and invalid dates.
- The KCOR estimator and manuscript are inherited from m222. No Czech estimates were recalculated.

**Disposition.** 20.2 is implemented. [22.4 and 24.1](five-round-m221.md#distinct-findings) remain open. [Checkpoint manifest](m223-manifest.json).

[m224](follow-up-m224.md) subsequently implements 22.4.
