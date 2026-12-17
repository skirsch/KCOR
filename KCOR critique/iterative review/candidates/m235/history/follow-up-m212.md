# m212 — objection 13.3: independent mortality random stream in the tail-sampling experiment

**Date:** 2026-12-10. **Parent:** m211 (preserved). **Decision:** approved correction of the historical simulation random-number stream. No change to the KCOR pipeline, fitter, or the experiment's intended frailty distributions and treatment windows.

## What was wrong and why

[Round 13 A3](13/adjudication.md) verified that `generate_tail_sampling_sim.py` restarted the mid-quantile reference cohort's mortality random generator with the seed that had generated its frailties. The same uniforms ranked frailty and determined first-week deaths; the 128 least frail people were precisely the 128 deaths. This was a generator error, not ordinary sampling variation. It could affect the subsequent survivor composition even though the first two weeks are excluded from fitting.

## What changed

The reference cohort's mortality now uses the first child of `np.random.SeedSequence(config.seed)`, independent of the original frailty stream. The seed remains 42, and the same reference history is used across the three scenarios. The already-distinct tail-cohort mortality stream (seed + 100) is preserved, deliberately isolating the fault. All source frailty sample variances and all tail-cohort death/risk histories match m211 exactly. The m211 corrected elapsed-time convention remains in place.

## First-week check

| Reference cohort quantity | Expected under independent sampling | m211 | m212 |
|---|---:|---:|---:|
| Deaths | 199.789 | 128 | 234 |
| Mean frailty of decedents | 1.05717 | 0.63235 | 1.05229 |
| Deaths among lowest 128 frailties | Not fixed to their rank | 128 | 0 |

The expected death-count standard deviation is 14.12; the observed 234 is 2.42 standard deviations above its expected count. One observed realization is not required to equal its expectation. The corrected decedent frailties span 0.635–1.491, rather than being restricted to the very lowest frailty ranks.

## Regenerated results

| Scenario | m211 median anchored KCOR | m212 median anchored KCOR | Historical criterion |
|---|---:|---:|---|
| No effect | 0.972917 | 1.020480 | Within 0.90–1.10 in both |
| Temporary hazard increase (1.2) | 1.048428 | 1.103864 | Above 1.05 after correction |
| Temporary hazard decrease (0.8) | 0.944470 | 0.985636 | Below one but no longer below 0.95 |

Median over weeks 20–100; these are single historical-fitter trajectories, not 95% intervals. The temporary injected multipliers are not the targets of the cumulative anchored ratio. The corrected results do not imply perfect magnitude recovery or coverage.

| Variance | True sample variance | m211 | m212 |
|---|---:|---:|---:|
| Mid-quantile (all three cases) | 0.057230 | ~0 | ~0 |
| Tail-mixture, null | 0.778461 | 0.444033 | 0.444033 |
| Tail-mixture, harm | 0.778461 | ~0 | ~0 |
| Tail-mixture, benefit | 0.778461 | 2.907562 | 2.907562 |

The simulation deliberately violates the gamma frailty working distribution; fitted gamma variances need not equal the sample variances. All fits report numerical success. The null is closer to one in this realization, the harm result now passes its original directional threshold, while the benefit effect remains directionally negative but misses its more stringent historical cutoff.

## Verification and publication

Seven targeted tests passed (five 13.2 regressions and two new RNG tests). The source DGP, raw frailty samples and tail-cohort histories are unchanged except for the corrected reference mortality stream. SI S4.5 now states the independent stream and the regenerated numbers, including the benefit result. The core pipeline is byte-identical to m211.

[Detailed comparison and audit](m212-verification/) · [m212 candidate](../../../../work/kcor-review-candidates/m212/) · [Clean paper](../../../../work/kcor-review-candidates/m212/documentation/preprint/paper.pdf) · [Linked incremental redline](../../../../work/kcor-review-candidates/m212/documentation/preprint/KCOR-redline.pdf) · [Manifest](m212-manifest.json).

**Disposition:** implemented and verified; independent LLM closure pending. The remaining five-round objection is 13.5. Earlier 6.1 remains deferred separately.
