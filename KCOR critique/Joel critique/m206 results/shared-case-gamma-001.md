# The clean gamma-null example from the shared conversation

The shared example is gamma replicate 1. Both arms had 120,000 people and generating frailty variance 1. The opening four weeks after the skip had 621.59 expected deaths in each arm. The archived realization had 604 in arm 0 and 666 in arm 1. The enrollment-time scale was 0.0013 per week. On the fitter’s rebased time scale after the two-week skip, the generating scale was 0.001300869 per week.

| Inputs and fitting weeks | Arm 0 fitted variance | Arm 1 fitted variance | Anchored KCOR |
|---|---:|---:|---:|
| Exact expected counts, original quiet window | 1.000 | 1.000 | 1.000 |
| Sampled counts, original quiet window | 0.605 [0.000, 2.471] | 2.415 [0.533, 4.324] | 1.107 [0.927, 1.274] |
| Same sampled counts, all follow-up designated quiet | 0.799 [0.265, 1.384] | 1.453 [0.874, 2.017] | 0.978 [0.952, 1.009] |

Brackets are marginal nominal 95% percentile intervals from 999 full refits on each sampled-count setup. The original quiet window is 2021-W30 through 2022-W24 and the four-week reporting reference is the same in all rows. The all-follow-up diagnostic uses the known clean simulation and keeps m206’s opening-rate calibration. Its intervals apply to this realization.

On the sampled counts with the original quiet window, the recovered weekly scales were 0.001263 [0.001173, 0.001374] and 0.001400 [0.001289, 0.001521]. Both parameter intervals contain their respective generating values in both arms. The noiseless fit returned 0.001300869 in both arms. With the true frailty variance supplied on the sampled counts, the anchored KCOR was 0.914 because the noise in the early reference remains.

The older v7.6 result for this same dataset was 1.101 [1.083, 1.119]. m206 recovers the exact parameters on the expected curve and represents the large sampling uncertainty in the noisy case, where the fitted frailty point estimates still differ substantially.

[Numeric output](shared-case-gamma-001.json)
