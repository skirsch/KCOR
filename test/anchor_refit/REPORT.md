# KCOR anchor and refit comparison — December 1, 2026

## Finding

Changing the final anchor is sufficient to drive the W24 result below one in
this independent audit. Refitting k/theta alone increases it. However, simulated
known effects show that an all-weeks fitted anchor can absorb a sustained effect
or reverse the direction of a transient effect. Neither anchor is validated as
an estimator of net causal harm/benefit by this comparison.

The repository was fast-forwarded from `375a1d3` to `82f546c`; the update added
review evidence and manuscript changes but did not change production KCOR.py.
Existing local work-log edits were preserved. No production code was modified.
The coauthor's new script was unavailable, so this is not a reproduction of it.

## Empirical comparison

Dose 2 versus dose 0, birth years 1950-1959, endpoint January 1, 2023. Optional
NPH correction off. Two-week skip; four accumulating weeks define the early
anchor. Fits use only follow-up through the endpoint. Current fitting uses the
available configured quiet windows; the alternative is a joint all-weeks
Gompertz/gamma-frailty fit without wave offsets. See README for exact objectives.

| Method | W20 | W24 |
| --- | ---: | ---: |
| A. Current fit, early anchor | 0.836735 | 1.267052 |
| B. Same adjusted curve, fitted-k anchor only | 0.762045 | 0.934848 |
| C. Joint refit, retain early-anchor rule | 1.082090 | 1.344689 |
| D. Joint refit and fitted-k anchor | 0.998174 | 0.995020 |
| E. Current fit, its own early-derived k ratio | 0.820006 | 1.249522 |
| F. Exact-discrete joint refit and fitted-k anchor | 1.000190 | 0.998458 |

At W24, A-to-B changes only the divisor from 0.230644 to 0.312605; the
unanchored adjusted cumulative ratio stays 0.292238. Refitting changes the
unanchored ratio to 0.311048. Thus B-to-D measures the inversion/refitting change
with the very same fitted-k divisor held fixed. E confirms that substituting
the current production k ratio does not supply an independent all-weeks baseline.

W20 and W24 begin accumulation with 390,395 / 118,485 and 280,822 / 493,633
people in dose 0 / dose 2 respectively. Risk sets close exactly week to week.
The very different cohort sizes reinforce that shifting enrollment changes
the population, rather than merely shifting a time origin.

### Paired bootstrap

200 within-arm person bootstrap draws per enrollment; each draw is shared by all
methods and every fit/divisor is recomputed. Original points are not draws.

| W24 method | Point | Bootstrap percentile interval |
| --- | ---: | --- |
| A | 1.267052 | [1.123246, 1.472643] |
| B | 0.934848 | [0.857694, 1.036146] |
| C | 1.344689 | [1.191916, 1.543913] |
| D | 0.995020 | [0.994341, 0.995765] |

W24 paired A-to-B difference: -0.332204, bootstrap percentile interval
[-0.528156, -0.192088]. A-to-C difference: +0.077637, interval
[-0.051258, 0.190915]. These are sampling diagnostics under the specified model,
not calibrated causal confidence intervals. Basic intervals and all W20 results
are also retained in the CSVs.

**The extremely narrow D interval is not reassurance.** The same normalization
produces narrowly distributed estimates near one in simulations with substantial
known effects. Baseline estimation and outcome normalization are strongly coupled.

All fits numerically converged. W24's exposed-arm joint theta was at its lower
boundary in the original and all 200 bootstrap datasets. Five W20 production
arm-fits were flagged among 402 original-plus-bootstrap arm-fits; they are
retained and reported. Original all-week residual RMS divided by mean observed
hazard ranged from 0.158 to 0.250 across arms/enrollments. Optimizer success does
not establish an adequate baseline model.

![Empirical comparison](out/empirical_comparison.png)

## Known-effect simulations

Exact gamma-frailty survival, 104 weeks, one million people per arm, theta=(4,.5),
k=(.001,.0005), gamma=.085/52 per week. Effects multiply individual baseline
hazards before depletion. All weeks enter the synthetic fits. The following
results use exact expected counts, removing sampling noise.

"Truth" is cumulative hazard relative to the known untreated baseline ratio.

| Scenario | Truth | A: current | B: anchor only | C: refit only | D: both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Null | 1.0000 | 1.0039 | 1.0022 | 0.9999 | 0.9980 |
| Early transient harm, +50% weeks 0-11 | 1.0534 | 0.9529 | 1.1746 | 0.8174 | 1.0000 |
| Later transient harm, +50% weeks 24-35 | 1.0556 | 1.0449 | 0.9204 | 1.1308 | 0.9987 |
| Later transient benefit, -50% weeks 24-35 | 0.9444 | 0.9677 | 1.0353 | 0.9323 | 0.9959 |
| Sustained harm, +50% from start | 1.5000 | 1.0037 | 1.0021 | 0.9999 | 0.9980 |
| Sustained benefit, -30% from start | 0.7000 | 1.0039 | 1.0022 | 0.9999 | 0.9979 |
| Delayed sustained harm, +50% from week 24 | 1.3920 | 1.3716 | 0.9977 | 1.3658 | 0.9932 |

There are two distinct problems:

1. **Estimand:** when an effect is present in the anchor, the known early-relative
   truth differs from the untreated-baseline-relative truth. For sustained effects
   from enrollment it equals one by definition. For early transient harm it is
   0.7023 rather than 1.0534. A/C should not be interpreted as total-effect
   estimators merely because they are called KCOR.
2. **Estimation:** allowing the all-weeks fit to interpret effect-bearing weeks as
   baseline shifts k and/or theta. B can reverse later transient harm or benefit;
   D largely absorbs the known contrast. Early transient harm also distorts A/C
   beyond the change in estimand, because their fitted depletion parameters change.

The exact-discrete alternative F recovers the expected-count null to numerical
precision, yet still approaches one for sustained effects and gives 0.9954 for
delayed sustained harm. The substantive loss of signal is therefore not explained
by the small weekly-hazard approximation error.

100 independent sampled datasets per scenario (700 total) support the same
pattern. For delayed sustained harm, means A/B/C/D are
1.3745 / 0.9946 / 1.3729 / 0.9932. D's central sampling range is
[0.9929, 0.9936] despite truth 1.3920. These are repeated-dataset quantiles,
**not confidence intervals and not a bootstrap coverage experiment**.

![Known-effect comparison](out/simulation_comparison.png)

## Verification and limits

- Assertions confirm exact inversion at the generating theta recovers the known
  simulation trajectory, and anchor-only changes are constant rescalings.
- Output audit confirms 700 sampled simulation datasets, 400 empirical bootstrap
  datasets, finite paired outputs, no duplicate keys, separate original points,
  exact-discrete null recovery, closed empirical risk sets and source hashes.
- Cohort/fit definitions, diagnostics, all estimates, curves, paired differences,
  seed and provenance are retained under `out/`. Read CSV scenario labels using
  `keep_default_na=False` in pandas so the label `null` stays a string.
- This is a focused mechanism test, not broad validation over all effects,
  frailty distributions, confounding mechanisms or interval coverage.
- The empirical results differ from the screenshot: NPH is disabled, fitting is
  truncated at the endpoint, and the joint fitter is independently specified.
  Only W20 and W24 of the displayed enrollments were available in this workbook.

## Next comparison when the coauthor script arrives

Replay the screenshot with its exact input version, fit dates, optional NPH
settings, objective, bounds and bootstrap. Then apply the same A/B/C/D separation
and known-effect cases. An alternative baseline must be justified by identifying
assumptions or external information, not selected because its answer is near one.
