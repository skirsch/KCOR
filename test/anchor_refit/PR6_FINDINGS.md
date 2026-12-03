# PR6 anchoring assessment and calibration experiment

December 1, 2026. Reviewed PR #6 head `24040b00d2a1b6779f6d4bbbdb02c9f74d23b598`.
No PR was merged and no production code was modified.

## Plain-language conclusion

The baseline must represent risk without the effect being measured. It need
not occur just after treatment. If a real effect has already begun during the
reference period, dividing by that period removes some or all of the effect.
A stable KCOR of one then means stable relative to that reference, not no harm
or benefit. A constant effect and a different underlying baseline can produce
the same post-treatment data. No choice of anchor based only on those data can
always distinguish them.

A conditional fix passed this experiment: estimate both baseline scale and
frailty from genuine untreated calibration information, transport the baseline
to the start of follow-up under the model, freeze these quantities, then apply
them to outcomes from treatment initiation. This adds identifying information;
it is not an unconditional repair of a post-treatment-only dataset.

## Exact PR6 implementation and empirical replay

The archived Czech analysis uses the frozen m185 code, with SHA-256
`0d6217a12000531f1ef45462d60fcd4f15c74d4972af303aa5d38b362fe32e64`.
It jointly estimates k/theta over all configured quiet windows with gap/entry
handling. This is different from the initial independent all-observed-weeks
Gompertz sensitivity estimator. Both screenshot columns already use m185's
adjusted cumulative curve; their only difference is the final denominator.

The local original CMR workbook matches the archived SHA-256
`b736e53c4d84d709c68ff364f2a415483e3d26b35669debd8bdae3f82c7a6c9c`.
Using all available follow-up to fit, the exact frozen source and run-specific
configuration reproduced the archived points to rtol 1e-7:

| Enrollment | Four-week reference | Fitted-k reference |
| --- | ---: | ---: |
| 2021-W20 | 1.125338502 | 0.983118428 |
| 2021-W24 | 1.396719531 | 0.964763298 |

The previous audit's different W24 points reflected a different fitter and
endpoint-limited fitting, not a failure to reproduce the source now available.
The new run reproduces original points, not the archived 999 bootstrap draws.

The archived tables flag sampling residuals in 987/999 draws at W20 and 977/999
at W24. These are diagnostic warnings, not calibrated proof of model rejection,
but the fitted-reference interval should not be presented as model validation.

## PR6 known-effect tests

The same seven post-treatment scenarios as the earlier audit were run through
the actual m185 fitting function. All weeks are supplied as fitting weeks in
this stress test, deliberately overlapping intervention effects. This is a test
of contaminated fit windows, not a reproduction of Czech calendar masks.

| Scenario | Untreated-baseline-relative truth | m185 early anchor | m185 fitted anchor |
| --- | ---: | ---: | ---: |
| Null | 1.000000 | 1.000000 | 1.000000 |
| Early transient harm | 1.053450 | 0.817388 | 1.000209 |
| Later transient harm | 1.055588 | 1.130873 | 1.000000 |
| Later transient benefit | 0.944412 | 0.932471 | 0.998099 |
| Sustained harm from start | 1.500000 | 1.000000 | 1.000000 |
| Sustained benefit from start | 0.700000 | 1.000000 | 1.000000 |
| Delayed sustained harm | 1.392042 | 1.365989 | 0.995389 |

These are exact expected-count outputs. There are also 100 independent sampled
datasets per scenario. m185's sampling residual screen flags many transient or
delayed-effect fits; those warnings must be retained. Constant effects, however,
are absorbed into k without changing the model family, so good fit does not
identify their magnitude. Early-relative truth for sustained effects from the
start is one by construction, a different estimand from the truth above.

### Known effect-free fitting windows

An additional expected-count test supplied the actual effect-free intervals
known to the simulator. m185 with fitted-k anchoring then produced:

| Scenario | Truth | Fitted reference with known clean windows |
| --- | ---: | ---: |
| Null | 1.000000 | 1.000000 |
| Early transient harm | 1.053450 | 1.024624 |
| Later transient harm | 1.055588 | 1.055588 |
| Later transient benefit | 0.944412 | 0.943392 |
| Delayed sustained harm | 1.392042 | 1.392042 |

This supports the conditional usefulness of fitted k, rather than a blanket
rejection. It also shows residual early-effect sensitivity. Sustained effects
from enrollment have no post-treatment clean window, so this strategy cannot
be applied to them without additional assumptions. Simulator-known windows
are not empirical evidence that a chosen Czech quiet period is effect-free.

## Fix tested: freeze untreated calibration

Added 104 genuinely untreated weeks before outcome follow-up for prospectively
defined groups, using the same gamma-frailty/Gompertz data-generating model.
Calibration includes everyone at its start and their pre-treatment deaths;
it is not restricted retrospectively to future vaccination survivors.
Initial calibration cohort size is one million per arm. No treatment-effect
parameters are supplied to the calibration fitter.

The exact-discrete joint fit uses only calibration weeks. With fitted scale
k_pre and theta, transport to treatment initiation is:

`k_start = k_pre * exp(gamma * L) / (1 + theta * H_pre)`.

Here H_pre is modeled accumulated individual baseline hazard over L calibration
weeks. The denominator accounts for selection through deaths before follow-up.
Both theta and k_start are then frozen. Subsequent inverted cumulative hazards
are divided by the frozen untreated k_start ratio, not by observed post-treatment
outcomes. Outcome follow-up begins at intervention initiation with no skip.

The expected-count trajectory matched the known truth in all seven scenarios
to rtol 1e-6, not merely at the endpoint. Sampled results:

| Scenario | Truth | Mean of 100 sampled estimates |
| --- | ---: | ---: |
| Null | 1.000000 | 1.000085 |
| Early transient harm | 1.053450 | 1.048490 |
| Later transient harm | 1.055588 | 1.055769 |
| Later transient benefit | 0.944412 | 0.941902 |
| Sustained harm from start | 1.500000 | 1.504197 |
| Sustained benefit from start | 0.700000 | 0.701741 |
| Delayed sustained harm | 1.392042 | 1.391826 |

The means show small sampling/estimation deviations; this is not a calibrated
coverage study or a universal finite-sample unbiasedness claim. The calibration
and post-only designs use independently sampled datasets, not paired draws
across these designs. Calibration deliberately adds data and identifying
assumptions, and must not be described as winning with the same information.

## Implications for actual KCOR use

- Define the target: total treatment effect versus change relative to an already
  treated period. Do not label the latter as the former.
- To include immediate effects, start outcome ascertainment at treatment
  initiation and retain early deaths. Later enrollment and skipped deaths cannot
  be repaired by reanchoring the retained curve.
- A defensible untreated calibration or external counterfactual design is needed
  for an absolute effect. Freezing only the divisor is insufficient if theta is
  still allowed to absorb the treatment effect during fitting.
- Historical mortality among eventual vaccine recipients is not automatically
  usable: survival until receipt is guaranteed by that retrospective definition.
  Calendar effects, selective uptake and changes in frailty must also be addressed.
- If no untreated reference is defensible, retain KCOR as a conditional contrast,
  show anchor sensitivity, and state that total causal effect is not identified.

## Attached Levi-Ladapo paper

Source: `C:/Users/stk/Downloads/leviladapo.pdf`, 10 pages, DOI
10.1016/j.gloepi.2026.100296. Read the methods, results, discussion and limitations;
rendered and visually inspected Figure 2 on page 7.

This is a matched Pfizer-versus-Moderna study of 1,962,822 Florida adults, not
a vaccinated-versus-unvaccinated comparison. Follow-up begins at dose 1.
Page 3 states that all-cause, cardiovascular and non-COVID cumulative curves
show clear separation beginning 30-40 days after dose 1. This is an observed
separation time, not a demonstrated instantaneous biological effect or proof
that no earlier effect exists. Page 9 acknowledges unavailable clinical risk
factors, residual confounding, and inability to distinguish relative harm from
relative benefit without an unvaccinated comparator.

The timing motivates concern about an effect overlapping an early reference.
It does not establish the neutral untreated anchor for Czech dose2/dose0 cohorts.
Nor is a calendar-enrollment two-week skip plus four-week reference necessarily
the same time since vaccination for every member of those cohorts.

## Reproduction

`python test/anchor_refit/test_pr6_fix.py --reps 100`

`python test/anchor_refit/pr6_clean_windows.py`

Frozen minimal source/config and archived CSV are in `pr6_source/`, with file
hashes. Outputs and execution manifest are in `pr6_out/`; main-run console output
is `pr6_run.log`. Original production files, first-audit artifacts and user PDF
are unchanged. These are conditional mechanism tests, not a production release.
