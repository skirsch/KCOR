# KCOR revision — lead-author briefing

## Follow-up after merged PR #6

m235 keeps the early-survival calibration, four-week reporting reference and full-refit bootstrap adopted in m206. The latest ten fixes concern three data and calendar checks, two output safeguards, three build fixes, one diagnostic clarification and one manuscript correction. The clean manuscript has since been refreshed: it names the Kirsch Cumulative Outcomes Ratio, lists Jasmin Cardinal Pr?vost second without an affiliation, keeps the bootstrap implementation details in the Supplement, and prevents Box 1 from splitting across pages. See `KCOR-paper-final.pdf`.

- **Data and calendar.** Reject invalid event and enrollment dates. Require documented mortality coverage for fresh native Czech conversion. These checks can change which results are available when source inputs are affected.
- **Output and build.** Honor workbook paths, fail visibly on required writes, use the configured Python, dispatch Czech conversion correctly, and verify the sensitivity grid before building the paper.
- **Interpretation.** State the within-week ordering assumed by the exit-capable option and acknowledge that baseline Gompertz growth also curves cumulative hazard.

[Ten findings with before and after details](<iterative-review/candidates/m235/review-findings.md>) · [Checkpoint and artifacts](<iterative-review/candidates/m235/README.md>)

## Why we investigated

Two original Table 8 negative-control intervals excluded 1. Replays showed that frailty was hard to estimate precisely in some cohorts. A synthetic contamination test also gave **1.050 [1.034, 1.066]** with zero added hazard and a known target of 1. Weak information about frailty and unstable numerical fits explained part of the problem. The review also found specific errors in weekly and wave equations, resampling, software and reporting.

## What m206 changes and what the checks found

1. **Calibrate the baseline at the start.** m201 estimated the starting rate from four weeks without accounting for depletion over those weeks. m206 solves for the rate that reproduces their cumulative survival at each candidate frailty variance. It uses the remaining quiet weeks to choose the variance. The four-week reporting anchor stays separate from that fitted rate. The earlier all-window rate fit is preserved as a comparison. [m206 candidate](<iterative-review/candidates/m206/README.md>)
2. **Carry sampling and fitting uncertainty into the intervals.** Resample people within their groups, refit, then recompute the endpoint and anchor on each draw. In Joel’s identical-mortality test, v7.6 covered 1 in **27/208** accepted datasets. m206 covered it in **203/208** on the same datasets. S8 independently obtained **96/100**. The smaller Round 9 design obtained **104/120** unanchored and **109/120** anchored. [Coverage validation](<iterative-review/candidates/m206/overlay/analysis/current_validation/README.md>) · [Joel’s ten objections and matched replay](<Joel critique/README.md>)
3. **Measure what the data can resolve.** The theoretical precision calculation links attainable precision to deaths, frailty and quiet-window timing. The larger-cohort companion to the zero-addition experiment gave **1.0013 [0.9993, 1.0033]** at five million per cohort. [Precision and contamination evidence](PR-SCIENTIFIC-EVIDENCE.md)
4. **Correct the optional wave and entry calculations.** The weekly wave calculation tracks how nonlinear selection changes the people who survive. The proportional entry calculation accounts for mortality before the first quiet window. The analyst supplies the wave exponent for sensitivity analysis. [Review findings](<iterative-review/candidates/m206/review-findings.md>)
5. **Regenerate the Czech results.** All six Table 8 intervals include 1, with contributing residual flags. In S6, pooled W24 dose 2 versus dose 0 through 2024-W16 is **1.066 [1.025, 1.108]**, versus **1.074 [1.033, 1.116]** in m201, using 999 matched person-bootstrap draws. The revised sensitivity grid was regenerated and verified. [Czech replays](<iterative-review/candidates/m206/overlay/analysis/early_calibrated_replays/README.md>)

> Brackets on KCOR estimates give 95% intervals. Coverage counts apply to the stated simulation designs.

## A. Fundamental algorithm and scientific propositions

| Category | Before | Proposed change and what it addresses |
|---|---|---|
| A1. Early four-week baseline | The m201 rate was obtained directly from the first four weeks and held fixed while fitting variance. | Calibrate the opening rate to four-week survival for each candidate variance, then score the remaining quiet weeks. Preserves the early baseline and corrects the exact-count depletion bias. [m206 candidate](<iterative-review/candidates/m206/README.md>) |
| A2. Theoretical precision limits | Empirical uncertainty without a mathematical benchmark. | Relate attainable frailty and KCOR precision to population size, deaths, variance and quiet-window timing using Fisher information with gap survival. Separates irreducible uncertainty from fitter failure. [Precision evidence](PR-SCIENTIFIC-EVIDENCE.md#2-theoretical-limits-of-frailty-and-kcor-precision) |
| A3. Nonlinear wave inversion | Approximate cumulative correction assuming gamma-like survivors. | Solve weekly conditional survival for wave exposure and carry both cumulative exposures forward. Accounts for the non-gamma survivor distribution; retains total reference-frailty exposure B+W. [1.2](objections/1.2/README.md) |
| A4. Consistent wave-period fitter | Fit quiet mortality with a gamma model after nonlinear selection. | Use the same specified survivor law for fitting and inversion. Corrects inconsistent frailty estimates; exact recovery with known model inputs. [1.2](objections/1.2/README.md) |
| A5. Pre-entry correction | Mortality before the first quiet window can distort the fitted baseline. | Recover preceding proportional exposure from survival; align the first window as well as later gaps. Unmarked nonlinear exposure remains unidentified. [3.2](objections/3.2/README.md) |
| A6. Person-bootstrap uncertainty | Resample raw week blocks; former analytical interval omitted fitting uncertainty. | Resample people with their complete histories, refit on every draw, and recompute the anchor and pooling; retire the legacy analytic interval. [1.3](objections/1.3/README.md) |
| A7. Integrated weekly hazard | Fit an instantaneous model value to an entire week's mortality. | Fit exact integrated weekly predictions and invert observed log survival consistently. [2.2](objections/2.2/README.md) |
| A8. Higher-information contamination experiment | Small-cohort biased null confused added contamination with sampling/fitting bias. | Retain the original stress experiment and add larger cohorts; isolate finite-information bias from excess-mortality effects. [2.7](objections/2.7/README.md) |
| A9. Alpha sensitivity | The historical pooled objective near 1.18–1.19 could be read as identifying the exponent. | Use analyst-supplied alpha values and refit for the sensitivity analysis. Report what changes over the tested range. [Wave-exponent history](objections/1.4/README.md) |

The numerical comparisons supporting these changes are in the [scientific evidence](PR-SCIENTIFIC-EVIDENCE.md). Joint-rate results remain available as historical comparisons. The m206 replays above use early-survival calibration.

## B. Mathematical and numerical correctness

| Category | Before | Correction and purpose |
|---|---|---|
| B1. Unit-exponent identity | Extra wave adjustment even at alpha=1. | Restore ordinary proportional gamma inversion; distinguish inversion identity from wave-marked fitting selection. [1.2](objections/1.2/README.md), [11.5](objections/11.5/README.md) |
| B2. Wave-entry frailty | Use the wrong survivor state at wave entry. | Carry the actual entry state and cumulative exposure into the correction. [2.4](objections/2.4/README.md) |
| B3. Gap boundaries | Final gap week omitted or nonexistent gap created. | Use complete calendar boundaries and the union of fitting weeks. [2.3](objections/2.3/README.md), [10.4](objections/10.4/README.md) |
| B4. Wave and deficit attribution | First wave week or small numerical deficits handled inconsistently. | Include the actual first week; handle identity cases and signed/rounded deficits consistently, retaining diagnostic counts. [4.3](objections/4.3/README.md), [12.2](objections/12.2/README.md), [13.1](objections/13.1/README.md) |
| B5. Gap safeguards | Negative offset could erase a valid positive frailty fit. | Preserve fitted variance; flag material negative gaps relative to uncertainty without silently changing the estimator. [3.1](objections/3.1/README.md), [9.7](objections/9.7/README.md) |
| B6. Seed eligibility and boundaries | Unusable first seed or hard-coded bound could stop/alter later fitting. | Separate initialization from pooled eligibility, match configured bounds, retain flags. [4.5](objections/4.5/README.md), [5.2](objections/5.2/README.md), [10.3](objections/10.3/README.md) |
| B7. Solver accuracy | Absolute tolerance or ceiling could erase accurate rare-event fit. | Scale the objective, check bounds and retain numerical diagnostics; a ceiling is not a biological limit. [7.3](objections/7.3/README.md), [8.4](objections/8.4/README.md) |
| B8. Survival numerical integration | Branch switch or clipping could distort survival/inversion. | Use a consistent monotone, converged integral; report unavailable when outside representable range. [6.12](objections/6.12/README.md), [5.11](objections/5.11/README.md) |
| B9. Reference and ratio arithmetic | Undefined anchor became 1; positive ratios clipped or genuine zeros dropped. | Require valid reference support, preserve representable positive/zero outcomes and unanchored support separately. [5.3](objections/5.3/README.md), [12.8](objections/12.8/README.md), [13.3](objections/13.3/README.md), [13.6](objections/13.6/README.md), [19.6](objections/19.6/README.md) |

## C. Cohort, data and processing correctness

| Category | Before | Correction and purpose |
|---|---|---|
| C1. Fixed risk-set accounting | Unexplained losses or incomplete component histories could pass. | Reconcile deaths and risk sets, require complete histories unless truly exhausted, and preserve declared exit policy. [8.1](objections/8.1/README.md), [9.5](objections/9.5/README.md) |
| C2. Exhaustion and calendar support | Finite results after risk exhaustion, or valid exhausted suffix rejected. | Withhold unsupported portions and recognize valid exhausted groups. [9.6](objections/9.6/README.md), [10.1](objections/10.1/README.md), [11.2](objections/11.2/README.md) |
| C3. Consistent all-ages population | Fit, normalization or supplied totals used different populations. | Reconcile exhaustive sources before aggregation; preserve genuine wider totals and reject contradictions. [6.1](objections/6.1/README.md), [11.1](objections/11.1/README.md), [14.4](objections/14.4/README.md) |
| C4. Nested and overlapping populations | Impossible complementary populations or double-counted overlapping controls. | Validate nested weekly deaths/survivors and reconstruct disjoint resampling cells; preserve intentional overlap in reported control statistic. [7.4](objections/7.4/README.md), [15.3](objections/15.3/README.md), [19.5](objections/19.5/README.md) |
| C5. Partial extraction and ingestion | Incomplete supplied groups could be mistaken for a full population; rounding rejected correct fractional totals. | Preserve available-age support and recorded zeros separately by dose; tolerate only representational fractional rounding. [15.2](objections/15.2/README.md), [16.1](objections/16.1/README.md), [17.2](objections/17.2/README.md) |
| C6. Subgroup pooling | Incorrect weight formula or silent dropping of contributors. | Retain the documented expected-death weights and full support; propagate flags and recompute weights for refits. [2.9](objections/2.9/README.md), [9.8](objections/9.8/README.md), [10.8](objections/10.8/README.md) |
| C7. Independent MC replicates | One replicate affected another's totals, weights or raw comparator. | Per-replicate aggregate source, validation, weighting, raw comparator and population coverage; no cross-replicate mixing. [16.2](objections/16.2/README.md), [17.1](objections/17.1/README.md), [18.1](objections/18.1/README.md), [18.3](objections/18.3/README.md) |
| C8. MC converter and build | Hard-coded birth range, absent dose crash, stale configuration reuse. | Respect configured source range, emit explicit zero categories, rebuild on changed configuration and preserve complete planned draws. [19.2](objections/19.2/README.md), [19.3](objections/19.3/README.md), [19.4](objections/19.4/README.md) |
| C9. Date and interval support | Inconsistent week labels, changed population or differing follow-up dates could enter a summary. | Validate MC ISO dates, common reporting date, original population and complete draw roster; retain correctly dated trajectories. [19.1](objections/19.1/README.md), [20.2](objections/20.2/README.md) |

## D. Validation and scientific evidence

| Category | Before | Correction and purpose |
|---|---|---|
| D1. Cox comparison target | Cox deviations described as bias without adequately distinguishing targets and provided frailty. | Identify fixed-frailty benchmark, known variance supplied, and nominal Cox intervals; separate inversion from fitted performance. [1.5](objections/1.5/README.md), [2.1](objections/2.1/README.md), [11.10](objections/11.10/README.md) |
| D2. Positive-control injection | Description and generator did not match intervention applied. | Match descriptions to actual injection and report the benefit gap-assumption failure as audit-only. [2.6](objections/2.6/README.md), [3.3](objections/3.3/README.md), [13.4](objections/13.4/README.md) |
| D3. Empirical Table 8 controls | Near-unit estimates overinterpreted and historical interval procedure insufficient. | Recalculate matching intervals; distinguish pseudo-null, model discrepancy and absence of exact target. [1.4](objections/1.4/README.md), [9.10](objections/9.10/README.md) |
| D4. Quiet-window robustness | Scan discarded failed windows and used inconsistent fitter. | Use the corresponding fitter, count all attempted windows and distinguish genuine instability from insufficient signal. [2.5](objections/2.5/README.md) |
| D5. Frailty recovery and stress designs | Deterministic or historical simulations overstated what current fitted KCOR validated. | Identify generating inputs, distinguish deterministic from sampled coverage, preserve original stress cases. [6.5](objections/6.5/README.md), [8.7](objections/8.7/README.md), [12.5](objections/12.5/README.md) |
| D6. Empirical example eligibility | Selection and retrospective manufacturer restriction not sufficiently identified. | Preserve the intended restricted population, disclose retrospective selection and distinguish the older age-shift extract. [2.10](objections/2.10/README.md), [7.5](objections/7.5/README.md), [9.16](objections/9.16/README.md) |
| D7. Manufacturer analysis | Report used unadjusted ratios or inconsistent enrollment cohort. | Reuse ordinary KCOR, reconcile fixed manufacturer groups, replace superseded artifacts. [14.1](objections/14.1/README.md), [14.2](objections/14.2/README.md), [15.1](objections/15.1/README.md) |
| D8. Archived result reproducibility | Resume settings, figures or references could use mismatched configurations. | Match reported anchors, horizons, ceilings, results and figure data to their calculation; preserve reproducible sources. [7.7](objections/7.7/README.md), [9.3](objections/9.3/README.md), [11.12](objections/11.12/README.md), [16.5](objections/16.5/README.md) |
| D9. Interpretation of diagnostic evidence | Numerical success or near-zero frailty could be confused with identification. | Distinguish residual/gap assessment, fit bounds, insufficient information and causal limitations. Preserve numerical fallback for audit rather than resetting it. [6.3](objections/6.3/README.md), [10.2](objections/10.2/README.md), [10.9](objections/10.9/README.md) |

## E. Reporting, labels and minor corrections

| Category | Before | Correction and purpose |
|---|---|---|
| E1. Diagnostic flags in MC intervals | Fallback fit could be reported as valid with unqualified intervals. | Preserve finite values and count flagged/unassessed fits; qualify audit-only results. [20.1](objections/20.1/README.md) |
| E2. Standalone ordinary/negative-control summaries | Diagnostic fields omitted from auxiliary outputs. | **Open:** propagate point/draw residual, gap and fit qualifications without changing the estimator. [21.1](objections/21.1/README.md), [21.2](objections/21.2/README.md) |
| E3. Ordinary date labels | Contradictory ISO week may persist in output even though actual dates drive fitting. | **Open:** canonicalize output dates and disclose contradiction; numerical fit unchanged. [21.3](objections/21.3/README.md) |
| E4. Current uncertainty documentation | Old slope-removal and analytical-method descriptions persist in code/summary default. | **Open:** describe current refitted person-bootstrap and mark absent method unavailable. [21.4](objections/21.4/README.md) |
| E5. Population and dose labels | Age band, partial aggregate, top-coded dose or selected MC birth frame were unclear. | Identify actual birth band, supplied ages, selected range and capped-dose meaning; do not change cohort definition. [6.10](objections/6.10/README.md), [18.4](objections/18.4/README.md), [19.7](objections/19.7/README.md) |
| E6. Output parameter and exposure labels | Pooled row copied one stratum's parameter; cumulative person-time was weekly exposure. | Use pooled-appropriate labels/status and cumulative exposure. [11.13](objections/11.13/README.md), [11.16](objections/11.16/README.md), [12.9](objections/12.9/README.md) |
| E7. Anchored/unanchored and finite-endpoint notation | Anchored result called unanchored; finite simulation deviation called asymptotic bias. | Correct the notation while preserving the intended anchored illustration and finite endpoint. [13.7](objections/13.7/README.md), [13.8](objections/13.8/README.md), [15.4](objections/15.4/README.md) |
| E8. Method and interpretation wording | Outdated post-inversion-only wave description; k called gamma frailty parameter; some claims overstated scope. | Match current survivor-law fit and exact estimand; distinguish baseline level from frailty curvature and conditional descriptive from causal claims. [18.5](objections/18.5/README.md), [20.3](objections/20.3/README.md), [14.3](objections/14.3/README.md) |
| E9. Editorial and artifact consistency | Incorrect cross-reference, stale TeX, missing figure intervals or superseded summary labels. | Correct specific references, captions, source alignment and linked redline; retain intended designs. [6.8](objections/6.8/README.md), [14.11](objections/14.11/README.md), [17.3](objections/17.3/README.md) |

## Decisions for lead-author review

Review opening-rate calibration, measured coverage, and the scope of the optional wave and entry corrections. The last blind round assessed m205. The m206 revision was checked by targeted regressions, numerical replays and Joel’s external benchmark. [Review findings](<iterative-review/candidates/m206/review-findings.md>)

[Current state](CURRENT-STATE.md) | [Full scientific presentation](PR-PRESENTATION.md) | [Detailed evidence](PR-SCIENTIFIC-EVIDENCE.md) | [Objection lineage](OBJECTION-LINEAGE.md) | [m206 candidate](<iterative-review/candidates/m206/README.md>)
