# KCOR Supplementary Information (SI)

```{=latex}
% Enforce Supplementary (S) numbering for figures and tables in the SI PDF.
\renewcommand{\thefigure}{S\arabic{figure}}%
\setcounter{figure}{0}%
\renewcommand{\thetable}{S\arabic{table}}%
\setcounter{table}{0}%
```

This document provides supplementary material supporting the KCOR methodology described in the main manuscript, including extended derivations, simulation studies, robustness analyses, and additional empirical results.

## S1. Overview

This SI is organized as follows:

- **S1**: Overview
- **S2**: Extended diagnostics and failure modes
- **S3**: Positive controls (injected harm/benefit)
- **S4**: Control-test specifications and simulation parameters
- **S5**: Additional figures and diagnostics
- **S6**: Extended Czech empirical application / illustrative registry analysis

## S2. Extended diagnostics and failure modes

This section describes the **observable diagnostics and failure modes** associated with the revised KCOR working assumptions and the corresponding identifiability criteria. Residual structure, unstable fits, or disagreement across quiet windows can reveal a violation. A disturbance that produces a trajectory consistent with the fitted model can pass all of these checks.

The KCOR framework separates **working assumptions**, **empirical diagnostics**, and **identifiability criteria**; these are summarized below in Tables @tbl:si_assumptions–@tbl:si_identifiability.

Table: KCOR working assumptions. {#tbl:si_assumptions}

| Assumption | Description | Role in KCOR |
|---|---|---|
| A1 Cohort stability | Cohorts are fixed at enrollment with no post-enrollment switching or informative censoring. | Ensures cumulative hazards are comparable over follow-up |
| A2 Shared external hazard environment | Cohorts experience the same background hazard over the comparison window, except for explicitly modeled extensions. | Prevents confounding by cohort-specific shocks |
| A3 Enrollment-time frailty | Selection operates through time-invariant latent heterogeneity summarized by cohort-specific enrollment-time frailty variance $\theta_{0,d}$, estimated separately for each cohort. Under minimal aggregated data, $\theta_{0,d}$ is interpreted via curvature in cumulative-hazard space; constant multiplicative effects are not separately identifiable from baseline scale. Multiplying individual baseline hazards by a constant preserves the frailty variance. Multiplying observed cohort hazards by a constant changes the fitted variance (main text §2.4.4). | Defines the parameter targeted by the estimator |
| A4 Adequacy of gamma frailty | Gamma frailty provides a reasonable approximation to observed depletion geometry. | Allows tractable inversion and normalization |
| A5 Adequacy of Gompertz baseline | A fixed Gompertz age slope is a reasonable working approximation over the estimation horizon. | Anchors the structured baseline used to identify $\theta_{0,d}$ |
| A6 Multi-window quiet-period validity | Prespecified quiet windows exist in which depletion can be identified without dominant external shocks. | Permits pooled identification across windows within each cohort |
| A7 Structured offset additivity | When the delta path is used, wave effects are additive in cumulative-hazard space and persist forward after the wave ends. | Permits alignment of quiet windows through $\delta_i$ and $\Delta(t)$ |
| A8 Optional NPH wave model | When the optional module is used, a prespecified power law with analyst-supplied $\alpha$ reasonably represents frailty-dependent wave hazard. Use the same survivor law for fitting and inversion (main text §2.7). | Supports optional NPH correction |

Table: Empirical diagnostics associated with KCOR assumptions. {#tbl:si_diagnostics}

| Diagnostic | Description | Observable signal |
|---|---|---|
| Skip-week sensitivity | Exclude early post-enrollment weeks subject to dynamic selection. | Stable fitted $\theta_{0,d}$ under varying skip weeks |
| Opening calibration | Check that the four accumulating weeks are complete and representative of baseline mortality. Fit frailty using the remaining designated quiet weeks. | Plausible opening mortality and small quiet-week residuals |
| Multi-window consistency | Refit after omitting or perturbing individual quiet windows. | Stable $\hat{\theta}_{0,d}$ and similar normalized trajectories |
| Delta plausibility | Check reconstructed offsets and, where supported, the signed-gap diagnostic using a separate pre-gap variance estimate. | Coherent offsets and explicit diagnostic availability |
| Post-normalization linearity | Compare the normalized cumulative hazard with its fitted Gompertz curve. | Agreement with the fitted shape after allowing for the window offset |
| Residual structure | Examine residuals in hazard space. | No systematic time-structure within or across windows |
| KCOR(t) stability | Inspect KCOR trajectories following anchoring. | Stabilization rather than drift, interpreted diagnostically rather than as proof |
| Optional NPH diagnostics | Compare fitted and observed quiet-window deaths and recompute KCOR across supplied exponents. | Similar or different fits and conclusions across exponents |

Empirical illustration of the "Quiet-window perturbation" diagnostic is provided in The archived quiet-window scan, which scans monthly-shifted 12-month windows in Czech registry data.

Table: Identifiability criteria governing KCOR interpretation. {#tbl:si_identifiability}

| Criterion | Condition | Consequence if violated |
|---|---|---|
| I1 Diagnostic sufficiency | All required diagnostics pass. | Substantive interpretability not established |
| I2 Information in quiet windows | The observed hazard trajectory distinguishes the baseline rate from the frailty variance with sufficient precision under the specified Gompertz model. | $\theta_{0,d}$ weakly identified |
| I3 Multi-window coherence | Quiet windows remain consistent after alignment. | Interpretation limited |
| I4 Delta applicability | Offset reconstruction is coherent when the delta path is used. | Fall back or treat as non-identifiable |
| I5 Anchoring validity | Post-normalization behavior is stable in the reference quiet window. | Anchoring invalid |
| I6 NPH sensitivity | Document the supplied $\alpha$ and assess whether the substantive conclusion holds across $\alpha>1$ (main text §2.7.2). | Dependence of the conclusion on the supplied exponent |
| I7 Conservative failure rule | Required identification diagnostics are satisfied. | Substantive interpretability not established; flagged outputs may be shown for audit |

When diagnostics indicate non-identifiability, substantive interpretation is withheld; explicitly flagged numerical outputs may be retained for descriptive illustration or audit; this does not invalidate the KCOR estimator itself. In minimal aggregated data, identifiability of $\theta_{0,d}$ from curvature remains conditional on the working model rather than assumption-free: additive or sharply time-varying components can distort curvature, and heterogeneous multiplicative effects across cohorts can perturb depletion paths, with diagnostics intended to surface these failure modes.

### S2.1 Optional NPH model and sensitivity checks

At each supplied exponent, hold the analysis design fixed and apply the same survivor law when fitting quiet-week mortality and inverting observed mortality. Use the same person-bootstrap draws across exponents where possible. Report the exponents examined, conditional intervals, and where the conclusion changes. The Czech example is in §3.4.

## S3. Positive controls

### S3.1 Construction of injected effects

The effect window is a simulation construct used solely for positive-control validation and does not represent a real-world intervention period or biological effect window.

During the effect window, the generator multiplies the treated cohort's weekly hazard among survivors by $r$, relative to what that same cohort's hazard would have been without the injection.

$$
h_{\mathrm{treated,injected}}(t) = r \, h_{\mathrm{treated,unperturbed}}(t) \quad \text{for } t_1 \le t < t_2,
$$
{#eq:pos-control-injection}

with $r>1$ for harm and $0<r<1$ for benefit.

The figure shows the historical positive-control comparison. The Table 9 replay allows the small number of nondeath exits implied by rounding deaths and risk sets separately. Section 3.2 reports the current results, and the preceding review edition archives the joint-rate replay.

![Historical positive-control comparison. Left panels show harm scenario (r=1.2), right panels show benefit scenario (r=0.8). Top row displays cohort hazard curves with effect window shaded. The lower panels show anchored cumulative hazard ratios reproducible directly from the raw counts. Section 3.2 gives the fitted endpoints. X-axis units are weeks since enrollment.](figures/fig_pos_control_injected.png){#fig:pos_control_injected}

## S4. Control-test specifications and simulation parameters

### S4.0 Summary tables for control-test and simulation parameters

Table: Summary of control-test and simulation parameters referenced in Sections S4.2–S4.6. Values shown are representative defaults or grids used to probe the revised estimator; exact scripts and run settings are version-controlled in the repository. {#tbl:si_sim_params}

| Section | Item | Parameter | Value | Notes |
|---|---|---|---|---|
| S4.2.1 | Synthetic validation | Data source / scripts | Repository simulation scripts | Used for $\theta_0$ recovery and null-behavior checks |
| S4.2.1 | Synthetic validation | Frailty heterogeneity grid | Prespecified varying grid | Includes weak- and strong-curvature regimes |
| S4.2.1 | Synthetic validation | Baseline model in estimator | Gompertz with fixed $\gamma$ | Aligns with main-text estimator |
| S4.2.1 | Historical synthetic illustration | Estimator | Four-parameter log-hazard relaxation fit over weeks 0 through 250 inclusive (`--max_week 250`) | Five-class mixture; not current gamma-frailty inversion |
| S4.2.1 | Synthetic validation | Time horizon | Multi-year follow-up | Sufficient to probe identifiability |
| S4.2.2 | Empirical negative control | Data source | Czech admin registry data (KCOR_CMR) | Aggregated cohorts |
| S4.2.2 | Empirical negative control | Construction | Age strata remapped to pseudo-doses | Preserves a pseudo-null by design |
| S4.3 | Positive control | Effect multiplier | $r=1.2$ harm; $r=0.8$ benefit | Injected after the same preprocessing pipeline |
| S4.3 | Positive control | Frailty target | Enrollment-time $\theta_{0,d}$ | Estimated separately within each cohort, not fixed in the estimator |
| S4.4 | Sensitivity analysis | Perturbations | Skip weeks, quiet-window placement, omitted windows, and the supplied wave exponent | Probes robustness of the revised estimator |
| S4.5 | Adversarial selection geometry | Frailty distribution | Tail-mixture versus mid-quantile sampling | Tests robustness to non-gamma geometry |
| S4.6 | Joint frailty + effect (historical) | DGP | Nominal 2 million per cohort; 260 weeks; variances 0.3 and 0.8; effect multipliers 0.8, 1.2 | Earlier single-window cumulative-hazard fitter; 13 scenarios |

### S4.1 Reference implementation and default operational settings

Table: Reference implementation and default operational settings. {#tbl:si_defaults}

| Component | Setting | Default value | Notes |
|---|---|---|---|
| Cohort construction | Cohort indexing | Enrollment period × YearOfBirth group × Dose; plus all-ages cohort (YearOfBirth = -2) | Implementation detail |
| Quiet-period selection | Quiet windows | Configured ISO-week intervals spanning follow-up | Used jointly after alignment. Select in advance where possible. See S6 for the Czech example. |
| Early-period stabilization (dynamic HVE) | `SKIP_WEEKS` | 2 | Weeks $t < \mathrm{SKIP\_WEEKS}$ are excluded from accumulation; time is then rebased |
| Gompertz slope | `\gamma` | Fixed implementation value | Same value used throughout the estimator |
| Frailty estimation | Fit method | One free frailty variance fitted to aligned quiet weeks | Calibrates $k_d(\theta)$ to survival over four complete, eligible opening weeks |
| Anchoring | `NORMALIZATION_WEEKS` | 4 | Reference window for anchored KCOR plots |
| NPH module | Optional NPH exponent model | Off by default | Analyst-supplied $\alpha$ for designated waves, with sensitivity checks |

### S4.2 Negative controls

Negative controls are used to evaluate the behavior of KCOR under settings where the true effect is known to be null, while allowing substantial heterogeneity in baseline risk and selection-induced depletion. Two complementary classes of negative controls are considered: (i) fully synthetic simulations used to assess both $\theta_0$ recovery and null KCOR behavior, and (ii) empirical registry-based constructions that preserve a pseudo-null by repurposing age strata as pseudo-exposures without selective sampling. Together, these controls assess whether KCOR remains stable in the presence of non-proportional hazards arising from selection rather than treatment.

#### S4.2.1 Synthetic negative controls: gamma-frailty recovery and historical illustration

The historical synthetic negative control (Figure @fig:neg_control_synthetic) illustrates strong depletion curvature under a fixed-frailty null. Its generator (`code/generate_pathological_neg_control_figs.py`) fits separate four-parameter log-hazard relaxation curves over weeks 0 through 250 inclusive (`--max_week 250`) of a five-class frailty mixture and anchors the ratio of the resulting normalized cumulative hazards. It does not fit gamma frailty variance or use the current quiet-window inversion procedure. The separate historical multiwave recovery example uses a weekly opening-hazard approximation and its matching inverse. Weekly deaths equal their expectations, and the first observed hazard equals the generating baseline rate by construction. It checks frailty recovery and quiet-window alignment under that recurrence. The historical figure is retained as an illustration of earlier normalization, not as evidence of recovery under the revised estimator. The current-fitter study is in SI S8.

Parameter values and scripts are summarized in Table @tbl:si_sim_params.

In the historical illustration, both cohorts share identical per-frailty-group death probabilities; only the mixture weights differ. This induces different cohort-level curvature under the null.

Figure S2 provides a compact summary of observed week-52 KCOR deviation from one as a function of frailty variance under the same synthetic-null grid used in main-text Table 7.

![Simulated-null summary: observed week-52 KCOR deviation from one as a function of enrollment-time frailty variance $\theta_0$. Deviation is defined as week-52 $\mathrm{KCOR} - 1$ in the synthetic-null grid (no treatment effect), reflecting cumulative deviation under the null rather than instantaneous hazard bias. This figure is a diagnostic summary under the working model, not proof that the model is true. Points show single-run estimates from the grid; no error bars are shown.](figures/fig_si_kcor_bias_vs_theta.png){#fig:si_kcor_bias_vs_theta}

![Historical synthetic negative control under strong depletion curvature and no effect at fixed frailty. Top: cohort hazards for distinct five-class frailty-mixture weights. Bottom: anchored cumulative ratio following separate log-hazard relaxation fits over weeks 0 through 250 inclusive (`--max_week 250`). This earlier normalization is not the current gamma-frailty estimator.](figures/fig_neg_control_synthetic.png){#fig:neg_control_synthetic}

#### S4.2.2 Empirical negative control: age-shift construction

The empirical negative control (main-text Figure 6 and Figure @fig:neg_control_20yr) repurposes registry cohorts to create a **pseudo-null comparison** while inducing large baseline hazard differences via 10–20 year age shifts. Because these are complete strata within the archived September 2025 extract, before the product restriction used for SI S6, rather than selectively sampled subcohorts, their construction introduces no additional selective subsampling; this does not imply limited subsequent frailty depletion or weak identification. The goal here is to test end-to-end KCOR behavior, not to use the empirical geometry as proof that all confounding has been removed.

Parameter values and scripts are summarized in Table @tbl:si_sim_params.

This construction compares age groups within the same underlying vaccination category (or all categories pooled). The archived vaccination subgroup counts include doses recorded through the end of the enrollment week, so subgroup membership can depend on vaccination after follow-up began. Flatness requires proportional underlying depletion-neutralized hazard trajectories, not merely equal treatment status.

The historical synthetic illustration in Section S4.2.1 deliberately varies frailty-mixture weights to induce different curvature; it used an earlier normalization.

### S4.3 Positive control: injected effect

Positive controls are used to verify that KCOR responds appropriately when a true effect is present. Starting from a negative-control simulation with no treatment effect, a known multiplicative hazard shift is injected into one cohort over a prespecified time window. Table 9 checks whether the anchored week-80 endpoint moves in the direction of the injected marginal hazard change.

Parameter values and scripts are summarized in Table @tbl:si_sim_params.

The treatment cohort's weekly hazard among survivors follows its unperturbed curve outside the effect window and is multiplied by $r$ within it. The control cohort follows its own unperturbed curve throughout.

### S4.4 Sensitivity analysis parameters

Sensitivity analyses perturb skip weeks, quiet-window placement and omission of individual quiet windows over prespecified ranges. For the optional NPH module, vary the supplied exponent and refit with other design choices fixed. Report the sensitivity of the substantive KCOR conclusion over the exponents examined.

Parameter values and scripts are summarized in Table @tbl:si_sim_params.

The Czech all-ages sweep uses the current ordinary estimator and the supplied all-ages population, with optional nonlinear wave correction inactive. The sweep crosses seven quiet-window start offsets (-12 to +12 weeks relative to 2023-01, in four-week steps, ending at 2023-52) with reference lengths of two to eight accumulating weeks. The reporting date is one year after each enrollment, rounded to the nearest calendar Monday.

<!-- czech-sensitivity-results:start -->

The sweep returned 1,323 of 1,323 point estimates across 27 configured comparisons. In 15 comparisons, the grid had values on both sides of one. The overall range was 0.705 to 1.587. In the three displayed 2021-24 comparisons, the largest KCOR span from shifting the quiet-window start at a fixed reference was 0.012. The largest span from varying the reference at a fixed quiet window was 0.148. Full grids, fit statuses and the reproduction script are in the analysis/sensitivity directory.

![Anchored KCOR point estimates on June 13, 2022 for the three Czech 2021-24 all-ages dose comparisons. Rows vary reference length and columns vary the quiet-window start. All panels use a shared color scale centered at one. The exploratory weekly residual screen flagged at least one dose group in 189 of 189 dose-pair and quiet-window combinations in the full sweep.](figures/fig_sensitivity_overview.png){#fig:sensitivity_overview}

<!-- czech-sensitivity-results:end -->

The earlier sensitivity grid and its residual-screen status are archived with the joint-rate edition.

### S4.5 Tail-sampling / bimodal selection (adversarial selection geometry)

This adversarial simulation evaluates KCOR under extreme but controlled violations of typical cohort-selection geometry. Two cohorts are constructed to share identical mean frailty while differing sharply in how risk is distributed, using mid-quantile sampling versus a low/high-tail mixture. This historical single-quiet-window experiment stress-tests depletion normalization when frailty heterogeneity is concentrated in the tails rather than smoothly distributed.

- **Mid-sampled cohort**: frailty restricted to central quantiles (e.g., 25th–75th percentile) and renormalized to mean 1.
- **Tail-sampled cohort**: half the cohort was sampled from the bottom 15% and half from the top 15% of the underlying lognormal. The combined sample was divided by its sample mean.

Parameter values and scripts are summarized in Table @tbl:si_sim_params.

Both cohorts share the same baseline hazard $h_0(t)$ and have no treatment effect (negative-control version). Positive-control versions are also generated by applying a known hazard multiplier in a prespecified window. Frailty assignment and mortality use separate random streams. Under the earlier fitter, using elapsed time after the stabilization skip, the median anchored KCOR over weeks 20–100 is 1.020 in the null, 1.104 for the 1.2 multiplier, and 0.986 for the 0.8 multiplier. The single-run benefit contrast is below one but misses the historical 0.95 criterion. The results also report KCOR drift, fitted parameters, cumulative-hazard fit error and linearity diagnostics. The current early-calibrated coverage study in SI S8 uses a separate no-wave gamma-frailty design.

### S4.6 Joint frailty and treatment-effect simulation

This simulation evaluates KCOR under conditions in which **both selection-induced depletion (frailty heterogeneity)** and a **true treatment effect (harm or benefit)** are present simultaneously. The purpose is to assess whether KCOR can (i) correctly identify and neutralize frailty-driven curvature using aligned quiet windows and (ii) detect a true treatment effect outside that period without confounding the two mechanisms.

This joint simulation combines the selection-induced depletion mechanisms examined in Sections S4.2 and S4.5 with the injected-effect framework of Section S4.3.

The archived S7 experiment used the earlier single-window cumulative-hazard fitter, before the early-calibrated implementation. The generator (`test/sim_grid/code/generate_s7_sim.py`) used 260 weeks, nominal 2 million people per cohort, baseline hazard 0.002/week, frailty variances 0.3 and 0.8, two skipped weeks, and quiet weeks 80--140 (zero-based). It used deterministic expected deaths in a 60-bin gamma quantile approximation (quantiles 0.001--0.999). The historical bin masses sum to 0.998 but the initial opening risk is set to the nominal population, leaving 4,000 people per cohort unaccounted for in the first week. That week is within the two-week skip; the replay preserves the historical generating process, whereas a new generator should use consistent initial risk and mixture mass. The 13 scenarios combine step, ramp and bump shapes, multipliers 0.8 and 1.2, and early (10--25) or late (150--190) effect windows, plus a step-harm overlap variant (70--95). The same expected-death trajectories were refitted using elapsed time after the stabilization skip. Trajectories and fit diagnostics are in `test/sim_grid/out/s7_results.xlsx` and `test/sim_grid/out/s7_diagnostics.csv`; both fits reported numerical success in all 13 scenarios. These are historical diagnostic runs, not coverage or current-fitter recovery results.

#### Design

Two fixed cohorts are generated with identical baseline hazards but differing enrollment-time frailty variance. Individual hazards are multiplicatively scaled by a latent frailty term approximating a gamma distribution with unit mean and cohort-specific variance. The main-grid step and ramp effects use prescribed windows outside the quiet window. The Gaussian bumps have nonzero tails extending into it (the late 20% harm bump has multiplier 1.00222 at week 140). The additional stress variant deliberately overlaps the quiet window.

Formally, individual hazards are generated as

$$
h_i(t) = z_i \cdot h_0(t) \cdot r(t).
$$
{#eq:si_individual_hazard_with_effect}

where $z_i$ is individual frailty, $h_0(t)$ is a shared baseline hazard, and $r(t)$ is a time-localized multiplicative treatment effect applied to one cohort only.

## S5. Additional figures and diagnostics

This section provides diagnostic outputs and evaluation criteria for the simulations and control-test specifications defined in Section S4.

### S5.1 Fit diagnostics

For each cohort $d$, the revised fit produces diagnostic outputs including:

- **RMSE in hazard space**: Root mean squared error between observed and model-predicted hazards over the pooled quiet-window fit set.
- **Fitted parameters**: baseline scale parameter and cohort-specific enrollment-time frailty variance $\theta_{0,d}$.
- **Number of fit points**: pooled observations across quiet windows.
- **Offset diagnostics**: number, sign, and stability of reconstructed $\delta_i$ terms when the delta path is used. Report final-fit rather than initialization offsets. With a nonlinear survivor law, the raw gap discrepancy is in observed cumulative-hazard units and the applied increment is in baseline-exposure units.

For real-data Monte Carlo intervals, the resampling unit is one eligible person at enrollment. Each draw retains the complete record and contributes to the counts for its original cohort and follow-up weeks. Ordinary intervals condition on the observed birth-year and dose enrollment sizes; the overlapping age-shift control instead resamples the pooled disjoint components before rebuilding the overlapping groups (main text §2.9.1).

For the Czech 2021-W24 enrollment, the dose-0 cohort born in 1950–1959 had 37 scored quiet weeks across four windows and 3 gap entries. Its fitted opening rate was $5.93\times 10^{-4}$ per week, its frailty variance was 8.74, and its weekly hazard RMSE was $4.31\times 10^{-5}$.

### S5.2 Residual analysis

Fit residuals should be examined in hazard space. The integrated weekly prediction is defined in main-text §2.5. Define residuals:

$$
r_{d}(t)=h_d^{\mathrm{adj}}(t)-q_d(t;\hat{k}_d,\hat{\theta}_{0,d},\Delta_d(t)).
$$

- **Systematic patterns**: Residuals should be approximately random around zero. Systematic structure suggests model inadequacy.
- **Outliers**: Individual weeks with large residuals may indicate data quality issues or external shocks.
- **Autocorrelation**: Strong autocorrelation in residuals suggests the model is missing time-varying structure.

### S5.3 Parameter stability checks

Robustness of fitted parameters is assessed by:

- **Quiet-window perturbation**: Shift the quiet-window start/end by ±4 weeks and re-fit. Stable parameters should vary modestly and preserve the same qualitative interpretation.
- **Window omission**: Drop one quiet window at a time and verify that $\hat{\theta}_{0,d}$ and KCOR remain coherent.
- **Skip-weeks sensitivity**: Vary `SKIP_WEEKS` and verify KCOR trajectories remain qualitatively similar.
- **Gompertz sensitivity**: Check whether modest perturbations of $\gamma$ materially alter interpretation.
- **Optional NPH sensitivity.** Compare the same KCOR contrast at the proportional reference and across candidate exponents above one. Report how the conclusion and its uncertainty change.

### S5.4 Quiet-window perturbation scan (empirical Czech data)

The scan and its residual-screen results in the preceding review edition used the joint-rate estimator. The scan design remains available for replay.

### S5.5 Quiet-window overlay plots

Overlaying prespecified quiet windows on hazard and cumulative-hazard time series plots provides a visual diagnostic of window placement relative to mortality dynamics. The fit windows should:

- Avoid major epidemic waves or external mortality shocks
- Contain sufficient event counts for stable estimation
- Be interpretable after rebasing and, when relevant, after offset alignment

Visual inspection of quiet-window placement relative to mortality dynamics remains an essential diagnostic step, but it should be interpreted jointly with the formal multi-window and offset diagnostics described above.

### S5.6 Robustness to age stratification

![Empirical negative control with a 20-year age shift, births 1950–1959 versus 1930–1939, all vaccination statuses pooled, enrolled in ISO week 2021-W24. KCOR uses the early-calibrated estimator and the end of the fourth accumulating week as its reference. Shading gives pointwise 95% intervals from 999 matched person-bootstrap draws. The gray band marks provisional follow-up from 2024-W26. The point residual screen flagged 1930–1939. At least one contributing fit triggered the screen in 987 of 999 draws.](figures/fig3_neg_control_20yr_age_diff.png){#fig:neg_control_20yr}

The Czech 2022-W26 birth-band curves are in §S6.1.3.

## S6. Extended Czech empirical application

### S6.1 Empirical application with diagnostic validation: Czech Republic national registry mortality data

The Czech example illustrates numerical fits and diagnostic outcomes; it does not establish that all pre-specified identification criteria were satisfied. Substantive implications follow only if the identification assumptions hold. Throughout this subsection, observed divergences are interpreted strictly as properties of the estimator under real-world selection, not as intervention effects.

The purpose of this worked example is to illustrate anchored KCOR. Unless otherwise noted, KCOR curves in the Czech analyses are shown anchored at $t_0 = 4$ weeks for interpretability.

#### S6.1.1 Illustrative empirical context: COVID-19 mortality data

The COVID-19 vaccination period provides a natural empirical regime characterized by strong selection heterogeneity and non-proportional hazards, making it a useful illustration for the KCOR framework. During this period, vaccine uptake was voluntary, rapidly time-varying, and correlated with baseline health status, creating clear examples of selection-induced non-proportional hazards. The Czech Republic national mortality registry data exemplify this regime: voluntary uptake led to asymmetric selection at enrollment and to visibly different cohort hazard geometry over follow-up. Under the revised estimator, those differences are summarized through fitted $\theta_{0,d}$ values, aligned quiet-window behavior, depletion-normalized cumulative trajectories, and, when invoked, optional NPH diagnostics for the shared amplification exponent $\alpha$. The Czech application remains illustrative rather than validating; any NPH output should be interpreted as descriptive and model-calibrated rather than as direct biological evidence. While these examples illustrate KCOR's application, the method is general and applies to any retrospective cohort comparison where selection induces differential depletion dynamics.

The Czech replays held the retained quiet-window dates fixed. An earlier configuration recorded that 2023 showed the least apparent vaccine harm as a reason for favoring that period. The available records do not establish outcome-independent selection of the retained windows. The Czech bootstrap intervals are conditional on those dates and describe sampling and refitting variation for that choice.

**Czech population eligibility for the S6 application.** Unlike the archived age-shift controls and Table 8, this application uses the current product-restricted CMR extract. The converter (`code/KCOR_CMR.py`) restricts recorded birth-band starts to 1920 through 2005, retaining unknown birth years, and excludes records with a product code other than Pfizer-BioNTech or Moderna among the first four doses, across the available vaccination history. The pooled S6 comparisons use only records with known birth years for fitting, hazard accumulation and resampling. In the 2021-24 enrollment, this excludes 1,587,166 dose-0 records and no dose-2 records. The excluded records had no recorded vaccination date and their true dose status could not be verified. The rule includes post-enrollment products; at enrollment 2021-24, 363,033 otherwise eligible individuals had a disqualifying product in the enrollment week or later and none before enrollment. Of these, 354,604 had no earlier recorded dose among the first four. These counts quantify the potential for retrospective survivor selection, not its effect on KCOR. In the archived joint-rate sensitivity analysis, applying the same product restriction using only doses recorded before the enrollment week changed pooled anchored KCOR from 1.103 to 1.088. The paired change was −0.015 (95% bootstrap interval −0.020 to −0.010, 399 paired draws).

#### S6.1.2 Descriptive frailty-normalization behavior in the Czech application

The Czech application uses a two-week stabilization skip based on the original rationale that transient healthy-vaccinee selection due to vaccination deferral has an approximately four-day half-life and largely subsides over two weeks. This choice follows the [KCOR v7.5 specification](https://github.com/skirsch/KCOR/blob/626cf6ce3aa13635336bab9e8c00bdc405cbec0d/documentation/specs/KCORv7/KCORv7.5.md#dynamic-hve-bias).

For the 2021-W24 enrollment, Table @tbl:si_kcor_fixed_rate reports the end-of-follow-up dose-2 versus dose-0 comparison. Each 95% percentile interval uses 999 person-bootstrap refits. The same four accumulating weeks supply the early rate estimate and the comparison reference. At ages 60–69, the normalized dose-2/dose-0 cumulative hazard ratio was 0.299 at reference and 0.374 at the endpoint, giving anchored KCOR 1.249 [1.065, 1.491]. The weekly residual screen and signed-gap diagnostic qualify the estimates.

Table: Anchored KCOR (dose 2 versus dose 0) through 2024-W16 for Czech cohorts enrolled in 2021-W24. The residual screen counts draws with a flag in either cohort. The signed-gap check was unassessed for the listed doses because some draw-level gap offsets were unavailable. {#tbl:si_kcor_fixed_rate}

| Age in 2024 | KCOR [95% interval] | Point residual flag (dose) | Draws flagged | Gap check unassessed (dose) |
|---|---:|---|---:|---|
| 40–49 | 1.273 [0.983, 2.467] | None | 837/999 | 0, 2 |
| 50–59 | 1.199 [0.932, 1.746] | None | 847/999 | 0, 2 |
| 60–69 | 1.249 [1.065, 1.491] | None | 944/999 | None |
| 70–79 | 1.253 [1.150, 1.372] | 2 | 999/999 | None |
| 80–89 | 1.126 [1.060, 1.201] | 0, 2 | 999/999 | None |
| 90–99 | 1.020 [0.948, 1.103] | 2 | 999/999 | None |
| All ages with known birth year | 1.066 [1.025, 1.108] | 0, 2 | 999/999 | None |

Dose-2 point variance estimates were at the nonnegative boundary to numerical precision. Its bootstrap upper limits were 124.52 for ages 40–49 and 11.13 for ages 50–59. The estimates and intervals describe a fit under the early-calibrated working model. The pooled row fits a separate cohort of known birth years.

The stabilization-skip sensitivity below retains the same enrollment population, quiet-window dates and endpoint, but starts accumulation in 2021-W24, W26 or W28 for skips of zero, two or four weeks. The four-week reference ends in W27, W29 or W31, respectively. Larger skips therefore change both the modeled survivor origin and the calendar reference. The two-week choice remains prespecified; the descriptive contrast is sensitive to these alternative choices.

Table: Stabilization-skip sensitivity of anchored KCOR (dose 2 versus dose 0), 2021-W24 enrollment through 2024-W16, with 999 matched enrollment person-bootstrap draws. Dagger symbols (†) mark estimates with a point residual-screen flag in at least one dose. The zero-skip interval for ages 40–49 is unavailable because one draw had no dose-2 deaths in the four reference weeks. The pooled residual screen flagged 999, 999 and 992 draws respectively; the full diagnostics and paired differences are in `analysis/m231_matched/`. {#tbl:si_skip_sensitivity}

| Age in 2024 | Skip 0 weeks | Skip 2 weeks (default) | Skip 4 weeks |
|---|---:|---:|---:|
| 40–49 | 1.965 [unavailable]† | 1.273 [0.983, 2.467] | 1.004 [0.830, 1.326] |
| 50–59 | 1.489 [1.085, 2.164] | 1.199 [0.932, 1.746] | 1.129 [0.903, 1.652] |
| 60–69 | 1.323 [1.133, 1.600] | 1.249 [1.065, 1.491] | 1.061 [0.957, 1.272] |
| 70–79 | 1.379 [1.264, 1.506]† | 1.253 [1.150, 1.372]† | 1.102 [1.016, 1.197]† |
| 80–89 | 1.217 [1.142, 1.307]† | 1.126 [1.060, 1.201]† | 1.044 [0.984, 1.116]† |
| 90–99 | 1.002 [0.932, 1.085]† | 1.020 [0.948, 1.103]† | 1.003 [0.929, 1.090]† |
| All ages with known birth year | 1.116 [1.074, 1.158]† | 1.066 [1.025, 1.108]† | 0.993 [0.964, 1.032]† |

Table: Ratio of observed cumulative mortality hazards for dose 0 versus dose 2, Czech cohorts enrolled in 2021-24 (age in calendar year 2024). The pooled row uses records with known birth years. {#tbl:si_raw_hazards}

| Age band (years) | Dose 0 cumulative hazard | Dose 2 cumulative hazard | Ratio |
|---|---:|---:|---:|
| 40–49 | 0.005259 | 0.004117 | 1.2776 |
| 50–59 | 0.014968 | 0.009582 | 1.5621 |
| 60–69 | 0.045467 | 0.023134 | 1.9654 |
| 70–79 | 0.123042 | 0.057663 | 2.1338 |
| 80–89 | 0.306825 | 0.167247 | 1.8346 |
| 90–99 | 0.774155 | 0.516352 | 1.4993 |
| All ages with known birth year | 0.023158 | 0.073304 | 0.3159 |

The cumulative hazards sum the weekly negative log survival probabilities after the two-week stabilization skip (2021-26 through 2024-16 inclusive), before frailty normalization. The age bands use the supplied five-year birth groups combined into ten-year bands. Source: `data/Czech/KCOR_CMR.xlsx`, sheet `2021_24`; replay and results in `analysis/s6/`. The raw contrasts are descriptive.

#### S6.1.3 Illustrative application to national registry mortality data

The 2022-W26 example uses the same early-calibrated estimator. Figures @fig:si_allages, @fig:si_yob1930, @fig:si_yob1940 and @fig:si_yob1950 compare dose 2 and dose 3 with dose 0. The lines show anchored KCOR and shading gives pointwise 95% intervals from 999 person-bootstrap draws. The figures end at 2024-W34 and mark follow-up from 2024-W26 as provisional. The signed-gap diagnostic was not assessed for these curves. The residual diagnostics are available with the replays.

![All ages with known birth year. Dose 2 and dose 3 versus dose 0, Czech enrollment 2022-W26.](figures/kcor_realdata_allages_enroll2022w26_eval2023.png){#fig:si_allages}

![Birth years 1930–1934. Dose 2 and dose 3 versus dose 0, Czech enrollment 2022-W26.](figures/supplement/kcor_realdata_yob1930_enroll2022w26_eval2023.png){#fig:si_yob1930}

![Birth years 1940–1944. Dose 2 and dose 3 versus dose 0, Czech enrollment 2022-W26.](figures/supplement/kcor_realdata_yob1940_enroll2022w26_eval2023.png){#fig:si_yob1940}

![Birth years 1950–1954. Dose 2 and dose 3 versus dose 0, Czech enrollment 2022-W26.](figures/supplement/kcor_realdata_yob1950_enroll2022w26_eval2023.png){#fig:si_yob1950}

## S7. Computational environment and runtime notes

**Environment.** Python 3.11; key dependencies include numpy, scipy, pandas, and lifelines (for Cox-model comparisons), with plotting via matplotlib.

**Compute requirements.** The full simulation grid reproduces in approximately 1 hour 26 minutes on a 20-core CPU with 128 GB RAM; smaller subsets reproduce in minutes.

**Reproduction.** Running `make paper` checks the Czech sensitivity sweep against its source hashes, refreshes stale results, and renders the manuscript from the Markdown sources and linked figures. The Table 8 and S6 replays use the early-calibrated estimator and are recorded in `analysis/m231_matched/README.md`. The earlier sensitivity grids, Table 9 numerical results and other validation files are archived with the m200 estimator.



## S8. Validation of the current early-calibrated fitter

The early-calibrated coverage benchmark used the same 100 independently sampled no-wave populations of one million people each, with generating variances 4 and 0.5 and baseline rates 0.002 and 0.001 per week across the two ages. Quiet weeks were 2–26 and 35–52 (zero-based). Each of 199 person-history resamples held the four observed age-by-dose group sizes fixed, as in the ordinary workbook. The target for anchored KCOR at week 52 was 1.

The 95\% interval contained 1 in 96 of 100 datasets (exact 95\% interval for coverage, 90.1\%--98.9\%). Mean KCOR was 1.0019 [1.0001, 1.0036], and mean interval width was 0.0396 [0.0380, 0.0411]. Brackets on means are 95\% Monte Carlo intervals. Exact expected counts gave KCOR 1.000000. All four misses were above 1, and no cohort fits failed. The residual screen flagged 18 originals and 19,493 of 19,900 resampled histories. Coverage among screen-clear originals was 79/82. Both drawn histories and fitted endpoints agreed with the workbook check for three originals and five draws from each. The replay is in `analysis/current_validation/`.

A separate no-wave simulation used two cohorts of 50,000 and 100,000 people, with generating variances of 0 and 4, respectively. Across 120 datasets and 999 within-cohort bootstrap draws per dataset, the nominal 95\% interval covered the unanchored target of 0.25 in 104 of 120 datasets (86.7\%, exact 95\% Monte Carlo interval 79.3\%--92.2\%). The anchored interval covered its target of 1 in 109 of 120 datasets (90.8\%, 84.2\%--95.3\%). These measurements describe coverage for this simulation design.

## S9. Matched frailty-misspecification validation

The benchmark draws and reported statistics from the former joint-rate estimator are archived with its specification.

## S10. Table 8 contributing-fit diagnostics

All six point comparisons and all 999 bootstrap draws per comparison had at least one contributing fit triggering the weekly residual screen. All 2022-W06 comparisons had a contributing gap clamp in every draw. No 2021-W24 comparison had a contributing clamp. None of the 27 assessed signed-gap intervals lay wholly below zero. The 2022-W06 signed-gap diagnostic was unassessed because the opening window left too few pre-gap quiet observations to fit a separate variance.

## S11. Person-bootstrap implementation details

The resampling unit is the person, with each sampled copy carrying its complete observed history. In the ordinary disjoint-cohort analysis, the observed enrollment count in each comparison group is held fixed; this makes the interval conditional on those group counts. The original point estimate is not included in the bootstrap percentiles.

The ordinary workbook reports 95% percentile intervals from 999 person-bootstrap draws by default. Each draw reconstructs person death and survival histories within disjoint fixed enrollment groups, refits the ordinary estimator, and recomputes its reference ratio and pooling weights. The primary workbook enforces death-only risk-set accounting before aggregation; unexplained losses make the affected contrast unavailable. Nondeath exits are permitted only in an explicitly declared exit-capable sensitivity analysis (`KCOR_RISK_HISTORY_POLICY=allow_exits`), with the policy recorded in the output. The exit-capable calculation uses the opening risk set. Its hazard interpretation assumes deaths precede exits within each week. When within-week ordering is unknown, the result expresses the observed fraction of people in the opening risk set who died on the cumulative-hazard scale.

Overlapping age-shift control groups use their known disjoint components before rebuilding the overlapping groups. For standard converter workbooks, the disjoint birth-year, dose, sex and comorbidity strata (including unknown sex or birth year) are resampled once, and the reported all-ages and born-1960-or-later totals are reconstructed from the same sampled rows. Supplied totals for a complete extract must reconcile to the disjoint source counts; inconsistent totals are withheld without invalidating unrelated age-group results. In a declared partial extract (`KCOR_AGGREGATE_SCOPE=partial`), a valid wider supplied total may be used for the point estimate, but its joint person-bootstrap interval is unavailable if its constituent strata are missing. When no inclusive total is supplied in a partial extract, the aggregate of the supplied disjoint age groups is labeled "All available ages," with intervals for that same population. A supplied full total is not compared with an incomplete reconstructed total. For comparisons labeled "All available ages," the supplied birth-year groups and any explicitly recorded zero-enrollment groups are listed separately for the numerator and denominator. Supplied nested population totals must also have compatible weekly risk sets, deaths, and complementary population histories. An incompatible enrollment sheet yields unavailable intervals for that enrollment rather than disabling resampling of other supported enrollments. Where aggregate histories cannot determine the resampling units, the full interval is unavailable rather than replaced by a count-based interval. Event time and the reference are calculated from calendar weeks since enrollment; an incomplete fixed-cohort weekly history or a failed numerical normalization makes the affected contrast unavailable rather than shifting the reference or substituting an unnormalized estimate. Source birth-year, sex and comorbidity components are checked before aggregation; a truncated component with people remaining at risk is incomplete, not exhausted. The workbook records the normalization status, and affected pooled contrasts are not silently reweighted. The earlier analytical count-based interval is not used: uncertainty for anchored and unanchored KCOR is reported independently from complete valid refitted bootstrap draws, and is unavailable when the relevant point or required draws are unavailable. Exploratory residual-screen flags and unavailable screens are reported separately for the point estimate and bootstrap draws. Fit flags are retained for the point estimate and counted across draws; the configured fallback is not silently dropped from resampling. An interval involving flagged fits is labeled as such and is not evidence of identification.

The original bootstrap pilot used weekly Poisson resampling and compared its intervals with a KCOR estimate fitted to one reference dataset. Four scenarios reused the same expected death counts across simulated datasets; that design assessed resampling on fixed inputs and does not establish repeated-sampling coverage across independently sampled cohorts.
