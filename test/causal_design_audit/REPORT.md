# Czech pre-shot covariate and causal-design audit

Version 2 — 2026-12-01

## Decision

The public extract supports a substantial descriptive analysis and an assumption-sensitive causal analysis. It does not currently provide a convincing basis for an independently calibrated total vaccination-versus-no-vaccination mortality effect. This is a judgment about available identifying information, not a claim that every possible effect is mathematically unidentifiable under every assumption.

The most defensible feasible comparison is first-dose Pfizer versus Moderna in overlapping calendar-week and demographic strata. It estimates a relative brand effect, not the effect of vaccination versus no vaccination. The preferred framework for the latter question is sequential target-trial emulation of initiation versus a specified deferral strategy, ideally using linked pre-index healthcare histories and daily event dates. With this extract alone, present that analysis as sensitivity-dependent rather than a definitive point estimate.

KCOR can recover its intended quantity under a correctly specified, identified model. That requires more than goodness of fit: untreated cohort risk must be distinguishable from treatment effects. A sustained treatment multiplier can be absorbed into fitted baseline k; early normalization can divide out effects already present. Passing null simulations does not validate total-effect recovery. A treatment effect does not by itself invalidate every KCOR assumption, but post-treatment fitting cannot establish the necessary untreated baseline without additional restrictions or information.

## Data actually audited

Full read-only scan of `data/Czech/records.csv`, 1,417,858,285 bytes, SHA256 `fd8cf16b1d09f08ec3d1209135ebd651153ac7b4b9a4392927d3d68decad107b`.

- 12,597,668 rows and 53 fields; all row IDs unique.
- 12,125,969 representative rows after retaining first infection or no recorded infection; 471,699 repeat-infection rows excluded from person-level summaries. This follows the documented row model, not a recovered patient linkage key.
- 6,816,865 representative rows with first dose in 2021.
- Observed dates extend through 2024-W41, while Long COVID stops at 2024-W13. The last observed date is not proof of complete follow-up through that date.
- The current landing-page row count differs from this local extract. Counts here describe the hashed local file, not a newly downloaded replacement.

The official methodology describes IDs as random row identifiers, dates as ISO weeks, and birth years as five-year bands. Subsequent infection episodes cannot be linked back reliably using ID. An absence of a recorded infection is not proof of no infection. Sources: [official landing page](https://www.nzip.cz/data/2135-covid-19-prehled-populace), [official methodology](https://www.nzip.cz/data/isin-covid/metodicke-popisy/Otevrena-data-NR-26-30-covid-19-prehled-populace-2024-01.pdf), locally retained under `source/`.

## Pretreatment covariates

| Information | Audit result | Appropriate use |
|---|---|---|
| Age | Five-year birth bands; 1,630,992 representative rows use the unknown marker `-`. All 2021 initiators have known bands. | Baseline stratification, with residual within-band age differences. Restrict target population transparently; investigate unknown-age records. |
| Sex | 1,619,804 representative rows blank; none among 2021 initiators. | Baseline adjustment in known-demographic population; not proof missingness is ignorable. |
| Calendar time | Event weeks available; exact days absent. | Match/stratify tightly by calendar week; explicitly handle within-week timing uncertainty. |
| Recorded infection | 1,101,724 (16.16%) of 2021 initiators have first recorded infection strictly before vaccination; 2,572 in same week. | Prior recorded infection and time since that episode. Cannot reconstruct full reinfection histories or undetected infections. |
| Hospitalization/ICU/oxygen | Episode-specific COVID hospitalization fields, not full medical history. 69,381 (1.02%) of 2021 initiators have a first-infection hospitalization start before vaccination. | Prior COVID severity, using information known at baseline. An admission starting before baseline does not make its eventual duration, discharge date or subsequent ICU course baseline information. |
| Long COVID | First recorded week; 20,676 (0.30%) of 2021 initiators have it recorded before vaccination. | Baseline indicator only if strictly earlier; ascertainment is incomplete. |
| DCCI | Documented as “DCCI v době pozitivity” (DCCI at positivity), methodology p12; five-year healthcare-history calculation discussed pp14–15. | Not a general pre-vaccination comorbidity score. Require provider confirmation of exact as-of date before using even a pre-infection score. |
| Other health/social factors | No general diagnosis or medication history, routine-care utilization, nursing-home status, functional frailty, socioeconomic measures, GP registration or geography in these 53 fields. | Cannot adjust for these from this extract. |

**DCCI is the critical limitation.** All 7,800,263 representative rows without recorded infection have DCCI=0. Among 2021 initiators, positive DCCI occurs in 430,088 with first infection before vaccination, 951 in the same week, and 593,946 after vaccination. Thus 57.95% of positive scores in these initiators accompany a post-shot first infection. The zero pattern is not evidence that all those without infection are healthy. Adjusting for DCCI indiscriminately risks controlling for a post-treatment variable and differential ascertainment. Restricting to people who eventually test positive also uses future information and can select on treatment consequences.

This is more specific than a generic residual-confounding caveat. A separate Czech registry-linkage study found vaccination status associated with SES, unemployment, GP registration and district as well as age, sex and comorbidity. Those additional fields are absent here. That study demonstrates measured uptake differences in richer data; it does not establish the size or direction of bias in this mortality analysis. [Dzúrová et al., 2026](https://pubmed.ncbi.nlm.nih.gov/42302189/).

## Timing and consistency

- No malformed ISO-week values or date/brand mismatches in the audited columns.
- 260 representative rows have recorded death before first-dose week; 319 have death and first dose in the same week. There are 3,996 recorded deaths in vaccination week plus the next three weeks. These are descriptive counts across all first-dose years, not attributed vaccine deaths.
- 1,664 first-infection dates follow recorded death; 51 hospitalization starts follow death. Investigate administrative/reporting semantics and pre-specify handling.
- 827 representative rows have COVID death recorded but no LPZ all-cause death date. LPZ absence cannot simply be assumed perfect survival ascertainment without reconciliation.
- 169,388 third-dose records lack a second-dose entry; 168,921 have first brand CO04 (Janssen). This mostly reflects dose-slot/regimen semantics, not automatically erroneous missing doses. Full first-brand breakdown is in `demographics_followup.json`.
- Birth and sex nonblank counts alone understate missingness because unknown birth year is encoded as `-`.
- Among 1,630,992 unknown-age representative records, only one has any recorded first dose, while 63,695 have recorded deaths and 11,187 recorded infection. These are not a demonstrably comparable control population. Their inclusion/provenance requires clarification; the overlap audit excluded unknown ages.

## Feasible designs and their assumptions

### 1. Preferred feasible analysis: active-comparator first-dose new users

Define eligible people at first-dose initiation and compare CO01 (Pfizer) with CO02 (Moderna). Do not require later second doses, later survival, or exclusively mRNA future doses. Begin outcome follow-up at initiation; include early deaths rather than force an initial period to null. Compare standardized cumulative mortality risks/risk differences over pre-specified horizons (for example 4, 12 and 52 weeks), retaining the target population definition.

In the descriptive 2021 pool with known sex and birth-band starts 1900–1995, there are 4,881,042 Pfizer and 495,535 Moderna initiators. In cells defined by initiation week, five-year birth band, sex and prior recorded first infection, 97.61% of Pfizer and 98.52% of Moderna recipients fall in cells containing at least 20 recipients of each brand. This is good coarse common support, not proof of covariate balance or exchangeability. Narrower study windows and extra covariates require new overlap checks. The age rule excludes the mixed 2000–2004 band; it is not an exact age-18 threshold.

Necessary assumptions:

1. Within adjusted strata, brand assignment is unrelated to remaining baseline mortality risk. Unmeasured vaccination site, institutional residence, supply and frailty differences are credible threats; do not describe brands as randomized.
2. Consistent treatment strategy: an initial-brand comparison with subsequent care left to evolve estimates that policy contrast, not a pure isolated first-dose biological effect. A prescribed multi-dose regimen requires separate adherence strategies and adjustment.
3. Correct outcome ascertainment, comparable observation/censoring and adequate treatment overlap. Handle missing demographics and invalid timing transparently.
4. Weekly timing coarsening is addressed. A weekly model does not recover unknown days; quantify sensitivity to timing/exposure assumptions and same-week events. Starting follow-up the following week excludes early deaths and changes the target.
5. Interpret the comparison at the observed epidemic/coverage setting; it does not identify all population spillover effects of a vaccination program.

Both brands could have the same harmful or beneficial effect relative to no vaccination and show no difference. This design cannot supply KCOR's missing untreated anchor.

### 2. Preferred framework for total vaccination effect: sequential initiation versus deferral

At each eligibility time, compare previously unvaccinated, living, eligible people under two explicit strategies: initiate a specified vaccine regimen within a defined grace period versus defer for a specified interval. Specify whether the objective is short deferral or remaining unvaccinated for the entire horizon; these are different effects. Count mortality from the common eligibility time and estimate cumulative risk, including effects mediated through infection.

Do not classify controls by whether they remain unvaccinated in the future. Do not require treated people to survive until completing two doses. Grace-period strategies may require cloning/censoring/weighting, with eligibility, assignment and follow-up synchronized. Simply labeling everyone vaccinated during a week as treated at its start introduces look-ahead survival selection. Exact daily dates would materially improve this implementation. [Hernán et al., target-trial time-zero guidance](https://www.bmj.com/content/392/bmj-2025-084909).

The five checked calendar weeks (2021-W10/W20/W24/W30/W40) have broad measured-stratum overlap: 99.98% of initiating pool memberships lie in cells with at least 20 initiating and 20 noninitiating members. These are descriptive pool memberships, with people potentially repeated across weeks, not implemented trial assignments. Sample size is not the main obstacle.

Identification requires conditional exchangeability for initiation and subsequent adherence/censoring, positivity for the specified strategies, consistency and reliable ascertainment. Here that means assuming age bands, sex and sparse recorded COVID history adequately control acute illness postponement, frailty, healthcare use, institutional residence and social/geographic selection. The audit does not justify that assumption. Restricting to DCCI=0 does not solve it. Post-shot infection/hospitalization must not be inserted as ordinary baseline adjustment for a total effect; appropriate longitudinal methods would be needed if these variables guide subsequent treatment or censoring.

Use this extract for an explicitly assumption-sensitive exploratory emulation and quantitative bias analysis, not a definitive total-effect claim. Bounds require stated restrictions on confounding or timing; without informative restrictions, the identified range may be too broad to resolve direction.

### 3. Other proposed fixes

- Age-eligibility regression discontinuity would need exact age/cutoff eligibility and an audited rollout rule; five-year birth bands cannot implement a sharp exact-age cutoff design.
- Supply/site instruments would need external allocation records and defensible independence/exclusion assumptions; no usable instrument is established in this extract.
- Self-controlled comparisons do not automatically fix death-dependent exposure and survivor selection or distinguish sustained effects from calendar-time risk. A specialized design could address a narrower transient-effect question, not supply an assumption-free total effect.
- Pre-shot mortality in people selected by future vaccination conditions on survival to vaccination. It is not genuine untreated calibration for the future vaccine cohort.
- Current KCOR aggregation cannot be reused unchanged: it discards much episode information and filters on future vaccine brands. Rebuild prospective cohorts from raw records.

## Minimum useful data request

Request stable pseudonymous person linkage; exact vaccination/death dates and birth dates; explicit residence/insurance entry and exit and observation cutoff; all-cause diagnoses, hospitalizations, prescriptions and healthcare utilization measured strictly before each eligibility time; pre-index DCCI with reproducible cutoff; care-home/frailty and GP registration; location/site and socioeconomic measures; and linked complete infection history. Investigate unknown-demographic records and reconcile death sources. If a quasi-random rollout design is proposed, obtain its assignment records and rule rather than infer randomization from observed uptake.

## Reproduction and validation

Run `python test/causal_design_audit/audit_registry.py` and `python test/causal_design_audit/check_demographics.py` from repo root. Requires Python, pandas and numpy. Outputs are aggregate-only under `out/`; the full raw file is not copied. `manifest.json` records source and script hashes and repository revision. Aggregate checks verified 53 fields, row decomposition, field counts, distribution totals and all 2021 timing partitions. No causal mortality estimate or confidence interval was computed in this audit; no production KCOR code changed.
