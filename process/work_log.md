# Work Log

## 2026-06-01 - KCOR Monte Carlo CI for 2021_24 / 1940-1949

### What we did

- Updated the Monte Carlo pipeline so it can restrict the source cohort by raw birth-year range.
- Fixed Monte Carlo mode so `MC_ENROLLMENT_DATE` is not overwritten by YAML enrollment dates.
- Ran a 200-iteration full-pipeline bootstrap for enrollment `2021_24`, raw birth years `1940-1949`, aggregate rows off.
- KCOR refit the current KCOR7 gamma/theta normalization inside the Monte Carlo pipeline.

### Command / executable

```bash
PYTHONIOENCODING=utf-8 MONTE_CARLO=1 MC_ITERATIONS=200 MC_THREADS=8 \
MC_ENROLLMENT_DATE=2021_24 MC_YOB_START=1940 MC_YOB_END=1949 \
MC_INCLUDE_AGGREGATES=0 DATASET=Czech \
python3 code/KCOR_CMR.py data/Czech/records.csv data/Czech/KCOR_CMR_MC.xlsx

PYTHONIOENCODING=utf-8 MONTE_CARLO=1 MC_ITERATIONS=200 \
MC_ENROLLMENT_DATE=2021_24 MC_YOB_START=1940 MC_YOB_END=1949 \
MC_INCLUDE_AGGREGATES=0 DATASET=Czech \
python3 code/KCOR.py data/Czech/KCOR_CMR_MC.xlsx data/Czech/KCOR_MC.xlsx \
"Monte Carlo Analysis" KCOR_MC_summary.log
```

### Outputs

- `data/Czech/KCOR_CMR_MC.xlsx`
- `data/Czech/KCOR_MC.xlsx`
- `data/Czech/KCOR_MC_summary.log`
- `data/Czech/KCOR_summary.xlsx`

### Results

- Reporting date: `2022-06-13`.
- Output row `YearOfBirth=1940` represents raw birth years `1940-1949`.
- Focal `2 vs 0` result:
  - point estimate from original-data iteration `0`: `1.2234`;
  - percentile bootstrap CI from draws `1-199`: `[1.2104, 1.3748]`.
- The focal interval stayed above `1.0`.

### Next steps

- Use the workbooks/log above as the traceable source for this run.
- If a final submission needs higher precision, rerun with more bootstrap draws and record the command/results here.

## 2026-06-02 - Audited asymmetry of focal 2-vs-0 bootstrap CI

### What we did

- Re-extracted the `2021_24`, `YearOfBirth=1940`, `2 vs 0` reporting-date rows from `data/Czech/KCOR_MC.xlsx`.
- Checked where the original-data iteration `0` point estimate falls inside the bootstrap distribution from draws `1-199`.

### Command / executable

- Python extraction from `data/Czech/KCOR_MC.xlsx`, sheet `2021_24`.

### Outputs

- No new output artifact; results are from the existing Monte Carlo workbook.

### Results

- Reporting date: `2022-06-13`.
- Point estimate from iteration `0`: `1.2234055`.
- Bootstrap draws `1-199`: mean `1.28725`, median `1.28477`, percentile CI `[1.21037, 1.37480]`.
- The point estimate is at about the `6.5%` percentile of bootstrap draws, not literally at the `2.5%` lower bound, but low enough that the percentile interval looks presentation-sensitive.

### Next steps

- Before using this in a deck/submission, audit for point-estimate/bootstrap-path mismatch and consider a larger bootstrap run plus a bias-aware interval/reporting strategy.

## 2026-06-01 - KCOR MC CI asymmetry audit for 2021_24 / 1940-1949 / 2 vs 0

### What we did
- Added a Monte Carlo resampling hygiene fix in `code/KCOR_CMR.py`: iteration 0 and bootstrap samples now reset row indexes before downstream processing, avoiding duplicate-index artifacts after sampling with replacement.
- Re-ran focused full-pipeline MC audits for enrollment `2021_24`, raw birth years `1940-1949` (output bucket `YearOfBirth=1940`), aggregates disabled, at requested iteration counts 25, 100, 200, and 400.
- Compared percentile, basic bootstrap, and simple bias-corrected bootstrap intervals for the focal `2 vs 0` KCOR at `2022-06-13`.

### Command / executable
- CMR stage template:
  - `PYTHONIOENCODING=utf-8 MONTE_CARLO=1 MC_ITERATIONS=<N> MC_THREADS=8 MC_ENROLLMENT_DATE=2021_24 MC_YOB_START=1940 MC_YOB_END=1949 MC_INCLUDE_AGGREGATES=0 DATASET=Czech python3 code/KCOR_CMR.py data/Czech/records.csv data/Czech/KCOR_CMR_MC_audit_<N>.xlsx`
- KCOR stage template:
  - `PYTHONIOENCODING=utf-8 MONTE_CARLO=1 MC_ITERATIONS=<N> MC_ENROLLMENT_DATE=2021_24 MC_YOB_START=1940 MC_YOB_END=1949 MC_INCLUDE_AGGREGATES=0 DATASET=Czech python3 code/KCOR.py data/Czech/KCOR_CMR_MC_audit_<N>.xlsx data/Czech/KCOR_MC_audit_<N>.xlsx "Monte Carlo Audit n=<N>" KCOR_MC_audit_<N>_summary.log`

### Outputs
- `data/Czech/KCOR_CMR_MC_audit_25.xlsx`, `data/Czech/KCOR_MC_audit_25.xlsx`, `data/Czech/KCOR_MC_audit_25_summary.log`
- `data/Czech/KCOR_CMR_MC_audit_100.xlsx`, `data/Czech/KCOR_MC_audit_100.xlsx`, `data/Czech/KCOR_MC_audit_100_summary.log`
- `data/Czech/KCOR_CMR_MC_audit_200.xlsx`, `data/Czech/KCOR_MC_audit_200.xlsx`, `data/Czech/KCOR_MC_audit_200_summary.log`
- `data/Czech/KCOR_CMR_MC_audit_400.xlsx`, `data/Czech/KCOR_MC_audit_400.xlsx`, `data/Czech/KCOR_MC_audit_400_summary.log`
- `process/mc_audit_<N>_cmr.stdout.log` and `process/mc_audit_<N>_kcor.stdout.log`
- `process/kcor_mc_audit_2021_24_1940_2v0_counts.csv`
- `process/kcor_mc_audit_2021_24_1940_all_pairs_counts.csv`

### Results
- The asymmetry is stable across MC sizes and is not fixed by increasing from 25 to 400 iterations.
- Focal `2 vs 0` point estimate remained `1.223405504`; percentile CI moved from `[1.1997, 1.3952]` at 25 to `[1.1933, 1.3779]` at 400.
- In the 400-run, the bootstrap median was `1.283089477`, mean `1.285373827`, and the original-data point was at about the 9th percentile of bootstrap draws.
- `1 vs 0` shows the same upward bootstrap shift; `2 vs 1` is much more centered. This points to a dose-0 denominator/bootstrap-bias effect, not a one-off error isolated to `2 vs 0`.
- For the 400-run `2 vs 0`, alternative intervals were: percentile `[1.1933, 1.3779]`, basic bootstrap `[1.0689, 1.2535]`, simple BC `[1.1656, 1.2513]`.

### Next steps
- Do not present the percentile CI alone for the focal `2 vs 0` value without explaining the bootstrap shift; it makes the original estimate look suspiciously close to the lower bound.
- Prefer reporting a bias-aware interval (basic bootstrap or BC/BCa if jackknife acceleration is implemented) plus the bootstrap median/diagnostic note, or explicitly label the percentile CI as the percentile distribution interval rather than a centered CI around the original estimator.

## 2026-06-01 - KCOR MC summary reporting fix

### What we did
- Updated `code/KCOR.py` Monte Carlo summary reporting so iteration 0 is displayed as the original-data point estimate and excluded from bootstrap summary statistics.
- Added explicit `Bootstrap draws`, `Percentile 95% CI`, `Basic bootstrap 95% CI`, and `Point percentile in bootstrap draws` lines to the MC summary log.

### Command / executable
- Compile check: `python -m py_compile code\KCOR_CMR.py code\KCOR.py`
- Verification run: `PYTHONIOENCODING=utf-8 MONTE_CARLO=1 MC_ITERATIONS=25 MC_ENROLLMENT_DATE=2021_24 MC_YOB_START=1940 MC_YOB_END=1949 MC_INCLUDE_AGGREGATES=0 DATASET=Czech python3 code/KCOR.py data/Czech/KCOR_CMR_MC_audit_25.xlsx data/Czech/KCOR_MC_audit_25_summaryfix.xlsx "Monte Carlo Audit summary fix n=25" KCOR_MC_audit_25_summaryfix.log`

### Outputs
- Temporary summary-fix verification workbook/log were generated and removed after checking.
- `data/Czech/KCOR_summary.xlsx` was refreshed by the verification run.

### Results
- The focal 25-run `2 vs 0` summary now reports point estimate `1.2234`, bootstrap draws `24`, percentile CI `[1.1997, 1.3952]`, basic bootstrap CI `[1.0516, 1.2471]`, and point percentile `0.1250`.

### Next steps
- Future MC summary logs should use the new separated point/bootstrap reporting; use the basic or BC/BCa interval for deck/reporting if the percentile interval remains visually biased.

### 2026-11-29 — Parameter notation clarification
- What we did: Checked whether alpha denotes both NPH frailty amplification and Gompertz aging.
- Command / executable: rg searches of KCOR specifications, test/alpha/README.md, and code/KCOR.py.
- Outputs: Clarification in chat; no model changes.
- Results: Current code uses alpha for the dimensionless frailty-moment exponent, gamma for Gompertz log-hazard growth (default 0.085/year), and theta for gamma-frailty variance. Exact 8.5% annual growth corresponds to ln(1.085), whereas exp(0.085) gives about 8.87% annual growth.
- Next steps: Keep the three symbols distinct in explanations.

### 2026-12-01 — Coauthor anchor-sensitivity assessment
- What we did: Inspected supplied W20-W28 table and local KCOR fitting/normalization code; distinguished observed sensitivity from causal interpretation.
- Command / executable: Read master instructions, README and paper; rg and targeted Get-Content of code/KCOR.py. No analysis pipeline rerun.
- Outputs: Assessment in chat; no model or generated-result changes.
- Results: Final KCOR divides cumulative-hazard ratio by early-window ratio (code/KCOR.py:4353-4362). Current fit_theta0_gompertz also fixes k from early post-skip hazards (1142-1148, 1226-1236), then fits theta across quiet windows; this differs from manuscript joint-seed wording and cannot verify coauthor all-weeks fitted-k implementation. Screenshot W24 implies essentially identical unanchored ratios: 1.397*0.232=0.324104 and 0.965*0.336=0.324240. Anchor choice explains displayed endpoint change to rounding. Enrollment gradient alone does not identify a vaccine effect; fitting baseline to outcome-containing periods can absorb sustained effects.
- Next steps: Obtain exact coauthor code/config and fit masks; separate final-anchor replacement from refitting; propagate both through bootstrap and test known-null and known-effect simulations. Do not interpret either displayed normalization as independently established causal harm/benefit.

### 2026-12-01 — Anchor-only versus joint-refit audit and known-effect simulations
- What we did: Fetched origin and fast-forwarded main from 375a1d3 to 82f546c, preserving existing work-log edits. Added an independent factorial anchor/refit comparison without changing production code or YAML. Latest main adds critique/manuscript evidence, not a production-code change. Coauthor exact script remains unavailable.
- Command / executable: python test/anchor_refit/run_comparison.py --reps 100 --bootstrap 200 (stdout/stderr in test/anchor_refit/run.log); python test/anchor_refit/audit_outputs.py.
- Outputs: test/anchor_refit/REPORT.md, README.md, out/ CSVs/JSON manifests and two plots; docs/executables.md entry. Small empirical extraction cache retained for reproducibility; no large temporary exports or extra worktrees.
- Results: Seven exact expected-count scenarios plus 700 independently sampled datasets; W20/W24 Czech birth years 1950-1959 dose2/dose0 through Jan 1, 2023 plus 400 paired person-bootstrap datasets. NPH off; joint refit uses all weeks through endpoint. W24 A current=1.267052, B anchor-only=0.934848, C refit-only=1.344689, D both=0.995020. Known delayed sustained harm truth=1.392042 (rounded 1.3920); expected A/B/C/D=1.3716/0.9977/1.3658/0.9932. Fitted anchors can absorb known effects or reverse transient effects; early anchors also remove effects present at baseline. Numerical/discretization sensitivity and lower-bound theta frequencies retained. Output integrity/provenance audit passed; no causal or CI-coverage claim.
- Next steps: Reproduce coauthor screenshot once exact script/config/input version arrives; compare fitted objectives/windows and NPH, then run its implementation through the same known-effect tests. This independent audit does not reproduce the screenshot's 1.397/0.965 estimates.

### 2026-12-01 — PR6 m185 anchor replay, conditional fix, and Levi-Ladapo timing
- What we did: Fetched PR6 head 24040b00 without merging. Extracted minimal frozen m185 source/config, checked SHA-256 against coauthor manifest, and verified local CMR input hash. Replayed W20/W24 original points. Tested actual m185 with effect-contaminated and simulator-known clean fit windows; tested frozen k/theta from a genuine 104-week untreated calibration. Read supplied Levi-Ladapo PDF methods/results/limitations and rendered Figure 2.
- Command / executable: python test/anchor_refit/test_pr6_fix.py --reps 100; python test/anchor_refit/pr6_clean_windows.py; output-integrity/hash/known-truth assertions; wsl pdfinfo and pdftotext on C:/Users/stk/Downloads/leviladapo.pdf; pdftoppm page 7. Windows pymupdf unavailable; Poppler fallback succeeded.
- Outputs: test/anchor_refit/PR6_FINDINGS.md; pr6_source/ frozen files and manifest; pr6_out/ simulation estimates/summary/diagnostics, empirical_replay.json, known_clean_windows.json and audit.json; pr6_run.log; executable-guide updates.
- Results: W24 reproduced 1.396719531 / 0.964763298; W20 1.125338502 / 0.983118428. Actual m185 recovers null but fitted-k normalization absorbs sustained effects when all fitting weeks contain effects. Known clean windows recover later transient harm/delayed sustained harm; early transient remains biased. Genuine untreated calibration with frozen baseline and theta matches all seven expected-count trajectories (rtol 1e-6); 100 sampled datasets per scenario show small mean deviations. This adds identifying information, not an unconditional fix with the same post-treatment data. Archived residual flags occur in 977/999 W24 and 987/999 W20 draws. Audit passed; production unchanged.
- Paper check: DOI 10.1016/j.gloepi.2026.100296 compares Pfizer versus Moderna, not unvaccinated. Page 3 describes clear all-cause/CV/non-COVID curve separation at 30-40 days, not proof of instantaneous causal mortality effects. Lack of untreated comparator/residual confounding acknowledged on page 9. Concern about post-effect anchoring remains valid conditionally. For total effects, skipped early deaths/later cohort entry are separate limitations.
- Next steps: Decide whether defensible untreated calibration exists; do not construct it by restricting historical deaths to future vaccine recipients. Otherwise report baseline-relative KCOR and non-identification of total effects. Do not treat null recovery, tight fitted-anchor intervals or optimizer convergence as validation of causal effect recovery.

### 2026-12-01 — Identifiability with available Czech fields
- What we did: Checked the raw registry header and KCOR_CMR field handling to distinguish limitations of current post-enrollment KCOR from possible alternate study designs.
- Command / executable: Get-Content records.csv -TotalCount 1; rg DCCI/comorbidity/column handling in code/KCOR_CMR.py; consulted causal-inference identification/target-trial sources.
- Outputs: Explanation in chat; no model/data changes or additional simulation runs.
- Results: Raw file has age/year of birth, sex, dose dates/brands, recorded infection dates, hospitalization/ICU indicators and dates, death dates and DCCI; availability, timing and completeness as pretreatment covariates are not established by the header. Under flexible cohort baseline differences and arbitrary post-shot effects, KCOR cannot separate untreated baseline scale from sustained treatment multiplier; anchors do not solve identification. Prior calibration simulation adds genuine untreated information and is not an available-data fix. Alternate target-trial or natural-experiment identification requires explicit additional assumptions and design validation; raw file richness is not proof those conditions hold.
- Next steps: If pursuing total mortality effects, define initiation-time strategies and horizon, audit pretreatment covariate timing/completeness, and evaluate identification designs or transparent sensitivity bounds. Keep current KCOR as a conditional descriptive contrast unless an untreated baseline is independently justified.

### 2026-12-01 — Full Czech pretreatment covariate and alternate-design audit
- What we did: Scanned all 53 fields and 12,597,668 local raw rows, checked official Czech methodology, audited pretreatment timing/missingness, row identity, chronology and descriptive treatment overlap. Investigated demographic sentinels and dose-slot semantics separately. Assessed active-comparator and initiation/deferral designs.
- Command / executable: python test/causal_design_audit/audit_registry.py (400,000-row chunks); python test/causal_design_audit/check_demographics.py (500,000-row chunks); aggregate reconciliation assertions; official PDF downloaded and parsed with WSL pdftotext.
- Outputs: test/causal_design_audit/REPORT.md, source/czech_methodology.pdf and .txt, out/ aggregate CSV/JSON including manifest, run.log; docs/executables.md updated.
- Results: DCCI documented at positivity, not pre-vaccination; all 7,800,263 never-recorded-infected representative rows have DCCI=0. Of positive DCCI among 2021 initiators, 57.95% accompany post-shot first infection. 1,630,992 unknown-age records, only one recorded first dose, need provenance clarification. Pfizer/Moderna overlap is broad (97.61%/98.52% in coarse cells with >=20 each). Sequential initiation/deferral has ample coarse overlap but lacks convincing pretreatment health adjustment and daily timing. Aggregate counts/partitions reconciled. No causal effect estimated and production code unchanged.
- Next steps: Strongest feasible analysis is a conditional first-dose active-comparator brand study, which does not identify vaccination versus no vaccination. For credible total effects, obtain linked pre-index medical/healthcare-use/social/frailty histories, daily event dates and observation/denominator provenance; otherwise use explicit sensitivity analysis rather than an unconditional causal point estimate. Do not normalize away early effects or adjust indiscriminately for post-shot DCCI.

### 2026-12-03 — Prepared analysis artifacts for publication
- What we did: Reviewed and staged the requested corrected-hazard workbook, anchor/refit audit, causal-design audit, and supporting documentation for origin/main.
- Command / executable: git fetch origin; git diff --check; Python AST/JSON parsing and workbook ZIP integrity check.
- Results: Main matched origin/main before commit; source syntax, JSON and workbook package checks passed. Existing simulation audit reports record passed checks. Ignored Python caches were excluded. No production model changes or expensive simulation reruns.
- Next steps: Commit and push this reviewed snapshot; verify remote head.
- Publication check note: staged whitespace warnings are confined to the frozen PR6 source snapshot; preserved verbatim for provenance. The remaining staged files pass git diff --check.


## 2026-12-05 â€” Merge PR #6 and promote m206 to the default

- What we did: merged Jasmin's PR #6 (head 9218a2b5, merge ac6b23b5); at the user's explicit request promoted its verified m206 runtime, supporting modules, Czech identified-only configuration, and regression checks to the standard pipeline, labeled v7.7 (m206).
- Command / executable: m206 materializer verification; WSL pytest; test/test_bootstrap_only_intervals.py (19 draws); standard code/KCOR.py CLI (3 draws); current_validation/verify_workbook.py (three originals plus five draws each); make -n KCOR.
- Outputs: process/pr6-promotion/README.md, promoted-files.txt, workbook-check.json; local smoke workbooks and logs in the same directory.
- Results: candidate and root suites each 52 passed with one unchanged legacy CFR configuration failure reproduced before promotion; bootstrap and CLI checks passed; workbook replay maximum difference 2.22e-16. Fixed missing test helper/figure integration before final suite. Frozen sources verify after restoring LF bytes of unchanged Windows working copies. Prior local investigation changes preserved separately.
- Next steps: regenerate desired empirical outputs with the new default; existing workbooks remain historical. Coverage and causal limitations remain documented in m206. No full Czech production rerun was requested or performed.
- Cleanup: automatic approval review rejected removal of the owned review worktree and materialized copy (blocked by policy); retained 4,718,525,796 bytes until cleanup is permitted. Small validation outputs retained as evidence.
