# Czech enrollment sweep with two KCOR references

[The m201 early fixed-rate replay](january-fixed-rate/README.md) follows the same endpoint and matched resampling. The results below describe the archived joint-rate analysis.

The 2021-W24 comparison for births in 1950–1959 moves from **1.397 [1.216, 1.601]** with the four-week reference to **0.965 [0.924, 1.009]** with the fitted baseline reference. For the archived all-ages grouping, it moves from **1.136 [1.086, 1.193]** to **0.998 [0.981, 1.013]**. Both comparisons use the same dose-2 to dose-0 ratio of frailty-adjusted cumulative hazards through the week ending January 1, 2023. Within each enrollment, both references use the same 999 person-bootstrap draws and both baseline and frailty are refitted in each draw.

The four-week reference divides by the adjusted mortality ratio observed during the first four accumulating weeks, after the two-week stabilization skip. The fitted reference divides by the ratio of the baseline rates `k2/k0` estimated with the all-window joint fitter. The two denominators answer different questions about the same endpoint. This comparison uses proportional KCOR and provides evidence for evaluating the choice of reference. The reported intervals are pointwise and the enrollment cohorts overlap.

- [1950–1959, W20–W35 table](january_2023_reference_intervals_W20_W35_1950.md) and [full-precision values and diagnostics](january_2023_reference_intervals_W20_W35_1950.csv).
- [Archived all-ages grouping, W20–W28 values and diagnostics](january_2023_reference_intervals.csv). This historical grouping includes the unclassified birth-year stratum.

## Code and inputs

- [Fixed-endpoint calculation](check_january_endpoint.py) and [fitted-reference calculation](check_fitted_reference.py).
- [All-ages matched bootstrap](bootstrap_january_references.py), [birth-decade matched bootstrap](bootstrap_january_references_by_age.py), and [1950–1959 extension and table generator](bootstrap_january_enrollment_extension_1950.py).
- [Frozen m185 fitter](../../iterative%20review/candidates/m185/README.md), [run-specific Czech configuration](data/Czech/Czech.yaml), and recorded input hashes for [all ages](provenance/all-ages.json), [birth decades](provenance/by-age.json), and the [extension](provenance/1950-extension.json).

### Reproduce the archived run

The scripts retain the original working layout. In a scratch copy of the repository, copy this directory’s contents to `work/czech-enrollment-shift-points/` and put the materialized m185 `code/` directory there. Use the included run-specific `data/Czech/Czech.yaml` and resolve the root `data/Czech/` aggregate workbook and registry extract from Git LFS. The root workbook in the archived run was the same frozen input used for the original W20 and W24 cohorts. Check all input hashes against the run manifests.

The full refit also uses the original run’s workbooks at `work/czech-enrollment-shift-points/KCOR_CMR.xlsx`, `work/czech-enrollment-shift-points/KCOR_shift_points.xlsx`, and `work/czech-before-after-m185/revised.xlsx`. These workbook dependencies are retained with the local run archives. The checked-in point tables provide the inputs to the bootstrap scripts and the CSV results retain both anchors and their 95% intervals.

From the scratch repository root, with the project’s Python dependencies installed, run:

```text
cd work/czech-enrollment-shift-points
python bootstrap_january_references.py
python bootstrap_january_references_by_age.py --groups 1950
python bootstrap_january_enrollment_extension_1950.py
```

To regenerate the archived point table before bootstrapping, run `python check_january_endpoint.py` followed by `python check_fitted_reference.py`. The generation scripts save their draws and settings in `january_reference_draws*` directories.

The extension manifest preserves the hashes from the first W29–W35 run. The archived by-age helper and its 1950–1959 summary were updated afterward. All nine W20–W28 rows in the current summary match the combined table’s point estimates, anchors, fitted rates and interval limits to numerical precision. Start the extension in a scratch directory without the old checkpoint manifest so it records the files used for the new run.

| Packaged file | SHA-256 |
|---|---|
| `bootstrap_january_references_by_age.py` | `853ce7bb75a90fb5a82e9456fb2e746cc64b197cb20ccf5fd9d1c8a3b9e6c068` |
| `january_2023_reference_intervals_by_age_1950.csv` | `0c454a3f9d36d69795a70f12fed878328749083a8cacdee94a43958269a3192d` |
