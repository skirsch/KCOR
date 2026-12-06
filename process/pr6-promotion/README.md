# PR #6 merge and m206 default promotion

Date: 2026-12-05 (America/Los_Angeles).

PR #6 head `9218a2b5fc8755330fb5f5f738296f61f114b292` was merged as `ac6b23b5e7e96f54b36ec2838fe36cc340680ce7`. The user then authorized making m206 the default. Runtime sources, Czech configuration, and regression checks were promoted from the verified materialization; `promoted-files.txt` records those paths. KCOR's version label is now `v7.7 (m206)`. Makefile dependencies include the new runtime modules. The archived manuscripts and result workbooks were not replaced or regenerated.

## Verification

- Candidate and promoted root suite: 52 passed, one pre-existing failure in `test/CFR_old/test_qa_spot_check.py::test_czech_yaml_spot_expected_keys` (`KeyError: expected`). Reproduced that failure on the unchanged root before promotion. Root command: `.venv/bin/python -m pytest -q test --ignore=test/askrigor_reproduction` under WSL. Numerical quadrature and deprecation warnings remain.
- `.venv/bin/python test/test_bootstrap_only_intervals.py`: passed. Exercises 19 complete refits, exact anchored reference intervals, independently available unanchored intervals when an anchor is undefined, and no intervals when draws are disabled. These small runs verify mechanics, not coverage.
- Standard CLI smoke: `KCOR_BOOTSTRAP_DRAWS=3 KCOR_BOOTSTRAP_WORKERS=1 .venv/bin/python code/KCOR.py process/pr6-promotion/cli-input.xlsx process/pr6-promotion/cli-output.xlsx "Primary Analysis" cli-fit.log`. Input comes from `test_source_component_history.fixture()`. Validated 224 output rows, three valid draws where supported, person-bootstrap methods, and absence of analytic interval columns. Logs and smoke workbooks are retained locally in this directory.
- Candidate `analysis/current_validation/verify_workbook.py`: three independent datasets (0, 34, 64), each original plus five draws, pooled and two stratum results matched ordinary workbook processing within `2.22e-16`. See `workbook-check.json`.
- `make -n KCOR`: standard root target invokes promoted `code/KCOR.py`.
- Frozen m206 verification: 1415 m200 sources, 56 m201 overlay files, and 116 m206 overlay files passed. Existing Windows CRLF working copies of 51 unchanged base files were restored to their hash-verified LF bytes. No frozen manifests were changed.

During promotion, an initial test collection exposed a missing helper; the helper and the updated sensitivity figure reader were added before the final suite. An initial CLI smoke used a directory-qualified log argument incorrectly; the successful run uses the required basename above.

## Interpretation

The default now uses opening-survival calibration and full-refit person-history intervals (999 draws, five workers by default). Czech wave correction is identified-only, with no identified exponent. This promotion verifies integration and preserves the author's validation evidence; it does not establish universal interval coverage, exact parameter recovery in every random sample, or causal identification.

## Temporary artifacts

Automatic approval review rejected the attempted cleanup with “blocked by policy.” No deletion occurred. The clean review worktree `../KCOR-pr6-review` (2,644,726,723 bytes) and disposable materialization `tmp/pr6-m206-review` (2,073,799,073 bytes) are retained solely for this review and may be removed after the user or policy permits cleanup. Small smoke outputs and logs remain validation evidence.
