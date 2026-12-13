# Numerical evidence and reproduction

m205 introduced calibration of the opening baseline rate for each candidate frailty variance. The [current Czech replays](early_calibrated_replays/README.md) give Table 8, age-shift and S6 results. [Current-fitter validation](current_validation/README.md) gives the within-group bootstrap coverage study. The [fixed-rate replay report](fixed_rate_replays/README.md) documents the historical m201 estimator. The [m207 exponent sensitivity](alpha/czech-w24-example/current/README.md) updates the worked example with the early-calibrated fitter.

The older joint-rate Table 8, Table 9, age-shift, S6, sensitivity, exponent and validation results remain available in m200. These files can serve as comparisons for new runs. Use a new output directory with the existing source inputs and matched draw conventions when comparing candidate versions. Figures and tables cited as historical in the manuscript retain their original provenance.

The primary manuscript and Supplement are the Markdown sources. Run the standard paper build with matching Pandoc and pandoc-crossref versions and XeLaTeX.

- [Converter accounting correction (m209, 12.4)](converter_accounting/README.md): reproducible repair and audit of the historical prior-death export; unchanged analysis input preserved.
- Historical elapsed-time correction (m211, 13.2): the comparator grid, tail-sampling and S7 historical fits now use elapsed time after the skip. Reproduce the six-scenario grid with `python test/sim_grid/code/replay_elapsed_time.py --parent PATH_TO_M210`; run the respective generator scripts for the tail and S7 studies. See the [historical output provenance](../test/sim_grid/out/HISTORICAL-RESULTS.md) for the remaining archived results.
- Tail-sampling randomness (m212, 13.3): the reference cohort's mortality uses an independent child random stream. Reproduce the three single-run scenarios with `python test/sim_grid/code/generate_tail_sampling_sim.py`; the earlier frailty sample and tail-cohort histories are unchanged.

- [Czech stabilization-skip sensitivity (m214, 6.1)](s6/skip_sensitivity/README.md): 999 matched enrollment draws and full diagnostics for skips 0, 2 and 4, fixed S6 endpoint and prespecified two-week default.

- m215 (rounds 15–19): pair-eligible fallback weights and stricter comparable-sex Table 8 history validation; stable optional-wave baseline increments and narrower gap warning; correct ancillary count-ratio anchor. The Czech usual slice and Table 8 eligibility checks reproduce. KRF product history retained; Japanese roster and source exit policy remain deferred. DS-CMRR comparator workbook/plot and eight KM plots regenerated. DS-CMRR uses the same approximate Poisson/effective-count interval, now including the shared reference covariance. The point estimator and primary KCOR bootstrap are distinct from this comparator.
