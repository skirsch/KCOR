# Numerical evidence and reproduction

m205 calibrates the opening baseline rate for each candidate frailty variance. The [current Czech replays](early_calibrated_replays/README.md) give Table 8, age-shift and S6 results. [Current-fitter validation](current_validation/README.md) gives the within-group bootstrap coverage study. The [fixed-rate replay report](fixed_rate_replays/README.md) documents the historical m201 estimator.

The older joint-rate Table 8, Table 9, age-shift, S6, sensitivity, exponent and validation results remain available in m200. These files can serve as comparisons for new runs. Use a new output directory with the existing source inputs and matched draw conventions when comparing candidate versions. Figures and tables cited as historical in the manuscript retain their original provenance.

The primary manuscript and Supplement are the Markdown sources. Run the standard paper build with matching Pandoc and pandoc-crossref versions and XeLaTeX.
