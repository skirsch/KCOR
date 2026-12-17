### data/Czech directory

This directory contains the original Czech dataset (gzip compressed).

It also has the output files from the make scripts.

Analysis is in Excel and it uses data connections to these files.

The main xlsx output files are the CMR (fixed cohorts; the input to KCOR), KCOR (the main KCOR output), and variable (variable cohorts for other analysis like GLM).

### Preparing native Czech records and counts

Use **make convert DATASET=Czech** to prepare the standardized records file.

Before running native Czech count conversion, obtain the inclusive date through
which the source documents complete death reporting. Put that date in a YAML
sidecar under **observationEndDate**, in YYYY-MM-DD format. Pass the sidecar to
the converter using **KRF_OBSERVATION_SIDECAR**.

    make CMR DATASET=Czech KRF_OBSERVATION_SIDECAR=/path/to/mortality-coverage.yaml
    make monte_carlo DATASET=Czech KRF_OBSERVATION_SIDECAR=/path/to/mortality-coverage.yaml

Both converters keep weeks through the last complete ISO week within that
coverage. A dated vaccination or death record does not establish complete
mortality coverage through its week.
