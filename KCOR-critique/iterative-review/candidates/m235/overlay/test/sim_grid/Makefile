# Simulation Grid Makefile
# Run from root Makefile as: make sim_grid
#
# This test generates a prespecified simulation grid demonstrating:
# - Correct null behavior under selection-induced curvature
# - Detection of injected effects (hazard increase/decrease)
# - Failure modes and diagnostics under misspecification
#
# Six scenarios are implemented:
# 1. Gamma-frailty null (strong selection)
# 2. Injected hazard increase (r=1.2)
# 3. Injected hazard decrease (r=0.8)
# 4. Non-gamma frailty null (lognormal)
# 5. Quiet-window contamination
# 6. Sparse-events regime

MAKEFLAGS += --no-print-directory

ROOT := ../..
# Use passed PYTHON if provided, otherwise default to python3
PYTHON ?= python3
PY := $(PYTHON)
# Parallel scenario runs in generate_sim_grid.py (capped at number of scenarios; 6 = all scenarios at once)
SIM_GRID_MAX_WORKERS ?= 6

# Bootstrap coverage Monte Carlo (separate from the six-scenario operating-characteristics grid)
BOOTSTRAP_MAX_WORKERS ?= 20
BOOTSTRAP_N_SIM ?= 500
BOOTSTRAP_N_BOOT ?= 200

# Paths
CODE_DIR := $(ROOT)/test/sim_grid/code
DATA_DIR := $(ROOT)/test/sim_grid/data
OUT_DIR := $(ROOT)/test/sim_grid/out
FIG_DIR := $(ROOT)/documentation/preprint/figures

# Output files
SIM_DATA := $(DATA_DIR)/sim_grid_data.xlsx
SIM_RESULTS := $(OUT_DIR)/sim_grid_results.xlsx
SIM_DIAGNOSTICS := $(OUT_DIR)/sim_grid_diagnostics.csv
FIG_OVERVIEW := $(OUT_DIR)/fig_sim_grid_overview.png
FIG_DIAGNOSTICS := $(OUT_DIR)/fig_sim_grid_diagnostics.png

# S7 simulation files
S7_DATA := $(DATA_DIR)/s7_data.xlsx
S7_RESULTS := $(OUT_DIR)/s7_results.xlsx
S7_DIAGNOSTICS := $(OUT_DIR)/s7_diagnostics.csv
FIG_S7_OVERVIEW := $(OUT_DIR)/fig_s7_overview.png
FIG_S7_DIAGNOSTICS := $(OUT_DIR)/fig_s7_diagnostics.png

# Cox bias demonstration files
COX_BIAS_RESULTS := $(OUT_DIR)/cox_bias_results.csv
FIG_COX_BIAS_HR := $(OUT_DIR)/fig_cox_bias_hr_vs_theta.png
FIG_COX_BIAS_KCOR := $(OUT_DIR)/fig_cox_bias_kcor_vs_theta.png
COX_INTERVAL_DIR := $(ROOT)/analysis/cox_intervals
FIG_KCOR_BIAS := $(OUT_DIR)/fig_si_kcor_bias_vs_theta.png

.PHONY: all clean generate run figures copy-figures s7 s7-figures copy-s7-figures cox-bias cox-bias-figures copy-cox-bias-figures skip-weeks cohort-size rollout bootstrap_coverage bootstrap

all: copy-figures copy-s7-figures copy-cox-bias-figures skip-weeks cohort-size rollout

# Generate simulation data and run KCOR fitting
$(SIM_RESULTS) $(SIM_DIAGNOSTICS): $(CODE_DIR)/generate_sim_grid.py
	@mkdir -p $(DATA_DIR) $(OUT_DIR)
	$(PY) $(CODE_DIR)/generate_sim_grid.py \
		--output-data $(SIM_DATA) \
		--output-results $(SIM_RESULTS) \
		--output-diagnostics $(SIM_DIAGNOSTICS) \
		--max-workers $(SIM_GRID_MAX_WORKERS)

# Generate figures from results
$(FIG_OVERVIEW) $(FIG_DIAGNOSTICS): $(SIM_RESULTS) $(SIM_DIAGNOSTICS) $(CODE_DIR)/plot_sim_grid.py
	$(PY) $(CODE_DIR)/plot_sim_grid.py \
		--input-results $(SIM_RESULTS) \
		--input-diagnostics $(SIM_DIAGNOSTICS) \
		--output-overview $(FIG_OVERVIEW) \
		--output-diagnostics $(FIG_DIAGNOSTICS)

# Copy figures to preprint figures directory
copy-figures: $(FIG_OVERVIEW) $(FIG_DIAGNOSTICS)
	@mkdir -p $(FIG_DIR)
	cp $(FIG_OVERVIEW) $(FIG_DIR)/fig_sim_grid_overview.png
	cp $(FIG_DIAGNOSTICS) $(FIG_DIR)/fig_sim_grid_diagnostics.png
	@echo "Copied figures to $(FIG_DIR)"

# S7 simulation generation
$(S7_RESULTS) $(S7_DIAGNOSTICS): $(CODE_DIR)/generate_s7_sim.py
	@mkdir -p $(DATA_DIR) $(OUT_DIR)
	$(PY) $(CODE_DIR)/generate_s7_sim.py \
		--output-data $(S7_DATA) \
		--output-results $(S7_RESULTS) \
		--output-diagnostics $(S7_DIAGNOSTICS)

# S7 figures
$(FIG_S7_OVERVIEW) $(FIG_S7_DIAGNOSTICS): $(S7_RESULTS) $(S7_DIAGNOSTICS) $(CODE_DIR)/plot_s7_sim.py
	$(PY) $(CODE_DIR)/plot_s7_sim.py \
		--input-results $(S7_RESULTS) \
		--input-diagnostics $(S7_DIAGNOSTICS) \
		--output-overview $(FIG_S7_OVERVIEW) \
		--output-diagnostics $(FIG_S7_DIAGNOSTICS)

# Copy S7 figures
copy-s7-figures: $(FIG_S7_OVERVIEW) $(FIG_S7_DIAGNOSTICS)
	@mkdir -p $(FIG_DIR)
	cp $(FIG_S7_OVERVIEW) $(FIG_DIR)/fig_s7_overview.png
	cp $(FIG_S7_DIAGNOSTICS) $(FIG_DIR)/fig_s7_diagnostics.png
	@echo "Copied S7 figures to $(FIG_DIR)"

s7: $(S7_RESULTS)
	@echo "Generated S7 simulation data and results"

s7-figures: $(FIG_S7_OVERVIEW) $(FIG_S7_DIAGNOSTICS)
	@echo "Generated S7 figures: $(FIG_S7_OVERVIEW) $(FIG_S7_DIAGNOSTICS)"

# Cox bias simulation generation
$(COX_BIAS_RESULTS): $(CODE_DIR)/generate_cox_bias_sim.py
	@mkdir -p $(OUT_DIR)
	$(PY) $(CODE_DIR)/generate_cox_bias_sim.py \
		--output-results $(COX_BIAS_RESULTS)

# Cox bias figures
$(FIG_COX_BIAS_HR) $(FIG_COX_BIAS_KCOR) $(FIG_KCOR_BIAS): $(COX_BIAS_RESULTS) $(CODE_DIR)/plot_cox_bias_sim.py
	$(PY) $(CODE_DIR)/plot_cox_bias_sim.py \
		--input-results $(COX_BIAS_RESULTS) \
		--output-hr-figure $(FIG_COX_BIAS_HR) \
		--output-kcor-figure $(FIG_COX_BIAS_KCOR) \
		--output-bias-figure $(FIG_KCOR_BIAS)

# Copy Cox bias figures
copy-cox-bias-figures: $(FIG_COX_BIAS_HR) $(FIG_COX_BIAS_KCOR) $(FIG_KCOR_BIAS) $(COX_INTERVAL_DIR)/figure_intervals.py $(COX_INTERVAL_DIR)/figure_intervals.csv
	@mkdir -p $(FIG_DIR)
	cp $(FIG_COX_BIAS_HR) $(FIG_DIR)/fig_cox_bias_hr_vs_theta.png
	$(PY) $(COX_INTERVAL_DIR)/figure_intervals.py --intervals $(COX_INTERVAL_DIR)/figure_intervals.csv --output $(FIG_DIR)/fig_cox_bias_kcor_vs_theta.png
	cp $(FIG_KCOR_BIAS) $(FIG_DIR)/fig_si_kcor_bias_vs_theta.png
	@echo "Copied Cox bias figures to $(FIG_DIR)"

cox-bias: $(COX_BIAS_RESULTS)
	@echo "Generated Cox bias simulation results"

cox-bias-figures: $(FIG_COX_BIAS_HR) $(FIG_COX_BIAS_KCOR) $(FIG_KCOR_BIAS)
	@echo "Generated Cox bias figures: $(FIG_COX_BIAS_HR) $(FIG_COX_BIAS_KCOR) $(FIG_KCOR_BIAS)"

# Skip-weeks sensitivity figure
SKIP_WEEKS_FIG := $(OUT_DIR)/fig_skip_weeks_sensitivity.png

$(SKIP_WEEKS_FIG): $(CODE_DIR)/generate_skip_weeks_sensitivity.py
	@mkdir -p $(OUT_DIR)
	$(PY) $(CODE_DIR)/generate_skip_weeks_sensitivity.py --output-figure $(SKIP_WEEKS_FIG)

skip-weeks: $(SKIP_WEEKS_FIG)
	@mkdir -p $(FIG_DIR)
	cp $(SKIP_WEEKS_FIG) $(FIG_DIR)/fig_skip_weeks_sensitivity.png
	@echo "Generated and copied skip-weeks sensitivity figure"

# Cohort size sensitivity analysis
COHORT_SIZE_RESULTS := $(OUT_DIR)/cohort_size_sensitivity.csv

$(COHORT_SIZE_RESULTS): $(CODE_DIR)/generate_cohort_size_sim.py
	@mkdir -p $(OUT_DIR)
	$(PY) $(CODE_DIR)/generate_cohort_size_sim.py --output-results $(COHORT_SIZE_RESULTS)

cohort-size: $(COHORT_SIZE_RESULTS)
	@echo "Generated cohort size sensitivity analysis"

# Rollout design-mimic simulation
ROLLOUT_RESULTS := $(OUT_DIR)/rollout_sim_results.csv

$(ROLLOUT_RESULTS): $(CODE_DIR)/generate_rollout_sim.py
	@mkdir -p $(OUT_DIR)
	$(PY) $(CODE_DIR)/generate_rollout_sim.py --output-results $(ROLLOUT_RESULTS)

rollout: $(ROLLOUT_RESULTS)
	@echo "Generated rollout design-mimic simulation"

# Empirical bootstrap coverage (large MC) + figures under $(OUT_DIR)/
bootstrap_coverage:
	@mkdir -p $(OUT_DIR)
	$(PY) $(CODE_DIR)/compute_bootstrap_coverage.py \
		--max-workers $(BOOTSTRAP_MAX_WORKERS) \
		--n-simulations $(BOOTSTRAP_N_SIM) \
		--n-bootstrap $(BOOTSTRAP_N_BOOT) \
		--output $(OUT_DIR)/bootstrap_coverage.csv \
		--output-theta $(OUT_DIR)/bootstrap_coverage_theta.csv \
		--output-replicates $(OUT_DIR)/bootstrap_coverage_replicates.csv \
		--output-theta-replicates $(OUT_DIR)/bootstrap_coverage_theta_replicates.csv \
		--manifest $(OUT_DIR)/bootstrap_coverage_run.json
	$(PY) $(CODE_DIR)/plot_bootstrap_coverage.py --out-dir $(OUT_DIR) --pdf
	@echo "Bootstrap coverage complete; CSV + fig_bootstrap_*.png/.pdf under $(OUT_DIR)/"

bootstrap: bootstrap_coverage

generate: $(SIM_RESULTS)
	@echo "Generated simulation data and results"

figures: $(FIG_OVERVIEW) $(FIG_DIAGNOSTICS)
	@echo "Generated figures: $(FIG_OVERVIEW) $(FIG_DIAGNOSTICS)"

clean:
	rm -f $(DATA_DIR)/*.xlsx
	rm -f $(OUT_DIR)/*.xlsx
	rm -f $(OUT_DIR)/*.csv
	rm -f $(OUT_DIR)/*.png
	rm -f $(FIG_DIR)/fig_sim_grid_overview.png
	rm -f $(FIG_DIR)/fig_sim_grid_diagnostics.png
	rm -f $(FIG_DIR)/fig_s7_overview.png
	rm -f $(FIG_DIR)/fig_s7_diagnostics.png
	rm -f $(FIG_DIR)/fig_cox_bias_hr_vs_theta.png
	rm -f $(FIG_DIR)/fig_cox_bias_kcor_vs_theta.png
	rm -f $(FIG_DIR)/fig_si_kcor_bias_vs_theta.png

