#!/usr/bin/env python3s
"""
KCOR (Kirsch Cumulative Outcomes Ratio) Analysis Script v5.0

This script analyzes mortality data to compute KCOR values, which are ratios of cumulative
hazards between different dose groups, normalized to 1 at a baseline period.

METHODOLOGY OVERVIEW:
====================

1. DATA PREPROCESSING:
   - Filter data by enrollment date (derived from sheet name, e.g., "2021_24" = 2021, week 24)
   - Aggregate mortality data across sexes for each (YearOfBirth, Dose, DateDied) combination
   - Apply 8-week centered moving average to raw mortality rates for smoothing

2. SLOPE METRICS (Reporting only):
   - Total slope (diagnostic): For each birth-decade group, Alive-weighted average of dose-specific slopes
     at enrollment (t = 0): \( r_{\text{total}} = \frac{\sum_d A_d \, r_d}{\sum_d A_d} \). Printed for diagnostics only; it does
     not alter KCOR computations.

3. NORMALIZATION AND HAZARDS:
   - Legacy anchor-based slope removal and Czech-specific adjustments have been removed.
   - Slope normalization uses the slope8 method: quantile regression depletion-mode normalization for all cohorts.
     Fit window: enrollment_date to SLOPE_FIT_END_ISO (for highest dose, fit uses data from s >= SLOPE_FIT_DELAY_WEEKS).
     Application: normalization applied from s=0 (enrollment) for all cohorts.
     Fit depletion curve: log h(s) = C + k_∞*s + (k_0 - k_∞)*τ*(1 - e^(-s/τ))
     Normalization: h_norm = h * exp(-kb*s - (ka - kb)*tau*(1 - exp(-s/tau)))  [C term excluded so adjustment is 1 at s=0]
     Apply normalization at the hazard level only. Raw MR values are never modified.
   - Hazard is computed directly from raw MR: \( h = -\ln(1 - \text{MR}) \) with clipping for stability.

4. KCOR COMPUTATION:
   - KCOR = (CH_num / CH_den) normalized to 1 at week KCOR_NORMALIZATION_WEEKS (or first available week).
   - CH is the cumulative sum of weekly hazards.

5. UNCERTAINTY QUANTIFICATION:
   - 95% confidence intervals using proper uncertainty propagation
   - Accounts for baseline uncertainty and current time uncertainty
   - Uses binomial variance approximation: Var[D] ≈ D for death counts
   - CI bounds calculated on log scale then exponentiated for proper asymmetry

6. AGE STANDARDIZATION (Option 2+ - v4.2):
   - ASMR pooling across age groups using expected-deaths weights
   - Weights = smoothed mortality rate × person-time in quiet baseline window
   - Formula: w_a ∝ h_a × PT_a(W) where h_a = smoothed mean MR in quiet window W
   - Properly weights elderly age groups who contribute most to death burden
   - Provides population-level KCOR estimates reflecting actual mortality impact
   - FIXED in v4.2: Previous person-time only weighting over-weighted young people

KEY ASSUMPTIONS:
- Mortality rates follow exponential trends during observation period
- Baseline period (effective normalization week = KCOR_NORMALIZATION_WEEKS + DYNAMIC_HVE_SKIP_WEEKS) represents "normal" conditions
- Person-time = Alive (survivor function approximation)

INPUT WORKBOOK SCHEMA per sheet (e.g., '2021-13', '2021_24', '2022_06', ...):
    ISOweekDied, DateDied, YearOfBirth, Sex, Dose, Alive, Dead

OUTPUTS (two main sheets):
    - "by_dose": Individual dose curves with complete methodology transparency including:
      EnrollmentDate, Date, YearOfBirth, Dose, ISOweek, Dead, Alive, MR,
      hazard (raw), cum_hazard (raw cumulative), adj_cum_hazard (adjusted cumulative),
      Slope, Cum_deaths, Cumu_Person_Time, Time_Index
    - "dose_pairs": KCOR values for all dose comparisons with complete methodology transparency:
      EnrollmentDate, ISOweekDied, Date, YearOfBirth (0 = ASMR pooled, -3 = all ages ASMR, -2 = aggregated all ages), Dose_num, Dose_den,
      KCOR, CI_lower, CI_upper, hazard_num, cum_hazard_num, adj_cum_hazard_num, t_num,
      hazard_den, cum_hazard_den, adj_cum_hazard_den, t_den, abnormal_fit

USAGE:
    python KCOR.py KCOR_output.xlsx KCOR_processed_REAL.xlsx
    
DEPENDENCIES:
    pip install pandas numpy openpyxl

This approach provides robust, interpretable estimates of relative mortality risk
between vaccination groups while accounting for underlying time trends. Version 5.1
uses slope8 (quantile regression depletion-mode normalization) and direct hazard computation from raw MR.
"""

# Version information
VERSION = "v7.6"                # KCOR version number

# Version History:
# v4.0 - Initial implementation with slope correction applied to individual MRs then cumulated
# v4.1 - Enhanced with discrete cumulative-hazard transform for mathematical exactness
#        - Changed from simple cumsum(MR_adj) to cumsum(-ln(1 - MR_adj))
#        - Removes small-rate approximation limitation
#        - More robust for any mortality rate magnitude
# v4.2 - Fixed ASMR pooling with Option 2+ expected-deaths weights
#        - Changed from person-time weights to expected-deaths weights: w_a ∝ h_a × PT_a(W)
#        - Properly weights elderly age groups who contribute most to death burden
#        - Uses pooled quiet baseline window with smoothed mortality rates
#        - ASMR now reflects actual mortality impact rather than population size
# v4.3 - Added fine-tuning parameters for lowering the baseline value if the final KCOR value is below the minimum
#        - Implements KCOR scaling based on FINAL_KCOR_DATE and FINAL_KOR_MIN parameters
#        - Corrects for baseline normalization issues where unsafe vaccines create artificially high baseline mortality rates
# v4.4 - Added enrollment cohort 2022_47 with dose comparisons 4 vs 3,2,1,0
#        - Default processing now includes four cohorts: 2021_13, 2021_24, 2022_06, 2022_47
#        - Slope calculation simplified to single-window method (no dynamic anchors)
# v4.5 - Removed legacy anchor-based slope adjustments and Czech-specific corrections in favor of
#        - slope3 hazard-level normalization (slope2 windows with lowest-N averaging) and direct hazard computation from raw MR.
#        - (Note: slope3 was replaced by slope4 in v4.8)
# v4.6 - Added enrollment cohort 2021-W20 with dose comparisons 2 vs 1,0
#        - Default processing now includes five cohorts: 2021-13, 2021-W20, 2021-24, 2022-06, 2022-47
#        - Slope calculation simplified to single-window method (no dynamic anchors)
#        - Changed DYNAMIC_HVE_SKIP_WEEKS to 3 to start accumulating hazards/statistics from the 4th week of cumulated data.
# v4.7 - Implemented Slope3 method for improved slope estimation
#        - Instead of averaging all values in each window, now averages the lowest N values (default: 5)
#        - More robust to outliers and noise in the data
#        - Configurable via SLOPE3_MIN_VALUES parameter
#        - Added "All Ages" calculation (YearOfBirth = -2) that aggregates all ages into a single cohort
#        - Different from ASMR pooling: All Ages treats all ages as one cohort, while ASMR weights across age groups
#        - All Ages calculation displayed right after ASMR (direct) in console and summary outputs
# v4.8 - Replaced Slope3 with Slope4 method (2024-12-XX)
#        - Changed from averaging lowest N values to using geometric mean of all values in each window
#        - Geometric mean provides better representation of central tendency for hazard values
#        - More mathematically sound approach that naturally handles the multiplicative nature of hazard rates
#        - Removed SLOPE3_MIN_VALUES parameter (no longer needed)
# v4.9 - Replaced Slope4 with Slope5 independent flat-slope normalization method
#        - Single global baseline window automatically selected
#        - Each cohort normalized independently to achieve zero log-hazard slope using Quantile Regression (median)
#        - Each cohort's own drift slope β_c is estimated and removed, centered at pivot time t_0
#        - Normalization formula: h_c^norm(t) = e^{a_c} * e^{b_c*t} * h_c(t)
#        - Provides mathematically precise, reproducible method per KCOR_slope5_RMS.md specification
#        - Removed BASE_W1/BASE_W2/BASE_W3/BASE_W4 fixed windows (replaced with automatic selection)
# v5.0 - Replaced Slope5 with Slope6 time-centered linear/quadratic quantile regression normalization
#        - Fit window: 2022-01 to 2024-12 (same as slope5) for regression fitting
#        - Application window: enrollment_date to 2024-16 for determining centerpoint
#        - Time-centered approach: t_mean = mean(t) over application window, t_c = t - t_mean
#        - Linear median regression if b_lin >= 0, quadratic with c >= 0 if b_lin < 0
#        - Normalization: linear mode uses h_norm = h * exp(-b_lin * t_c)
#        - Normalization: quadratic mode uses h_norm = h * exp(-(b * t_c + c * t_c^2))
#        - Provides robust handling of depletion-driven curvature while preserving frailty model constraints
#        - Per kcor_slope6_spec.md and kcor_slope6_helpers.md specification
# v5.1 - Replaced quadratic mode with Slope7 depletion-mode normalization for b < 0 cohorts
#        - Uses Levenberg-Marquardt nonlinear least squares to fit exponential relaxation depletion curve
#        - Fit window = deployment window (enrollment to slope7_end_ISO)
#        - Time axis s = weeks since enrollment (no centering)
#        - Parameters: C, ka (k_0), kb (k_∞), tau (τ)
#        - Provides robust handling of depletion-driven curvature while preserving frailty model constraints
# v5.2 - Added Slope8 quantile regression method as diagnostic tool
#        - Uses quantile regression with check loss instead of L2 loss for robustness to outliers
#        - Uses scipy.optimize.minimize with L-BFGS-B method and finite bounds
#        - Fit window = deployment window (enrollment to SLOPE_FIT_END_ISO) for all doses
#        - Special case: For highest dose, fit uses data from s >= SLOPE_FIT_DELAY_WEEKS (default 15 weeks)
#        - Normalization applies from s=0 (enrollment) for all cohorts, including highest dose
#        - Results logged to debug CSV but not yet applied for normalization
#        - Provides alternative diagnostic method alongside linear, slope7 (TRF), and slope7 (LM)
# v5.3 - Switched to Slope8 as primary normalization method for all cohorts
#        - Replaces Slope6/Slope7 decision logic with Slope8 for all cohorts
#        - Tracks abnormal fits via optimizer diagnostics (status=5 or not success)
#        - Flags KCOR results affected by abnormal fits with asterisk (*) in console/log and summary spreadsheet
#        - Slope8 fit window starts later for highest dose, but normalization applied from s=0 for all cohorts
# v5.4 - Hybrid normalization method with conditional fit selection based on birth cohort
#        - Nonlinear (slope8) fit for cohorts born before SLOPE8_MAX_YOB (1940)
#        - Linear fit for cohorts born >= 1940 and "all ages" cohorts (YearOfBirth = -2)
#        - Fits skip SLOPE_FIT_DELAY_WEEKS (15 weeks) only for the latest/highest dose
#        - Nonlinear fit is left-based (no centering, t_mean=0) - fits from enrollment date
#        - Linear fit is center-based (uses t_mean) - fits centered around mean time
#        - In general, normalization adjusts exactly what we fit (same window)
#        - Exception: For the most recent/highest dose, fit uses data after skip weeks (SLOPE_FIT_DELAY_WEEKS)
#          but normalization is applied to the entire period (post enrollment and post DYNAMIC_HVE_SKIP_WEEKS)
# v6.0 - Gamma-frailty normalization (fits in cumulative-hazard space)
#        - 12/21/2025: v6.0 implementation started and completed (commit 96066f2).
#        - Fit (k, theta) per (EnrollmentDate, YearOfBirth, Dose) on quiet-window data (calendar ISO weeks)
#        - Normalize via H0(t) = (exp(theta * H_obs(t)) - 1) / theta, with theta -> 0 limit
#        - Uses exact discrete-time integrated hazard increments: ΔH = -log(1 - MR) (see hazard_from_mr)
#        - 560 KCOR commits since Jul 6, 2025
# v6.1 - COVID hazard adjustment for unvaccinated cohorts during specified ISO weeks (1/24/2026)
#        - Applies h'(t) = (h(t)-h0)/factor + h0 for COVID interval after start date and before end date
#        - where h0 is the hazard_raw value at the COVID_CORRECTION_START_DATE for the given YearOfBirth.
#        - The factor is specified in the dataset's yaml file, e.g., data/Czech/Czech.yaml.
#        - The adjustment is only applied only if the hazard_raw is greater than the h0 value for the given YearOfBirth.
#        - See documentation/specs/KCORv6/covid_adjustment.md for more details.
#        - Added quietWindow configuration to the dataset yaml file, e.g., data/Czech/Czech.yaml.
#        - Also computed -2 cohort at the hazard stage so the COVID correction is applied to all cohorts.
#        - 1/24/2026: v6.1 implementation started and completed.
#        - Noticed that for the 2021_24 cohort 2 v 0, the KCOR values are lower than before we introduced the gamma frailty
#        - On 12-21-25 after gamma frailty was introduced, the KCOR values for the 2021_24 cohort 2 v 0 was 1.1043 for all ages
#        - On 1-8-26 and later, the KCOR value changed to 1.0172 for All Ages, but it's at a different date (1 year post enrollment)
#        - There are a number of potential changes that could have caused this shift in the KCOR reported value for all ages.
#        - 1. We switched to the exact hazard transform equation: h(t) = -ln(1 - MR) 
#        - 2. We changed the quiet window which used to be (2022-24 to 2024-16) to a narrower window using the full CY 2023.
#        - 3. We changed the KCOR value reporting date in the summary.log to use 1 year post enrollment.
#        - The shift was caused by the window. In general, larger windows are better.
#        - Also, fixed bug so now config parameters set by the yaml file are printed in the summary.log whereas 
#        - before, they were taken from the defaults so this was very misleading.
#        - config parameters are now printed in the summary.log for the COVID correction.
# v6.2 - KCOR_CMR DCCI stratification update (3/11/2026)
#        - Preserved DCCI buckets 2 and 4 as separate strata in KCOR_CMR output.
#        - Removed prior collapse of DCCI 2-4 into DCCI 3.
#        - DCCI buckets used by KCOR_CMR are now {-1, 0, 1, 2, 3, 4, 5}.
# v7.1 - KCOR v7 stabilization update (3/19/2026)
#        - Added configurable degenerate-theta guard based on (theta0_max, relRMSE threshold).
#        - Logs degenerate fits and applies configurable action (default: set theta to 0.0).
#        - Added overflow-safe safeguards in frailty inversion and CI variance calculations.
# v7.2 - Gompertz theta0 estimation (3/20/2026)
#        - Replaced flat-k global fit with Gompertz+depletion model (fixed k from anchor weeks,
#          single-parameter theta0; t_rebased = t - DYNAMIC_HVE_SKIP_WEEKS in fitter).
#        - YAML: time_varying_theta.gompertz_gamma, k_anchor_weeks (see Czech.yaml).
#        - KCOR7_GOMPERTZ_UNIDENTIFIABLE when degenerate and gamma_per_week/k_hat > theta0_max/52.
#        - Summary gamma_frailty_fit: theta_fit_status, relRMSE_hazard_fit.
# v7.3 - Dataset YAML validation for theta windows (3/21/2026)
#        - Exit with error if any theta_estimation_windows entry has end ISO week before start
#          (no longer silently skipped).
# v7.4 - Delta-iteration theta0 estimator (3/23/2026)
#        - Replaced single-pass Gompertz theta fit with iterative gap-aware estimator:
#          seed bounded (k,theta) on first quiet window, then iterate theta with per-gap deltas.
#        - Added YAML config for k_anchor_tolerance and iteration controls
#          (convergence_tol, max_iterations) under time_varying_theta.
#        - Added diagnostics/warnings for k bound hits, weak identifiability, and negative-delta clamps.
# v7.5 - Theta diagnostics output expansion (3/24/2026)
#        - Added theta0_diagnostics sheet to KCOR.xlsx with per-cohort theta fit diagnostics,
#          including dynamic delta_raw_*/delta_applied_* wave columns and fallback-safe raw delta capture.
#        - Added theta0 status columns to dose_pairs and compact theta0 status summary metrics in KCOR_summary.xlsx.

"""
December 21, 2025 (KCOR reporting date is end of 2022):

Dose combination: 2 vs 0 [2021_24]
--------------------------------------------------
            YoB | KCOR [95% CI] |             KCOR_ns
--------------------------------------------------
  ASMR (direct)   |   1.1440 [1.130, 1.158] |  1.3105
  All Ages        |   1.1043 [1.092, 1.117] |  1.3668




Reference values for the Czech dataset for KCOR computed on 12/17/25 BEFORE gamma frailty was introduced into the code:

Dose combination: 2 vs 0 [2021_24]
--------------------------------------------------
            YoB | KCOR [95% CI] |             KCOR_ns | * |    ka_num    kb_num t_n    ka_den    kb_den t_d
--------------------------------------------------
  ASMR (direct)   |   1.2372 [1.222, 1.253] |  1.3105 |   |       ---       --- ---       ---       --- ---
  All Ages        |   1.2085 [1.195, 1.222] |  1.3668 |   |       ---       --- ---       ---       --- ---
  1920            |   1.4254 [1.373, 1.480] |  1.0391 |   |    -0.007     0.003  44     0.015    -0.009  49
  1930            |   1.1465 [1.123, 1.171] |  1.1917 |   |     0.003  9.57e-04  44     0.005    -0.003  49
  1940            |   1.1942 [1.170, 1.219] |  1.3874 |   |       ---       --- ---       ---       --- ---
  1950            |   1.4650 [1.425, 1.507] |  1.6773 |   
"""
import sys
import math
import os
import re
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
import logging
from datetime import datetime, timedelta
import tempfile
import shutil
import csv
import time
import statsmodels.api as sm
from scipy.optimize import brentq, least_squares, minimize
from scipy.special import betaln, gammaln

# Dependencies: pandas, numpy, openpyxl, statsmodels, scipy

# Core KCOR methodology parameters
# KCOR baseline normalization week (KCOR == 1 at effective normalization week = KCOR_NORMALIZATION_WEEKS + DYNAMIC_HVE_SKIP_WEEKS)
# Effective normalization week = KCOR_NORMALIZATION_WEEKS + DYNAMIC_HVE_SKIP_WEEKS. See also DYNAMIC_HVE_SKIP_WEEKS.

# this is the number of weeks of data to use in the KCOR normalization baseline computation. 
# the accumulation starts after DYNAMIC_HVE_SKIP_WEEKS. 
DEFAULT_GOMPERTZ_MAX_ITERATIONS = 50

KCOR_NORMALIZATION_WEEKS = 4     # Number of weeks of data to use to compute the KCOR normalization baseline. 

AGE_RANGE = 10                  # Bucket size for YearOfBirth aggregation (e.g., 10 -> 1920, 1930, ..., 2000)
POST_1960_COHORT_YOB = -60      # Special aggregate: people born in 1960 or later
SPECIAL_AGGREGATE_YOBS = {-2, POST_1960_COHORT_YOB}
SLOPE_ANCHOR_T = 0              # Enrollment week index for slope anchoring
EPS = 1e-12                     # Numerical floor to avoid log(0) and division by zero
NPH_IDENTITY_TOL = 1e-12
# HVE is gone after 2 weeks, so to be safe, start accumulating 
# hazards/statistics from the 3rd week of cumulated data.
DYNAMIC_HVE_SKIP_WEEKS = 2      
MR_DISPLAY_SCALE = 52 * 1e5     # Display-only scaling of MR columns (annualized per 100,000)
NEGATIVE_CONTROL_MODE = 0      # When 1, run negative-control age comparisons and skip normal output

# Slope6 method: Time-centered linear quantile regression normalization
# Uses a single global baseline window for fitting (2022-01 to 2024-12), then applies normalization
# using time-centered approach where t=0 is at the centerpoint of the application window
# (enrollment_date to 2024-16). Fits linear median regression first; if slope is negative,
# Uses slope8 quantile regression depletion-mode normalization to handle depletion-driven curvature.
# Quantile regression estimates baseline slope (median) rather than mean, reducing sensitivity to outliers.

# ---------------- Slope6 Configuration Parameters ----------------
SLOPE6_BASELINE_WINDOW_LENGTH_MIN = 30  # Minimum window length in weeks
SLOPE6_BASELINE_WINDOW_LENGTH_MAX = 60  # Maximum window length in weeks
SLOPE6_BASELINE_START_YEAR = 2023       # Focus on late calendar time (2023+)
SLOPE6_MIN_DATA_POINTS = 5              # Minimum data points required for quantile regression fit
SLOPE6_QUANTILE_TAU = 0.5               # Quantile level for quantile regression (0.5 = 50th percentile/median)
SLOPE_FIT_END_ISO = "2024-16"           # Single constant for fit window end (used for both fit and application windows)
SLOPE6_APPLICATION_END_ISO = SLOPE_FIT_END_ISO  # Rightmost endpoint for determining centerpoint (ISO week format)
# SLOPE7_END_ISO removed - no longer used (slope8 only)
ENABLE_NEGATIVE_SLOPE_FIT = 1           # Legacy flag, not used (slope8 always used)
SLOPE8_QUANTILE_TAU = 0.5               # Quantile level for slope8 quantile regression (0.5 = median)
SLOPE_FIT_DELAY_WEEKS = 15              # Delay in weeks for highest dose fit start (slope8 only)
SLOPE8_MAX_YOB = 1940                   # Maximum YearOfBirth for which slope8 is applied (cohorts >= 1940 use linear fit)

# Optional detailed debug logging for slope8 depletion-mode fits.
# When enabled, each attempted slope8 fit (per cohort) is logged as a CSV row to SLOPE_DEBUG_FILE,
# including summary statistics of the inputs and the fitted parameters.
SLOPE_DEBUG_ENABLED = True
# SLOPE_DEBUG_FILE is set in process_workbook() to the full path in the output directory

# Global dictionary to store ASMR weights per sheet (computed in build_kcor_rows)
# Key: sheet_name, Value: dict mapping YearOfBirth to weight
ASMR_WEIGHTS_BY_SHEET = {}  # (sheet, draw, numerator, denominator).


def _asmr_weights_for(sheet, mc_id=None, num=None, den=None):
    draw=None if mc_id is None or pd.isna(mc_id) else mc_id
    if num is not None and den is not None:
        return ASMR_WEIGHTS_BY_SHEET.get((sheet,draw,num,den),{})
    matches=[v for k,v in ASMR_WEIGHTS_BY_SHEET.items() if k[:2]==(sheet,draw)]
    return matches[0] if len(matches)==1 else {}


def is_special_aggregate_yob(yob):
    try:
        return int(yob) in SPECIAL_AGGREGATE_YOBS
    except (TypeError, ValueError):
        return False


from source_age_bands import is_source_age_key, source_age_label


def year_of_birth_label(yob, available_ages=False):
    try:
        yob_int = int(yob)
    except (TypeError, ValueError):
        return f"{yob}"
    if is_source_age_key(yob_int):
        return source_age_label(yob_int)
    if yob_int == 0:
        return "Age-pooled anchored KCOR"
    if yob_int == -3:
        return "All available ages pooled KCOR" if available_ages else "All ages pooled KCOR"
    if yob_int == -2:
        return "All available ages" if available_ages else "All Ages"
    if yob_int == POST_1960_COHORT_YOB:
        return "-60 (born 1960+)"
    if yob_int == -1:
        return "(unknown)"
    return f"{yob}"


def format_initial_params(C_init, ka_init, delta_k_init, tau_init):
    """
    Format initial parameter values for logging, converting to float or None.
    Handles None, NaN, and non-finite values consistently.
    
    Parameters
    ----------
    C_init, ka_init, delta_k_init, tau_init : float or None
        Initial parameter estimates
    
    Returns
    -------
    dict
        Dictionary with keys: C_init, ka_init, delta_k_init, tau_init
    """
    def _format_param(val):
        if val is None or (isinstance(val, (int, float, np.number)) and (np.isnan(val) or not np.isfinite(val))):
            return None
        return float(val)
    
    return {
        "C_init": _format_param(C_init),
        "ka_init": _format_param(ka_init),
        "delta_k_init": _format_param(delta_k_init),
        "tau_init": _format_param(tau_init),
    }

def make_slope8_initial_guess(s_valid, logh_valid):
    """
    Compute robust initial parameter guesses for slope8 depletion-mode fit using windowed OLS.
    
    Uses small OLS fits over early and late windows instead of single finite differences,
    dramatically reducing sensitivity to noise and outliers. 
    
    Conditional constraint: When k_0 < 0 (depletion case), enforces k_∞ ≥ k_0 (delta_k ≥ 0).
    When k_0 >= 0, allows k_inf < k_0 (delta_k can be negative).
    Gracefully falls back to global linear slope for non-depletion cases.
    
    Parameters
    ----------
    s_valid : array-like
        Time values (weeks since enrollment), already filtered for valid values
    logh_valid : array-like
        Log-hazard values aligned with s_valid, already filtered for valid values
    
    Returns
    -------
    tuple
        (C_init, k_0_init, delta_k_init, tau_init) - initial parameter estimates
    """
    s_valid = np.asarray(s_valid, dtype=float)
    logh_valid = np.asarray(logh_valid, dtype=float)
    
    # Step 0: Sort data to ensure proper ordering
    order = np.argsort(s_valid)
    s_valid = s_valid[order]
    logh_valid = logh_valid[order]
    
    n = len(s_valid)
    
    # Step 1: Global linear fit as baseline/fallback
    A = np.vstack([s_valid, np.ones_like(s_valid)]).T
    b_global, a_global = np.linalg.lstsq(A, logh_valid, rcond=None)[0]
    
    if n < 5:
        # Too few points: almost linear fallback
        C_init = float(a_global)
        k_0_init = float(b_global)
        delta_k_init = 1e-4
        tau_init = 10.0
        return C_init, k_0_init, delta_k_init, tau_init
    
    # Step 2: Early and late window OLS fits
    # Window size: ~1/3 of data but at least 3 points
    w = max(n // 3, 3)
    
    # Early window: first w points
    s_early = s_valid[:w]
    h_early = logh_valid[:w]
    b0, a0 = np.linalg.lstsq(
        np.vstack([s_early, np.ones_like(s_early)]).T,
        h_early,
        rcond=None
    )[0]
    
    # Late window: last w points
    s_late = s_valid[-w:]
    h_late = logh_valid[-w:]
    b_inf, a_inf = np.linalg.lstsq(
        np.vstack([s_late, np.ones_like(s_late)]).T,
        h_late,
        rcond=None
    )[0]
    
    # Step 3: Derive k_0_init and delta_k_init
    k_0_init = float(b0)
    k_inf_init = float(b_inf)
    
    # Conditional constraint: only enforce k_∞ ≥ k_0 when k_0 < 0 (depletion case)
    # When k_0 >= 0, allow k_inf < k_0 (delta_k can be negative)
    if k_0_init < 0:
        # Depletion case: enforce k_∞ ≥ k_0
        # If pattern is violated (slope more negative late than early), collapse to global slope
        if k_inf_init < k_0_init:
            # Use global slope as both and tiny curvature
            k_0_init = float(b_global)
            k_inf_init = float(b_global)
        delta_k_init = max(k_inf_init - k_0_init, 1e-4)  # small but >= 0 for depletion case
    else:
        # Non-depletion case (k_0 >= 0): allow delta_k to be negative
        delta_k_init = k_inf_init - k_0_init  # Can be negative
    
    # Step 4: Tau based on data span, clamped to reasonable range
    span = max(s_valid) - min(s_valid)
    if span <= 0:
        span = 10.0  # arbitrary small default
    tau_init = span / 3.0
    tau_init = min(max(tau_init, 2.0), 52.0)  # between 2 weeks and 1 year
    
    # Step 5: C from early intercept (evaluated at s=0)
    C_init = float(a0)
    
    return C_init, k_0_init, delta_k_init, tau_init

def log_slope7_fit_debug(record: dict) -> None:
    """
    Append a CSV-formatted debug record for a slope8 (or related) fit to SLOPE_DEBUG_FILE.
    Note: Function name kept as log_slope7_fit_debug for backward compatibility.
    We log summary stats of s_values and logh_values (min/max/mean) plus key fit parameters.
    Failures in logging are silently ignored so as not to affect the main pipeline.
    """
    if not SLOPE_DEBUG_ENABLED:
        return
    try:
        # Extract raw sequences if present and compute simple summaries
        s_vals = record.pop("s_values", None)
        logh_vals = record.pop("logh_values", None)

        def _summaries(arr):
            if arr is None:
                return (None, None, None)
            a = np.asarray(list(arr), dtype=float)
            if a.size == 0 or not np.isfinite(a).any():
                return (None, None, None)
            a = a[np.isfinite(a)]
            if a.size == 0:
                return (None, None, None)
            return (float(a.min()), float(a.max()), float(a.mean()))

        s_min, s_max, s_mean = _summaries(s_vals)
        lh_min, lh_max, lh_mean = _summaries(logh_vals)

        # Standardized column order for easy comparison
        columns = [
            "enrollment_date",
            "mode",
            "YearOfBirth",
            "Dose",
            "n_points",
            "b_original",
            "C",
            "ka",
            "kb",
            "tau",
            "rms_error",
            "mad_error",
            "medae",
            "rmedae",
            "fit_quality",
            "note",
            "error",
            "C_init",
            "ka_init",
            "delta_k_init",
            "tau_init",
            "s_min",
            "s_max",
            "s_mean",
            "logh_min",
            "logh_max",
            "logh_mean",
            "h_first1",
            "h_first2",
            "h_last2",
            "h_last1",
            "t_first1",
            "t_first2",
            "t_last2",
            "t_last1",
            "iso_week_first",
            "iso_week_last",
            "optimizer_success",
            "optimizer_fun",
            "optimizer_nfev",
            "optimizer_nit",
            "optimizer_message",
            "optimizer_status",
            "optimizer_status_meaning",
            "optimizer_warnflag",
            "optimizer_grad_norm",
            "failure_detail",
            "param_C_valid",
            "param_ka_valid",
            "param_kb_valid",
            "param_tau_valid",
        ]

        # Prepare row dict with defaults
        row = {col: None for col in columns}
        for k, v in record.items():
            if k not in row:
                continue
            if isinstance(v, np.generic):
                row[k] = v.item()
            elif isinstance(v, datetime):
                row[k] = v.isoformat()
            else:
                row[k] = v

        # Inject summaries
        row["s_min"] = s_min
        row["s_max"] = s_max
        row["s_mean"] = s_mean
        row["logh_min"] = lh_min
        row["logh_max"] = lh_max
        row["logh_mean"] = lh_mean
        
        # Extract and log first/last few h(t) values for debugging
        h_vals = record.pop("h_values", None)
        if h_vals is not None and len(h_vals) > 0:
            h_arr = np.asarray(list(h_vals), dtype=float)
            h_arr = h_arr[np.isfinite(h_arr)]
            if len(h_arr) >= 2:
                # First 2 and last 2 h(t) values
                row["h_first1"] = float(h_arr[0]) if len(h_arr) > 0 else None
                row["h_first2"] = float(h_arr[1]) if len(h_arr) > 1 else None
                row["h_last2"] = float(h_arr[-2]) if len(h_arr) >= 2 else None
                row["h_last1"] = float(h_arr[-1]) if len(h_arr) >= 1 else None
            else:
                row["h_first1"] = float(h_arr[0]) if len(h_arr) > 0 else None
                row["h_first2"] = None
                row["h_last2"] = None
                row["h_last1"] = float(h_arr[-1]) if len(h_arr) > 0 else None
        else:
            row["h_first1"] = None
            row["h_first2"] = None
            row["h_last2"] = None
            row["h_last1"] = None
        
        # Extract and log first/last few time values for debugging
        if s_vals is not None and len(s_vals) > 0:
            s_arr = np.asarray(list(s_vals), dtype=float)
            s_arr = s_arr[np.isfinite(s_arr)]
            if len(s_arr) >= 2:
                row["t_first1"] = float(s_arr[0]) if len(s_arr) > 0 else None
                row["t_first2"] = float(s_arr[1]) if len(s_arr) > 1 else None
                row["t_last2"] = float(s_arr[-2]) if len(s_arr) >= 2 else None
                row["t_last1"] = float(s_arr[-1]) if len(s_arr) >= 1 else None
            else:
                row["t_first1"] = float(s_arr[0]) if len(s_arr) > 0 else None
                row["t_first2"] = None
                row["t_last2"] = None
                row["t_last1"] = float(s_arr[-1]) if len(s_arr) > 0 else None
        else:
            row["t_first1"] = None
            row["t_first2"] = None
            row["t_last2"] = None
            row["t_last1"] = None
        
        # Extract and log first/last ISO weeks used in fit
        iso_weeks_used = record.pop("iso_weeks_used", None)
        if iso_weeks_used is not None and len(iso_weeks_used) > 0:
            row["iso_week_first"] = str(iso_weeks_used[0]) if len(iso_weeks_used) > 0 else None
            row["iso_week_last"] = str(iso_weeks_used[-1]) if len(iso_weeks_used) > 0 else None
        else:
            row["iso_week_first"] = None
            row["iso_week_last"] = None

        # Append to CSV, writing header if file is new/empty or if header needs updating
        file_exists = Path(SLOPE_DEBUG_FILE).is_file()
        write_header = (not file_exists) or (Path(SLOPE_DEBUG_FILE).stat().st_size == 0)
        
        # Check if header needs updating (if file exists but header doesn't match)
        if file_exists and not write_header:
            try:
                with open(SLOPE_DEBUG_FILE, "r", newline="", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    first_line = next(reader, None)
                    if first_line is not None:
                        existing_columns = first_line
                        # Check if all required columns are present
                        missing_columns = [col for col in columns if col not in existing_columns]
                        if missing_columns:
                            # Header is outdated, need to rewrite file with new header
                            # Read all existing data
                            f.seek(0)
                            existing_data = list(csv.DictReader(f))
                            # Rewrite file with new header
                            with open(SLOPE_DEBUG_FILE, "w", newline="", encoding="utf-8") as fw:
                                writer = csv.DictWriter(fw, fieldnames=columns)
                                writer.writeheader()
                                # Write existing data (only columns that exist in both)
                                for old_row in existing_data:
                                    new_row = {col: old_row.get(col, None) for col in columns}
                                    writer.writerow(new_row)
                            write_header = False  # Don't write header again, we just rewrote it
            except Exception:
                # If we can't read/update the header, just append (best effort)
                pass

        with open(SLOPE_DEBUG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
    except Exception:
        # Debug logging must never break the main computation
        return

def get_reporting_date(enrollment_date_str):
    """Compute reporting date as 1 year from enrollment date, rounded to nearest Monday.
    
    Since all data is weekly (Monday-based), we ensure the reporting date is a Monday
    to match valid weekly dates in the data.
    
    Args:
        enrollment_date_str: Enrollment date string (e.g., '2021_24' or '2021-24')
    
    Returns:
        Reporting date string in YYYY-MM-DD format (always a Monday), or None if enrollment date cannot be parsed
    """
    try:
        enrollment_date = _parse_enrollment_date(enrollment_date_str)
        # Add exactly 1 year (handles leap years correctly)
        reporting_date = pd.Timestamp(enrollment_date) + pd.DateOffset(years=1)
        # Round to nearest Monday (since all weekly data is Monday-based)
        # Get days since previous Monday (Monday = 0, Sunday = 6)
        days_since_monday = reporting_date.weekday()
        if days_since_monday > 3:  # Thursday or later, round forward to next Monday
            days_to_add = 7 - days_since_monday
            reporting_date = reporting_date + timedelta(days=days_to_add)
        else:  # Monday through Wednesday, round back to previous Monday
            reporting_date = reporting_date - timedelta(days=days_since_monday)
        return reporting_date.strftime('%Y-%m-%d')
    except Exception:
        return None

# Check for Monte Carlo mode
MONTE_CARLO_MODE = str(os.environ.get('MONTE_CARLO', '')).strip().lower() in ('1', 'true', 'yes')
MC_YOB_START = int(os.environ.get('MC_YOB_START', '1930'))
MC_YOB_END = int(os.environ.get('MC_YOB_END', '1960'))
if MC_YOB_END < MC_YOB_START:
    MC_YOB_START, MC_YOB_END = MC_YOB_END, MC_YOB_START
MC_INCLUDE_AGGREGATES = str(os.environ.get('MC_INCLUDE_AGGREGATES', '1')).strip().lower() not in ('0', 'false', 'no')

# DATA SMOOTHING:
# Moving-average smoothing parameters removed

# Processing parameters
# NOTE: the 2009 cutoff is because for 10 year processing of the 2000 age group, if we set it to 
# 2000, the 2000 group would NOT include the 2005 cohort. This way, we get 10 year age groups for all the cohorts.
YEAR_RANGE = (1920, 2009)       # Process age groups from start to end year (inclusive)
ENROLLMENT_DATES = None  # List of enrollment dates (sheet names) to process. If None, will be auto-derived from Excel file sheets (excluding _summary and _MFG_ sheets)
DEBUG_DOSE_PAIR_ONLY = None  # Only process this dose pair (set to None to process all)
DEBUG_VERBOSE = True            # Print detailed debugging info for each date
# Slope normalization uses slope8 method (quantile regression depletion-mode normalization for all cohorts)
# removed legacy Czech unvaccinated MR adjustment toggle

# ----------------------------------------------------------

# Optional overrides via environment for sensitivity/plumbing without CLI changes
# SA_COHORTS: comma-separated list of sheet names, e.g., "2021_24,2022_06"
# SA_DOSE_PAIRS: semicolon-separated list of pairs as a,b; e.g., "1,0;2,0"
# SA_YOB: "0" for ASMR only, or range "start,end,step", or list "y1,y2,y3"
# SA_BASELINE_WEEKS: optional baseline weeks list/range for SA grid sweep, e.g., "4" or "2,8,1"
# SA_QUIET_START_OFFSETS: optional quiet-start offsets (weeks) list/range, e.g., "-12,-8,-4,0,4,8,12" or "-12,12,4"
OVERRIDE_DOSE_PAIRS = None
OVERRIDE_YOBS = None


# ---------------- Configuration Parameters ----------------


# KCOR normalization fine-tuning parameters
# Removed FINAL_KCOR_MIN/FINAL_KOR_DATE scaling

# Dynamic anchors removed

# Legacy simple window-based slope calculation removed (SLOPE_WINDOW_SIZE obsolete)

# Reporting date lookup for KCOR summary/console per cohort (sheet name)
# For the first three cohorts, use end of 2022; for 2022_47, use one year later (end of 2023)

# Sensitivity analysis flag (environment-driven)
def _is_sa_mode() -> bool:
    v = os.environ.get("SENSITIVITY_ANALYSIS", "")
    return str(v).strip().lower() in ("1", "true", "yes")

def setup_dual_output(output_dir, log_filename="KCOR_summary.log"):
    """Set up dual output to both console and file."""
    # Create log file path
    log_file = os.path.join(output_dir, log_filename)
    
    # Open file for writing
    log_file_handle = open(log_file, 'w', encoding='utf-8')
    
    def dual_print(*args, **kwargs):
        """Print to both console and file."""
        message = ' '.join(str(arg) for arg in args)
        print(message, **kwargs)  # Console output
        print(message, file=log_file_handle, **kwargs)  # File output
        log_file_handle.flush()  # Ensure immediate write
    
    return dual_print, log_file_handle

def _parse_env_dose_pairs(value: str):
    pairs = []
    for part in value.split(';'):
        part = part.strip()
        if not part:
            continue
        ab = [x.strip() for x in part.split(',')]
        if len(ab) != 2:
            continue
        try:
            pairs.append((int(ab[0]), int(ab[1])))
        except Exception:
            continue
    return pairs if pairs else None

def _parse_sa_yob(value: str):
    try:
        s = value.strip()
        if not s:
            return None
        # Range form: start,end,step
        parts = [p.strip() for p in s.split(',')]
        if len(parts) == 1:
            return [int(parts[0])]
        if len(parts) == 3:
            start, end, step = map(int, parts)
            if step <= 0:
                step = 1
            # inclusive end
            vals = list(range(start, end + 1, step))
            return vals
        # Else treat as list
        return [int(p) for p in parts]
    except Exception:
        return None

# Apply environment overrides if provided
try:
    _env_cohorts = os.environ.get('SA_COHORTS')
    if _env_cohorts:
        ENROLLMENT_DATES = [x.strip() for x in _env_cohorts.split(',') if x.strip()]
    _env_pairs = os.environ.get('SA_DOSE_PAIRS')
    if _env_pairs:
        OVERRIDE_DOSE_PAIRS = _parse_env_dose_pairs(_env_pairs)
        if DEBUG_VERBOSE and OVERRIDE_DOSE_PAIRS:
            print(f"[DEBUG] Overriding dose pairs via SA_DOSE_PAIRS: {OVERRIDE_DOSE_PAIRS}")
    _env_yob = os.environ.get('SA_YOB')
    if _env_yob:
        OVERRIDE_YOBS = _parse_sa_yob(_env_yob)
        if DEBUG_VERBOSE and OVERRIDE_YOBS:
            print(f"[DEBUG] Overriding YOB selection via SA_YOB: {OVERRIDE_YOBS}")
    # Core method knobs
    _env_anchor = os.environ.get('SA_ANCHOR_WEEKS')
    if _env_anchor:
        KCOR_NORMALIZATION_WEEKS = int(_env_anchor)
        if DEBUG_VERBOSE:
            print(f"[DEBUG] Overriding KCOR_NORMALIZATION_WEEKS via SA_ANCHOR_WEEKS: {KCOR_NORMALIZATION_WEEKS}")
    # Effective normalization week accounting for skip weeks: normalization happens KCOR_NORMALIZATION_WEEKS weeks after accumulation starts
    # Subtract 1 because accumulation starts at DYNAMIC_HVE_SKIP_WEEKS, so the Nth week of accumulation is at offset (DYNAMIC_HVE_SKIP_WEEKS + N - 1)
    KCOR_NORMALIZATION_WEEKS_EFFECTIVE = KCOR_NORMALIZATION_WEEKS + DYNAMIC_HVE_SKIP_WEEKS - 1
    # removed MA smoothing env overrides
    # removed SA_SLOPE_WINDOW_SIZE override
    # removed FINAL_KCOR env overrides
    # Legacy CZECH_UNVACCINATED_MR_ADJUSTMENT removed
    # removed SA_SLOPE_NORMALIZE_YOB_LE
except Exception:
    pass

# Helpers to parse numeric triplet ranges like "start,end,step"
def _parse_triplet_range(value: str):
    try:
        parts = [p.strip() for p in str(value).split(',') if p.strip()]
        if len(parts) == 3:
            start, end, step = map(int, parts)
            if step <= 0:
                step = 1
            if start <= end:
                return list(range(start, end + 1, step))
            else:
                return list(range(start, end - 1, -step))
        elif len(parts) == 1:
            return [int(parts[0])]
        else:
            # interpret as list of ints
            return [int(p) for p in parts]
    except Exception:
        return None

def _parse_int_values_or_range(value: str):
    """Parse int list/range like:
    - list: "4,6,8" (or "4;6;8")
    - range: "2,8,1" (start,end,step)

    Heuristic for 3 values: treat as range only when |step| <= |end-start| (otherwise it's probably a list).
    """
    try:
        raw = str(value).strip()
        if not raw:
            return None
        raw = raw.replace(";", ",")
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) == 1:
            return [int(parts[0])]
        if len(parts) == 3:
            a, b, c = map(int, parts)
            if a != b and c != 0 and abs(c) <= abs(b - a):
                return _parse_triplet_range(raw)
            # Otherwise interpret as explicit list
            return [a, b, c]
        return [int(p) for p in parts]
    except Exception:
        return None

def _parse_float_triplet_range(value: str):
    """Parse float list/range like: '0.5' or '0.1,0.5,0.1' (start,end,step)."""
    try:
        parts = [p.strip() for p in str(value).split(',') if p.strip()]
        if len(parts) == 3:
            start, end, step = map(float, parts)
            if step == 0:
                step = 0.1
            # Normalize direction
            if start <= end and step < 0:
                step = abs(step)
            if start > end and step > 0:
                step = -step
            vals = []
            x = float(start)
            tol = abs(step) / 1000.0 + 1e-9
            if step > 0:
                while x <= end + tol:
                    vals.append(round(float(x), 10))
                    x += step
            else:
                while x >= end - tol:
                    vals.append(round(float(x), 10))
                    x += step
            return vals
        if len(parts) == 1:
            return [float(parts[0])]
        return [float(p) for p in parts]
    except Exception:
        return None

def safe_log(x, eps=EPS):
    """Safe logarithm with clipping to avoid log(0) or log(negative)."""
    return np.log(np.clip(x, eps, None))

def safe_exp(x, max_val=1e6):
    """Safe exponential with clipping to prevent overflow."""
    # Clip the input to prevent overflow, not the output
    clipped_x = np.clip(x, -np.log(max_val), np.log(max_val))
    return np.exp(clipped_x)


def _safe_square(x, max_abs=1e154):
    """Overflow-safe square for scalars/arrays."""
    arr = np.asarray(x, dtype=float)
    arr = np.clip(np.abs(arr), 0.0, float(max_abs))
    return arr * arr

def hazard_from_mr(mr: np.ndarray) -> np.ndarray:
    """Exact discrete-time integrated hazard increment from weekly mortality risk.

    Inputs:
        mr = D_t / Y_t
        where D_t is deaths during week t and Y_t is at-risk at the START of week t.

    Under piecewise-constant within-week hazard, the integrated hazard increment is:
        ΔH_t = -log(1 - mr)

    We use log1p for numerical stability when mr is small.
    """
    mr_arr = np.asarray(mr, dtype=float)
    invalid = (mr_arr < 0.0) | (mr_arr > 1.0)
    exhausted = mr_arr == 1.0
    if np.any(invalid | exhausted):
        warnings.warn("Invalid or exhausted weekly risk set; finite hazard unavailable", RuntimeWarning)
    with np.errstate(divide="ignore", invalid="ignore"):
        hazard = -np.log1p(-mr_arr)
    # Infinity marks an explicitly invalid/exhausted observation, distinct from
    # a missing observation in the legacy aggregation path.
    return np.where(invalid | exhausted, np.inf, hazard)


# ---------------------------------------------------------------------------
# KCOR 6.0 (gamma-frailty) helpers
# ---------------------------------------------------------------------------
# These utilities are introduced for KCOR 6.0 per:
#   documentation/specs/KCORv6/kcor_6_0_spec.md
#
# These helpers are used by the KCOR 6.0 pipeline (fits in quiet-window ISO-week space).

# Quiet window in calendar ISO week space (inclusive): YYYY-WW
# Use a full 1-year quiet window (calendar year 2023).
KCOR6_QUIET_START_ISO = "2023-01"
KCOR6_QUIET_END_ISO = "2023-52"


# Numerical threshold for theta -> 0 limits
KCOR6_THETA_EPS = 1e-10


def iso_to_int(iso_year: int, iso_week: int) -> int:
    """Pack ISO year+week into sortable integer YYYYWW (e.g., 2022,24 -> 202224)."""
    return int(iso_year) * 100 + int(iso_week)


def iso_label_to_int(iso_label: str) -> int:
    """Convert ISO label 'YYYY-WW' to sortable integer YYYYWW."""
    y, w = str(iso_label).split("-")
    return iso_to_int(int(y), int(w))


# Compute INT values from ISO strings (so they stay in sync)
KCOR6_QUIET_START_INT = iso_label_to_int(KCOR6_QUIET_START_ISO)
KCOR6_QUIET_END_INT = iso_label_to_int(KCOR6_QUIET_END_ISO)


def in_quiet_window(iso_year: int, iso_week: int) -> bool:
    """Return True if (iso_year, iso_week) is in the KCOR 6.0 quiet window (inclusive)."""
    x = iso_to_int(iso_year, iso_week)
    return KCOR6_QUIET_START_INT <= x <= KCOR6_QUIET_END_INT


def _set_kcor6_quiet_window(start_iso: str, end_iso: str):
    """Override KCOR6 quiet window (ISO weeks, inclusive)."""
    global KCOR6_QUIET_START_ISO, KCOR6_QUIET_END_ISO
    global KCOR6_QUIET_START_INT, KCOR6_QUIET_END_INT
    KCOR6_QUIET_START_ISO = str(start_iso)
    KCOR6_QUIET_END_ISO = str(end_iso)
    KCOR6_QUIET_START_INT = iso_label_to_int(KCOR6_QUIET_START_ISO)
    KCOR6_QUIET_END_INT = iso_label_to_int(KCOR6_QUIET_END_ISO)


def H_model(t, k, theta):
    """KCOR 6.0 cumulative-hazard model:

        H_obs(t) ≈ (1/theta) * log(1 + theta*k*t)

    with the theta -> 0 limit H(t) = k*t.
    """
    t_arr = np.asarray(t, dtype=float)
    k = float(k)
    theta = float(theta)
    if theta < KCOR6_THETA_EPS:
        return k * t_arr
    return (1.0 / theta) * np.log1p(theta * k * t_arr)


def invert_gamma_frailty(H_obs, theta):
    """Gamma-frailty inversion used for KCOR 6.0 normalization:

        H0(t) = (exp(theta * H_obs(t)) - 1) / theta

    with the theta -> 0 limit H0(t) = H_obs(t).
    """
    H_arr = np.asarray(H_obs, dtype=float)
    theta = float(theta)
    if theta < KCOR6_THETA_EPS:
        return np.where(np.isfinite(H_arr), H_arr, np.nan)

    # Evaluate the inverse at the fitted variance. Only unrepresentable
    # values are unavailable; later follow-up cannot change earlier values.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z = theta * H_arr
        result = np.expm1(z) / theta
        large = (z > 700.0) & np.isfinite(z)
        result = np.where(large, np.exp(z - np.log(theta)), result)
    failed = np.isinf(result) | np.isinf(H_arr)
    if np.any(failed):
        warnings.warn("Gamma inversion exceeds numerical range or risk set is exhausted", RuntimeWarning)
    return np.where(failed, np.nan, result)


def gamma_moment_alpha(theta, alpha):
    """Alpha moment of a mean-one gamma, used as the later-wave proxy."""
    theta_arr = np.asarray(theta, dtype=float)
    out = np.ones_like(theta_arr, dtype=float)
    if abs(float(alpha) - 1.0) <= NPH_IDENTITY_TOL:
        return out
    mask = np.isfinite(theta_arr) & (theta_arr > KCOR6_THETA_EPS)
    if np.any(mask):
        th = theta_arr[mask]
        inv = 1.0 / th
        out[mask] = np.exp(gammaln(alpha + inv) - gammaln(inv) + alpha * np.log(th))
    return out


def propagate_theta(theta_start, delta_h):
    """Baseline-tilted gamma scale, given mean-one gamma frailty at enrollment."""
    theta_arr = np.asarray(theta_start, dtype=float)
    delta_arr = np.asarray(delta_h, dtype=float)
    denom = 1.0 + np.maximum(theta_arr, 0.0) * np.maximum(delta_arr, 0.0)
    return np.maximum(theta_arr, 0.0) / np.maximum(denom, EPS)


def _wave_entry_moments(theta, baseline, alpha):
    """Mean and alpha moment conditional on baseline-only survival to wave entry."""
    if theta < KCOR6_THETA_EPS:
        return 1.0, 1.0
    shape = 1.0 / theta
    log_mean = -np.log1p(theta * baseline)
    log_scale = np.log(theta) + log_mean
    # Gamma(shape + alpha) / Gamma(shape) = Gamma(alpha) / Beta(shape, alpha).
    log_moment = gammaln(alpha) - betaln(shape, alpha) + alpha * log_scale
    return np.exp(log_mean), np.exp(log_moment)


def fit_k_theta_cumhaz(t, H_obs, k0=None, theta0=0.1):
    """Fit (k, theta) via nonlinear least squares in cumulative-hazard space.

    Returns:
        (k_hat, theta_hat), diagnostics_dict
    """
    t_arr = np.asarray(t, dtype=float)
    H_arr = np.asarray(H_obs, dtype=float)
    mask = np.isfinite(t_arr) & np.isfinite(H_arr)
    t_arr = t_arr[mask]
    H_arr = H_arr[mask]
    n_obs = int(len(t_arr))

    if n_obs < 2:
        return (np.nan, np.nan), {
            "success": False,
            "n_obs": n_obs,
            "rmse_Hobs": np.nan,
            "status": None,
            "message": "insufficient_points",
            "nfev": 0,
        }

    if k0 is None:
        try:
            # Robust-ish slope estimate in H-space
            k0_est = float(np.polyfit(t_arr, H_arr, 1)[0])
        except Exception:
            # Fallback to average first difference if polyfit fails
            dt = np.diff(t_arr)
            dH = np.diff(H_arr)
            k0_est = float(np.nanmean(dH / np.where(np.abs(dt) > EPS, dt, np.nan)))
        if not np.isfinite(k0_est):
            k0_est = 1e-8
        k0 = max(k0_est, 1e-12)
    else:
        k0 = max(float(k0), 1e-12)

    theta0 = max(float(theta0), 0.0)

    def _residuals(params):
        k, theta = params
        # Guard rails (bounds should handle this, but keep residuals finite)
        if (k <= 0.0) or (theta < 0.0) or (not np.isfinite(k)) or (not np.isfinite(theta)):
            return np.ones_like(H_arr) * 1e6
        return H_model(t_arr, k, theta) - H_arr

    try:
        res = least_squares(
            _residuals,
            x0=[k0, theta0],
            bounds=([1e-12, 0.0], [np.inf, np.inf]),
        )
        k_hat, theta_hat = float(res.x[0]), float(res.x[1])
        rmse = float(np.sqrt(np.mean(np.asarray(res.fun, dtype=float) ** 2))) if n_obs > 0 else np.nan
        diag = {
            "success": bool(res.success),
            "n_obs": n_obs,
            "rmse_Hobs": rmse,
            "status": int(res.status) if hasattr(res, "status") else None,
            "message": str(res.message) if hasattr(res, "message") else None,
            "nfev": int(res.nfev) if hasattr(res, "nfev") else None,
            "cost": float(res.cost) if hasattr(res, "cost") else None,
        }
        return (k_hat, theta_hat), diag
    except Exception as e:
        return (np.nan, np.nan), {
            "success": False,
            "n_obs": n_obs,
            "rmse_Hobs": np.nan,
            "status": None,
            "message": f"exception: {e}",
            "nfev": None,
        }


def weekly_gamma_hazard(baseline_start, baseline_increment, theta):
    """Observed integrated hazard for one week under mean-one gamma frailty."""
    if theta == 0.0:
        return baseline_increment
    return np.log1p(theta * baseline_increment / (1.0 + theta * baseline_start)) / theta


def _gompertz_week_factor(gamma):
    """Integral of exp(gamma * u) over a unit week starting at u = 0."""
    return np.expm1(gamma) / gamma if gamma != 0.0 else 1.0


def _fit_fixed_rate_gamma(
    h_arr,
    t_rebased,
    quiet_mask,
    k_anchor_weeks,
    gamma_per_week,
    theta0_init=1.0,
    deaths_arr=None,
    *,
    account_entry=False,
    marked_wave_mask=None,
):
    """Estimate frailty across quiet windows with the early baseline held fixed."""
    h_arr = np.asarray(h_arr, dtype=float)
    t_r = np.asarray(t_rebased, dtype=float)
    quiet = np.asarray(quiet_mask, dtype=bool)
    gamma = float(gamma_per_week)
    theta0_init = max(float(theta0_init), 0.0)

    gom_cfg = get_gompertz_theta_fit_config()
    degen_cfg = get_theta_degenerate_fit_config()
    theta0_max = float(degen_cfg.get("theta0_max", 500.0))
    min_quiet_deaths = int(degen_cfg.get("min_quiet_deaths", 30))
    bad_fit_relrmse_threshold = float(degen_cfg.get("bad_fit_relrmse_threshold", 1e5))
    convergence_tol = float(gom_cfg.get("convergence_tol", 1e-8))
    max_iterations = int(gom_cfg.get("max_iterations", DEFAULT_GOMPERTZ_MAX_ITERATIONS))
    deaths = None if deaths_arr is None else np.asarray(deaths_arr, dtype=float)

    valid = np.isfinite(h_arr) & np.isfinite(t_r)
    post_skip = valid & (t_r >= 0.0)
    fit_mask_theta = quiet & post_skip

    def _window_bounds(mask_bool):
        idx = np.where(np.asarray(mask_bool, dtype=bool))[0]
        if idx.size == 0:
            return (np.nan, np.nan)
        t_vals_local = t_r[idx]
        if t_vals_local.size == 0:
            return (np.nan, np.nan)
        return (float(np.nanmin(t_vals_local)), float(np.nanmax(t_vals_local)))

    def _fail(k_val, msg, n_fit=0):
        win_start, win_end = _window_bounds(fit_mask_theta)
        return (k_val, np.nan), {
            "success": False,
            "n_obs": int(n_fit),
            "n_fit": int(n_fit),
            "rmse_hazard": np.nan,
            "fit_residual_max": np.nan,
            "relRMSE_hazard_fit": np.nan,
            "status": "insufficient_data",
            "message": msg,
            "fit_mask_theta": fit_mask_theta.copy(),
            "anchor_only": False,
            "k_hat": float(k_val) if np.isfinite(k_val) else np.nan,
            "theta0_raw": np.nan,
            "identifiability_flag": False,
            "delta_negative_clamped": False,
            "insufficient_signal": False,
            "insufficient_deaths": False,
            "bad_fit": False,
            "theta_hit_bound": False,
            "delta_negative": False,
            "delta_raw_values": [],
            "delta_applied_values": [],
            "theta0_init": np.nan,
            "total_quiet_deaths": np.nan,
            "min_quiet_deaths": int(min_quiet_deaths),
            "n_quiet_bins": int(np.count_nonzero(quiet & post_skip)),
            "n_quiet_bins_prewave": 0,
            "h_obs_quiet_slope": np.nan,
            "h_obs_first4_mean": np.nan,
            "h_obs_last4_mean": np.nan,
            "h_obs_first4_vs_last4_ratio": np.nan,
            "quiet_window_duration_weeks": np.nan,
            "k_hat_first4": np.nan,
            "k_hat_last4": np.nan,
            "quiet_window_start": win_start,
            "quiet_window_end": win_end,
            "n_iterations": 0,
            "n_iter": 0,
        }

    if not np.isfinite(gamma) or gamma <= 0.0:
        return _fail(np.nan, "bad_gamma", int(np.count_nonzero(fit_mask_theta)))

    post_idx = np.where(post_skip)[0]
    if post_idx.size == 0:
        return _fail(np.nan, "empty_post_skip", 0)
    fit_eligible = post_skip if marked_wave_mask is None else post_skip & ~marked_wave_mask
    anchor_mask = fit_eligible & (t_r < float(k_anchor_weeks))
    fit_mask_theta = (quiet | anchor_mask) & fit_eligible
    anchor_idx = np.where(anchor_mask)[0]
    if anchor_idx.size == 0:
        return _fail(np.nan, "empty_anchor", int(np.count_nonzero(fit_mask_theta)))
    # Unit-scale Gompertz cumulative hazard at week entry and growth over that week.
    unit_start = np.zeros_like(t_r)
    unit_week = np.zeros_like(t_r)
    unit_start[post_skip] = np.expm1(gamma * t_r[post_skip]) / gamma
    unit_week[post_skip] = np.exp(gamma * t_r[post_skip]) * _gompertz_week_factor(gamma)
    scale = unit_week[anchor_idx]
    k_terms = h_arr[anchor_idx] / np.where(scale > EPS, scale, EPS)
    k_terms = k_terms[np.isfinite(k_terms)]
    k_fixed = float(np.average(k_terms)) if k_terms.size else np.nan
    quiet_only_mask = quiet & fit_eligible
    if not np.isfinite(k_fixed) or k_fixed <= EPS:
        return _fail(np.nan, "k_anchor_too_small", int(np.count_nonzero(fit_mask_theta)))

    quiet_idx = np.where(quiet_only_mask)[0]
    if quiet_idx.size < 3:
        return _fail(k_fixed, "n_fit<3", int(quiet_idx.size))

    total_quiet_deaths = np.nan
    if deaths is not None and deaths.shape == h_arr.shape:
        try:
            total_quiet_deaths = float(
                np.nansum(np.where(quiet_only_mask, np.clip(deaths, 0.0, None), 0.0))
            )
        except Exception:
            total_quiet_deaths = np.nan
    if np.isfinite(total_quiet_deaths) and total_quiet_deaths < float(min_quiet_deaths):
        fit_mask_out = fit_mask_theta.copy()
        n_fit_out = int(np.count_nonzero(fit_mask_out))
        return (k_fixed, 0.0), {
            "success": True,
            "n_obs": n_fit_out,
            "n_fit": n_fit_out,
            "rmse_hazard": np.nan,
            "fit_residual_max": np.nan,
            "relRMSE_hazard_fit": np.nan,
            "status": "insufficient_deaths",
            "message": (
                f"INSUFFICIENT_DEATHS: quiet-window deaths {total_quiet_deaths:.1f} "
                f"< min_quiet_deaths={min_quiet_deaths}; applied theta=0.0"
            ),
            "fit_mask_theta": fit_mask_out,
            "anchor_only": False,
            "k_hat": k_fixed,
            "theta0_raw": 0.0,
            "identifiability_flag": False,
            "delta_negative_clamped": False,
            "insufficient_signal": False,
            "insufficient_deaths": True,
            "bad_fit": False,
            "theta_hit_bound": False,
            "delta_negative": False,
            "delta_raw_values": [],
            "delta_applied_values": [],
            "theta0_init": np.nan,
            "total_quiet_deaths": float(total_quiet_deaths),
            "min_quiet_deaths": int(min_quiet_deaths),
            "n_quiet_bins": int(np.count_nonzero(quiet_only_mask)),
            "n_quiet_bins_prewave": 0,
            "h_obs_quiet_slope": np.nan,
            "h_obs_first4_mean": np.nan,
            "h_obs_last4_mean": np.nan,
            "h_obs_first4_vs_last4_ratio": np.nan,
            "quiet_window_duration_weeks": np.nan,
            "k_hat_first4": np.nan,
            "k_hat_last4": np.nan,
            "quiet_window_start": np.nan,
            "quiet_window_end": np.nan,
            "n_iterations": 0,
            "n_iter": 0,
        }

    # Build contiguous quiet windows from quiet-only points.
    # Do not include anchor-only bins here; first quiet window is the pre-wave seed window.
    segments = []
    seg_start = int(quiet_idx[0])
    prev = int(quiet_idx[0])
    for idx in quiet_idx[1:]:
        idx = int(idx)
        if idx == prev + 1:
            prev = idx
            continue
        segments.append((seg_start, prev))
        seg_start = idx
        prev = idx
    segments.append((seg_start, prev))
    first_seg_start, first_seg_end = segments[0]
    first_quiet_mask = np.zeros_like(fit_mask_theta, dtype=bool)
    first_quiet_mask[first_seg_start:first_seg_end + 1] = True
    first_quiet_mask &= quiet_only_mask
    first_idx = np.where(first_quiet_mask)[0]
    if first_idx.size < 3:
        return _fail(k_fixed, "first_quiet_window_too_small", int(first_idx.size))

    H_gom_full = k_fixed * unit_start

    # A fixed positive multiplier of every residual leaves the least-squares
    # minimizer unchanged; use dimensionless residuals for the solver only.
    def _solver_scale(observations):
        return max(float(np.mean(np.abs(observations))), 1e-12)

    def _fit_theta(mask_bool, theta_start, Delta=None):
        idx = np.where(mask_bool)[0]
        if idx.size < 3:
            return np.nan, np.nan, np.nan, np.nan, False
        h_local = h_arr[idx]
        residual_scale = _solver_scale(h_local)
        week_local = k_fixed * unit_week[idx]
        if Delta is None:
            H_eff_local = H_gom_full[idx]
        else:
            H_eff_local = H_gom_full[idx] + Delta[idx]

        def _res(params):
            th = float(params[0])
            if (not np.isfinite(th)) or th < 0.0:
                return np.ones_like(h_local, dtype=float) * 1e6
            pred_local = weekly_gamma_hazard(H_eff_local, week_local, th)
            return (h_local - pred_local) / residual_scale

        res = least_squares(
            _res,
            x0=[min(max(float(theta_start), 0.0), theta0_max)],
            bounds=([0.0], [theta0_max]),
            method="trf",
            ftol=1e-14,
            xtol=1e-14,
            gtol=1e-14,
        )
        th_hat = float(res.x[0])
        pred_local = weekly_gamma_hazard(H_eff_local, week_local, th_hat)
        resid_local = h_local - pred_local
        rmse_local = float(np.sqrt(np.mean(resid_local**2))) if resid_local.size else np.nan
        rel_local = float(np.sqrt(np.mean(((h_local - pred_local) / (h_local + 1e-12)) ** 2))) if resid_local.size else np.nan
        max_abs_local = float(np.nanmax(np.abs(resid_local))) if resid_local.size else np.nan
        return th_hat, rmse_local, rel_local, max_abs_local, bool(res.success)

    try:
        theta_seed, _, _, _, seed_ok = _fit_theta(first_quiet_mask, theta0_init)
    except (ValueError, ArithmeticError) as error:
        return _fail(k_fixed, f"seed_fit_exception: {error}", int(first_idx.size))
    if not seed_ok or not np.isfinite(theta_seed):
        return _fail(k_fixed, "seed_fit_failed", int(first_idx.size))
    theta = float(theta_seed)
    seed_theta_hit_bound = theta >= theta0_max * .999
    seed_baseline_hit_bound = bool(k_fixed <= 1e-8 * 1.001 or k_fixed >= .1 * .999)
    gap_seed_status = "bounded_seed" if seed_theta_hit_bound or seed_baseline_hit_bound else "ok"

    # The reconstructed totals are start-of-week values. At quiet-window
    # re-entry they include the full preceding gap and exclude the new week.
    # Re-entry geometry uses every modeled baseline bin, including anchors.
    # Quiet-only segments above remain the seed and eligibility definition.
    modeled_idx = np.flatnonzero(fit_mask_theta)
    reentry_indices = [int(right) for left, right in zip(modeled_idx[:-1], modeled_idx[1:])
                       if right > left + 1]
    if account_entry and modeled_idx[0] > post_idx[0]:
        reentry_indices.insert(0, int(modeled_idx[0]))

    h_fit = h_arr[fit_mask_theta]
    week_fit = k_fixed * unit_week[fit_mask_theta]
    n_fit = int(h_fit.size)

    if n_fit < 3:
        return _fail(k_fixed, "n_fit<3", n_fit)

    delta_negative_clamped = False
    insufficient_signal = False
    delta_negative = False
    delta_raw_values = []
    delta_applied_values = []
    gap_first_pass = None
    history = []
    converged = False
    theta0_init_fitted = float(theta_seed)
    n_quiet_bins = int(np.count_nonzero(quiet_only_mask))
    n_quiet_bins_prewave = int(first_idx.size)
    win_start, win_end = _window_bounds(fit_mask_theta)
    t_prewave = t_r[first_idx]
    h_prewave = h_arr[first_idx]

    h_obs_quiet_slope = np.nan
    h_obs_first4_mean = np.nan
    h_obs_last4_mean = np.nan
    h_obs_first4_vs_last4_ratio = np.nan
    quiet_window_duration_weeks = np.nan
    k_hat_first4 = np.nan
    k_hat_last4 = np.nan

    try:
        if t_prewave.size >= 2:
            h_obs_quiet_slope = float(np.polyfit(t_prewave, h_prewave, 1)[0])
        if t_prewave.size >= 1:
            quiet_window_duration_weeks = float(t_prewave[-1] - t_prewave[0] + 1.0)
        if t_prewave.size >= 4:
            first4_idx = first_idx[:4]
            last4_idx = first_idx[-4:]
            h_obs_first4_mean = float(np.nanmean(h_arr[first4_idx]))
            h_obs_last4_mean = float(np.nanmean(h_arr[last4_idx]))
            if np.isfinite(h_obs_first4_mean) and np.isfinite(h_obs_last4_mean) and abs(h_obs_last4_mean) > EPS:
                h_obs_first4_vs_last4_ratio = float(h_obs_first4_mean / h_obs_last4_mean)

            first4_scale = unit_week[first4_idx]
            first4_terms = h_arr[first4_idx] / np.where(first4_scale > EPS, first4_scale, EPS)
            first4_terms = first4_terms[np.isfinite(first4_terms)]
            if first4_terms.size == 4:
                k_hat_first4 = float(np.average(first4_terms))

            last4_scale = unit_week[last4_idx]
            last4_terms = h_arr[last4_idx] / np.where(last4_scale > EPS, last4_scale, EPS)
            last4_terms = last4_terms[np.isfinite(last4_terms)]
            if last4_terms.size == 4:
                k_hat_last4 = float(np.average(last4_terms))
    except Exception:
        # Diagnostics are read-only; keep NaN if any edge-case computation fails.
        pass

    for _iter in range(max_iterations):
        # 3a: Reconstruct H0_eff over all post-skip points using current theta.
        H0_eff = np.zeros_like(h_arr, dtype=float)
        H_running = 0.0
        for i in post_idx:
            H0_eff[i] = H_running
            hi = float(h_arr[i]) if np.isfinite(h_arr[i]) else 0.0
            h0_i = (1.0 + theta * H_running) * (np.expm1(theta * hi) / theta if theta != 0 else hi)
            H_running += max(h0_i, 0.0)

        # Separate diagnostic: signed changes in the raw cumulative offset
        # at first pass, before the nonnegative constraint is applied.
        if _iter == 0:
            raw_offsets = np.asarray([H0_eff[start] - k_fixed * unit_start[start] for start in reentry_indices], float)
            signed = np.diff(raw_offsets, prepend=0.)
            gap_first_pass = [(float(t_r[start]), float(v)) for start, v in zip(reentry_indices, signed)] if gap_seed_status=="ok" or not reentry_indices else [(float(t_r[start]), np.nan) for start in reentry_indices]
            if marked_wave_mask is not None:
                previous_fitted = {right: left for left, right in zip(modeled_idx[:-1], modeled_idx[1:])}
                gap_first_pass = [
                    item for start, item in zip(reentry_indices, gap_first_pass)
                    if not np.any(marked_wave_mask[previous_fitted.get(start, post_idx[0] - 1) + 1:start])
                ]
        # 3b: compute incremental deltas at each gap end.
        deltas = []
        delta_raw_iter = []
        cumulative_prev = 0.0
        iteration_neg_preclamp = False
        for start in reentry_indices:
            cumulative_i = float(H0_eff[start] - H_gom_full[start])
            delta_i_raw = cumulative_i - cumulative_prev
            delta_raw_iter.append(float(delta_i_raw))
            if delta_i_raw <= 0.0:
                iteration_neg_preclamp = True
                delta_i = 0.0
            else:
                delta_i = float(delta_i_raw)
            deltas.append(delta_i)
            cumulative_prev += delta_i

        delta_raw_values = delta_raw_iter.copy()
        delta_applied_values = deltas.copy()
        delta_negative = delta_negative or iteration_neg_preclamp

        if iteration_neg_preclamp:
            delta_negative_clamped = True

        Delta = np.zeros_like(h_arr, dtype=float)
        for start, di in zip(reentry_indices, deltas):
            Delta[start:] += float(di)

        try:
            theta_new, _, _, _, fit_ok = _fit_theta(fit_mask_theta, theta, Delta)
        except Exception as e:
            return (k_fixed, np.nan), {
                "success": False,
                "n_obs": n_fit,
                "n_fit": n_fit,
                "rmse_hazard": np.nan,
                "fit_residual_max": np.nan,
                "relRMSE_hazard_fit": np.nan,
                "status": "error",
                "message": f"iter_fit_exception: {e}",
                "fit_mask_theta": fit_mask_theta.copy(),
                "anchor_only": False,
                "k_hat": k_fixed,
                "theta0_raw": np.nan,
                "identifiability_flag": False,
                "delta_negative_clamped": delta_negative_clamped,
                "insufficient_signal": False,
                "insufficient_deaths": False,
                "bad_fit": False,
                "theta_hit_bound": False,
                "delta_negative": delta_negative,
                "delta_raw_values": [float(x) for x in delta_raw_values],
                "delta_applied_values": [float(x) for x in delta_applied_values],
                "theta0_init": theta0_init_fitted,
                "total_quiet_deaths": float(total_quiet_deaths) if np.isfinite(total_quiet_deaths) else np.nan,
                "min_quiet_deaths": int(min_quiet_deaths),
                "n_quiet_bins": n_quiet_bins,
                "n_quiet_bins_prewave": n_quiet_bins_prewave,
                "h_obs_quiet_slope": h_obs_quiet_slope,
                "h_obs_first4_mean": h_obs_first4_mean,
                "h_obs_last4_mean": h_obs_last4_mean,
                "h_obs_first4_vs_last4_ratio": h_obs_first4_vs_last4_ratio,
                "quiet_window_duration_weeks": quiet_window_duration_weeks,
                "k_hat_first4": k_hat_first4,
                "k_hat_last4": k_hat_last4,
                "quiet_window_start": win_start,
                "quiet_window_end": win_end,
                "n_iterations": len(history),
                "n_iter": len(history),
            }

        if not fit_ok or not np.isfinite(theta_new):
            return _fail(k_fixed, "fixed_rate_refit_failed", n_fit)
        history.append(theta_new)
        if abs(theta_new - theta) < convergence_tol:
            converged = True
            theta = theta_new
            break
        theta = theta_new

    # Final diagnostics at the last theta estimate.
    H_eff_final = H_gom_full[fit_mask_theta]
    if reentry_indices:
        # Rebuild final Delta at the last theta estimate for RMSE diagnostics.
        H0_eff = np.zeros_like(h_arr, dtype=float)
        H_running = 0.0
        for i in post_idx:
            H0_eff[i] = H_running
            hi = float(h_arr[i]) if np.isfinite(h_arr[i]) else 0.0
            H_running += max((1.0 + theta * H_running) * (np.expm1(theta * hi) / theta if theta != 0 else hi), 0.0)
        cumulative_prev = 0.0
        Delta = np.zeros_like(h_arr, dtype=float)
        delta_raw_values = []
        delta_applied_values = []
        for start in reentry_indices:
            cumulative_i = float(H0_eff[start] - H_gom_full[start])
            delta_i_raw = cumulative_i - cumulative_prev
            di = float(max(delta_i_raw, 0.0))
            delta_raw_values.append(float(delta_i_raw))
            delta_applied_values.append(di)
            cumulative_prev += di
            Delta[start:] += di
        delta_negative = any(x <= 0.0 for x in delta_raw_values)
        delta_negative_clamped = delta_negative
        H_eff_final = H_gom_full[fit_mask_theta] + Delta[fit_mask_theta]

    pred = weekly_gamma_hazard(H_eff_final, week_fit, theta)
    resid = h_fit - pred
    rmse_h = float(np.sqrt(np.mean(resid**2))) if resid.size else np.nan
    fit_resid_max = float(np.nanmax(np.abs(resid))) if resid.size else np.nan
    rel_rmse = float(np.sqrt(np.mean(((h_fit - pred) / (h_fit + 1e-12)) ** 2))) if resid.size else np.nan

    # Identifiability flag: weak h-span or too few fit bins.
    quiet_hspan = np.nan
    try:
        if n_fit >= 2 and np.isfinite(H_eff_final[-1]) and np.isfinite(H_eff_final[0]):
            quiet_hspan = float(H_eff_final[-1] - H_eff_final[0])
    except Exception:
        quiet_hspan = np.nan
    identifiability_flag = bool((n_fit < 6) or (np.isfinite(quiet_hspan) and quiet_hspan < 1e-4))

    success = bool(np.isfinite(theta) and converged)
    status = "ok"
    if not converged:
        status = "iteration_limit"
    elif identifiability_flag:
        status = "weak_identifiability"

    theta0_raw = float(theta) if np.isfinite(theta) else np.nan
    theta_hit_bound = bool(np.isfinite(theta0_raw) and theta0_raw >= (theta0_max * 0.999))
    if theta_hit_bound:
        insufficient_signal = False
        fit_mask_out = fit_mask_theta.copy()
        n_fit_out = int(np.count_nonzero(fit_mask_out))
        return (k_fixed, theta0_raw), {
            "success": success,
            "n_obs": n_fit_out,
            "n_fit": n_fit_out,
            "rmse_hazard": rmse_h,
            "fit_residual_max": fit_resid_max,
            "relRMSE_hazard_fit": rel_rmse,
            "fitted_weekly_hazard": pred.copy(),
            "legacy_relative_error_flag": bool(np.isfinite(rel_rmse) and rel_rmse > bad_fit_relrmse_threshold),
            "status": "theta_upper_bound" if success else status,
            "message": (
                "THETA_UPPER_BOUND: fitted variance near numerical ceiling; retained constrained estimate"
                if success else f"{status} after {len(history)} iterations; last estimate near numerical ceiling"
            ),
            "fit_mask_theta": fit_mask_out,
            "anchor_only": False,
            "k_hat": k_fixed,
            "theta0_raw": theta0_raw,
            "identifiability_flag": identifiability_flag,
            "delta_negative_clamped": delta_negative_clamped,
            "insufficient_signal": False,
            "insufficient_deaths": False,
            "bad_fit": False,
            "theta_hit_bound": True,
            "delta_negative": delta_negative,
            "gap_first_pass": gap_first_pass,
        "gap_seed_status": gap_seed_status,
        "seed_theta_hit_bound": seed_theta_hit_bound,
        "seed_baseline_hit_bound": seed_baseline_hit_bound,
            "delta_raw_values": [float(x) for x in delta_raw_values],
            "delta_applied_values": [float(x) for x in delta_applied_values],
            "theta0_init": theta0_init_fitted,
            "total_quiet_deaths": float(total_quiet_deaths) if np.isfinite(total_quiet_deaths) else np.nan,
            "min_quiet_deaths": int(min_quiet_deaths),
            "n_quiet_bins": n_quiet_bins,
            "n_quiet_bins_prewave": n_quiet_bins_prewave,
            "h_obs_quiet_slope": h_obs_quiet_slope,
            "h_obs_first4_mean": h_obs_first4_mean,
            "h_obs_last4_mean": h_obs_last4_mean,
            "h_obs_first4_vs_last4_ratio": h_obs_first4_vs_last4_ratio,
            "quiet_window_duration_weeks": quiet_window_duration_weeks,
            "k_hat_first4": k_hat_first4,
            "k_hat_last4": k_hat_last4,
            "quiet_window_start": win_start,
            "quiet_window_end": win_end,
            "n_iterations": len(history),
            "n_iter": len(history),
        }

    message = f"{status} after {len(history)} iterations" if not converged else status
    if delta_negative_clamped:
        message += " | delta_negative_clamped"

    return (k_fixed, theta), {
        "success": success,
        "n_obs": n_fit,
        "n_fit": n_fit,
        "rmse_hazard": rmse_h,
        "fit_residual_max": fit_resid_max,
        "relRMSE_hazard_fit": rel_rmse,
        "legacy_relative_error_flag": bool(np.isfinite(rel_rmse) and rel_rmse > bad_fit_relrmse_threshold),
        "fitted_weekly_hazard": pred.copy(),
        "status": status,
        "message": message,
        "fit_mask_theta": fit_mask_theta.copy(),
        "anchor_only": False,
        "k_hat": k_fixed,
        "theta0_raw": theta0_raw,
        "identifiability_flag": identifiability_flag,
        "delta_negative_clamped": delta_negative_clamped,
        "insufficient_signal": False,
        "insufficient_deaths": False,
        "bad_fit": False,
        "theta_hit_bound": False,
        "delta_negative": delta_negative,
        "gap_first_pass": gap_first_pass,
        "gap_seed_status": gap_seed_status,
        "seed_theta_hit_bound": seed_theta_hit_bound,
        "seed_baseline_hit_bound": seed_baseline_hit_bound,
        "delta_raw_values": [float(x) for x in delta_raw_values],
        "delta_applied_values": [float(x) for x in delta_applied_values],
        "theta0_init": theta0_init_fitted,
        "total_quiet_deaths": float(total_quiet_deaths) if np.isfinite(total_quiet_deaths) else np.nan,
        "min_quiet_deaths": int(min_quiet_deaths),
        "n_quiet_bins": n_quiet_bins,
        "n_quiet_bins_prewave": n_quiet_bins_prewave,
        "h_obs_quiet_slope": h_obs_quiet_slope,
        "h_obs_first4_mean": h_obs_first4_mean,
        "h_obs_last4_mean": h_obs_last4_mean,
        "h_obs_first4_vs_last4_ratio": h_obs_first4_vs_last4_ratio,
        "quiet_window_duration_weeks": quiet_window_duration_weeks,
        "k_hat_first4": k_hat_first4,
        "k_hat_last4": k_hat_last4,
        "quiet_window_start": win_start,
        "quiet_window_end": win_end,
        "n_iterations": len(history),
        "n_iter": len(history),
    }


# Cache for dataset dose pairs config (loaded once per run)
_DATASET_DOSE_PAIRS_CACHE = None
# Cache for dataset COVID correction config (loaded once per run)
_DATASET_COVID_CORRECTION_CACHE = None
# Cache for dataset theta-estimation windows (loaded once per run)
_DATASET_THETA_ESTIMATION_WINDOWS_CACHE = None
# Cache for theta degenerate-fit config (loaded once per run)
_DATASET_THETA_DEGENERATE_CFG_CACHE = None
# Gompertz theta0 fit parameters from time_varying_theta (loaded once per run)
_DATASET_GOMPERTZ_THETA_CFG_CACHE = None

def _canonical_dose_enrollment_key(key):
    match = re.fullmatch(r"(\d{4})[-_](\d{1,2})", str(key))
    if match is None:
        return key
    year, week = match.groups()
    return f"{year}_{int(week):02d}"


def _load_dataset_dose_pairs_config():
    """Load dose pairs configuration from dataset YAML file."""
    global _DATASET_DOSE_PAIRS_CACHE, _DATASET_COVID_CORRECTION_CACHE
    global _DATASET_THETA_ESTIMATION_WINDOWS_CACHE, _DATASET_THETA_DEGENERATE_CFG_CACHE
    global _DATASET_GOMPERTZ_THETA_CFG_CACHE
    if (
        _DATASET_DOSE_PAIRS_CACHE is not None
        and _DATASET_COVID_CORRECTION_CACHE is not None
        and _DATASET_THETA_ESTIMATION_WINDOWS_CACHE is not None
        and _DATASET_THETA_DEGENERATE_CFG_CACHE is not None
        and _DATASET_GOMPERTZ_THETA_CFG_CACHE is not None
    ):
        return _DATASET_DOSE_PAIRS_CACHE
    
    _DATASET_DOSE_PAIRS_CACHE = {}
    _DATASET_COVID_CORRECTION_CACHE = {}
    _DATASET_THETA_ESTIMATION_WINDOWS_CACHE = []
    _DATASET_THETA_DEGENERATE_CFG_CACHE = {}
    _DATASET_GOMPERTZ_THETA_CFG_CACHE = {
        "gamma_per_year": 0.085,
        "k_anchor_weeks": 4,
        "gamma_per_week": 0.085 / 52.0,
        "k_anchor_tolerance": 0.20,
        "convergence_tol": 1e-8,
        "max_iterations": DEFAULT_GOMPERTZ_MAX_ITERATIONS,
    }
    _dataset_name = os.environ.get('DATASET', 'Czech')
    # Resolve path relative to script location to handle different execution contexts
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _dataset_yaml_paths = [
        os.path.join(_script_dir, '..', 'data', _dataset_name, f'{_dataset_name}.yaml'),  # From code/ directory
        os.path.join(_script_dir, '..', '..', 'data', _dataset_name, f'{_dataset_name}.yaml'),  # From root if script moved
    ]
    # The selectable review edition lives below the repository's data directory.
    for parent in Path(_script_dir).parents:
        if (parent / ".git").exists():
            _dataset_yaml_paths.append(parent / "data" / _dataset_name / f"{_dataset_name}.yaml")
            break
    _dataset_yaml_path = None
    for _path in _dataset_yaml_paths:
        _abs_path = os.path.abspath(_path)
        if os.path.exists(_abs_path):
            _dataset_yaml_path = _abs_path
            break
    
    if _dataset_yaml_path:
        try:
            # Try to import yaml module - handle ImportError gracefully
            try:
                import yaml as _yaml_module
            except ImportError:
                # yaml module not available - skip config loading silently
                _yaml_module = None
            
            if _yaml_module is not None:
                with open(_dataset_yaml_path, 'r', encoding='utf-8') as _f:
                    _dataset_config = _yaml_module.safe_load(_f) or {}
                _dose_pairs_config = _dataset_config.get('dosePairs', {})
                if isinstance(_dose_pairs_config, dict):
                    # Convert list format to tuple format
                    for key, value in _dose_pairs_config.items():
                        if isinstance(value, list):
                            _DATASET_DOSE_PAIRS_CACHE[_canonical_dose_enrollment_key(key)] = [tuple(pair) if isinstance(pair, list) else pair for pair in value]
                    if _DATASET_DOSE_PAIRS_CACHE:
                        if DEBUG_VERBOSE:
                            print(f"[DEBUG] Loaded dose pairs config from {_dataset_yaml_path}", flush=True)
                _covid_config_name = 'NPH_correction'
                _covid_config = _dataset_config.get('NPH_correction', {})
                if isinstance(_covid_config, dict):
                    start_date = _covid_config.get('startDate')
                    end_date = _covid_config.get('endDate')
                    mode = _covid_config.get('mode')
                    neutralization = _covid_config.get('neutralization')
                    forced_alpha = _covid_config.get('forced_alpha')
                    identified_alpha = _covid_config.get('identified_alpha')
                    if _covid_config:
                        try:
                            _DATASET_COVID_CORRECTION_CACHE = {
                                "startDate": str(start_date) if start_date is not None else None,
                                "endDate": str(end_date) if end_date is not None else None,
                            }
                            if mode is not None:
                                _DATASET_COVID_CORRECTION_CACHE["mode"] = str(mode).strip()
                            if neutralization is not None:
                                _DATASET_COVID_CORRECTION_CACHE["neutralization"] = str(neutralization).strip()
                            if forced_alpha is not None:
                                _DATASET_COVID_CORRECTION_CACHE["forced_alpha"] = float(forced_alpha)
                            if identified_alpha is not None:
                                _DATASET_COVID_CORRECTION_CACHE["identified_alpha"] = float(identified_alpha)
                            if DEBUG_VERBOSE:
                                print(
                                    f"[DEBUG] Loaded {_covid_config_name} config from {_dataset_yaml_path}",
                                    flush=True,
                                )
                        except Exception:
                            _DATASET_COVID_CORRECTION_CACHE = {}
                _quiet_config = _dataset_config.get('quietWindow', {})
                if isinstance(_quiet_config, dict):
                    quiet_start = _quiet_config.get('startDate')
                    quiet_end = _quiet_config.get('endDate')
                    if quiet_start and quiet_end:
                        qs_norm = str(quiet_start).strip().replace("_", "-")
                        qe_norm = str(quiet_end).strip().replace("_", "-")
                        try:
                            qs_int = iso_label_to_int(qs_norm)
                            qe_int = iso_label_to_int(qe_norm)
                            if qs_int <= qe_int:
                                _set_kcor6_quiet_window(qs_norm, qe_norm)
                                if DEBUG_VERBOSE:
                                    print(f"[DEBUG] Loaded quiet window config from {_dataset_yaml_path}", flush=True)
                        except Exception:
                            pass
                _theta_windows_cfg = _dataset_config.get("theta_estimation_windows", [])
                if isinstance(_theta_windows_cfg, list):
                    parsed_theta_windows = []
                    for item in _theta_windows_cfg:
                        if not isinstance(item, (list, tuple)) or len(item) < 2:
                            continue
                        start_raw = str(item[0]).strip().replace("_", "-")
                        end_raw = str(item[1]).strip().replace("_", "-")
                        label = str(item[2]).strip() if len(item) >= 3 and item[2] is not None else ""
                        try:
                            start_int = iso_label_to_int(start_raw)
                            end_int = iso_label_to_int(end_raw)
                            if start_int > end_int:
                                lab = f" ({label})" if label else ""
                                print(
                                    f"ERROR: dataset YAML theta_estimation_windows: end < start{lab}: "
                                    f"{start_raw!r} .. {end_raw!r} (fix order in {_dataset_yaml_path})",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                sys.exit(1)
                            parsed_theta_windows.append({
                                "start_iso": start_raw,
                                "end_iso": end_raw,
                                "start_int": int(start_int),
                                "end_int": int(end_int),
                                "label": label,
                            })
                        except Exception:
                            continue
                    _DATASET_THETA_ESTIMATION_WINDOWS_CACHE = parsed_theta_windows
                    if DEBUG_VERBOSE and parsed_theta_windows:
                        print(
                            f"[DEBUG] Loaded {len(parsed_theta_windows)} theta estimation window(s) from {_dataset_yaml_path}",
                            flush=True,
                        )
                # Optional v7 degenerate-fit controls
                # Preferred schema:
                #   time_varying_theta:
                #     min_quiet_deaths: 30
                #     degenerate_theta_max: 500
                #     degenerate_fit:
                #       theta0_max: 500
                #       action: set_zero
                _theta_degen_cfg = {}
                _tv_theta_cfg = _dataset_config.get("time_varying_theta", {})
                if isinstance(_tv_theta_cfg, dict):
                    _theta_degen_cfg = _tv_theta_cfg.get("degenerate_fit", {}) or {}
                if not isinstance(_theta_degen_cfg, dict) or not _theta_degen_cfg:
                    _theta_degen_cfg = _dataset_config.get("degenerate_fit", {}) or {}
                if isinstance(_theta_degen_cfg, dict):
                    parsed_cfg = {}
                    # Aliases supported by spec prose
                    try:
                        min_quiet_deaths = None
                        if isinstance(_tv_theta_cfg, dict):
                            min_quiet_deaths = _tv_theta_cfg.get("min_quiet_deaths")
                        if min_quiet_deaths is None:
                            min_quiet_deaths = _dataset_config.get("min_quiet_deaths")
                        if min_quiet_deaths is not None:
                            min_quiet_deaths = int(min_quiet_deaths)
                            if min_quiet_deaths >= 0:
                                parsed_cfg["min_quiet_deaths"] = min_quiet_deaths
                    except Exception:
                        pass
                    try:
                        theta0_max = _theta_degen_cfg.get("theta0_max")
                        if theta0_max is None and isinstance(_tv_theta_cfg, dict):
                            theta0_max = _tv_theta_cfg.get("degenerate_theta_max")
                        if theta0_max is None:
                            theta0_max = _dataset_config.get("degenerate_theta_max")
                        if theta0_max is not None:
                            theta0_max = float(theta0_max)
                            if np.isfinite(theta0_max) and theta0_max > 0.0:
                                parsed_cfg["theta0_max"] = theta0_max
                    except Exception:
                        pass
                    try:
                        bad_fit_relrmse_threshold = _theta_degen_cfg.get("bad_fit_relrmse_threshold")
                        if bad_fit_relrmse_threshold is None and isinstance(_tv_theta_cfg, dict):
                            bad_fit_relrmse_threshold = _tv_theta_cfg.get("bad_fit_relrmse_threshold")
                        if bad_fit_relrmse_threshold is None:
                            bad_fit_relrmse_threshold = _dataset_config.get("bad_fit_relrmse_threshold")
                        if bad_fit_relrmse_threshold is not None:
                            bad_fit_relrmse_threshold = float(bad_fit_relrmse_threshold)
                            if np.isfinite(bad_fit_relrmse_threshold) and bad_fit_relrmse_threshold > 0.0:
                                parsed_cfg["bad_fit_relrmse_threshold"] = bad_fit_relrmse_threshold
                    except Exception:
                        pass
                    try:
                        action = str(_theta_degen_cfg.get("action", "")).strip().lower()
                    except Exception:
                        action = ""
                    if action in ("set_zero", "warn_only"):
                        parsed_cfg["action"] = action
                    _DATASET_THETA_DEGENERATE_CFG_CACHE = parsed_cfg
                    if DEBUG_VERBOSE and parsed_cfg:
                        print(
                            f"[DEBUG] Loaded theta degenerate-fit config from {_dataset_yaml_path}: {parsed_cfg}",
                            flush=True,
                        )
                if isinstance(_tv_theta_cfg, dict):
                    try:
                        _gg = _tv_theta_cfg.get("gompertz_gamma")
                        if _gg is not None:
                            _gg = float(_gg)
                            if np.isfinite(_gg) and _gg > 0.0:
                                _DATASET_GOMPERTZ_THETA_CFG_CACHE["gamma_per_year"] = _gg
                                _DATASET_GOMPERTZ_THETA_CFG_CACHE["gamma_per_week"] = _gg / 52.0
                    except Exception:
                        pass
                    try:
                        _ka = _tv_theta_cfg.get("k_anchor_weeks")
                        if _ka is not None:
                            _ka = int(_ka)
                            if _ka > 0:
                                _DATASET_GOMPERTZ_THETA_CFG_CACHE["k_anchor_weeks"] = _ka
                    except Exception:
                        pass
                    try:
                        _kat = _tv_theta_cfg.get("k_anchor_tolerance")
                        if _kat is not None:
                            _kat = float(_kat)
                            if np.isfinite(_kat) and 0.0 <= _kat < 1.0:
                                _DATASET_GOMPERTZ_THETA_CFG_CACHE["k_anchor_tolerance"] = _kat
                    except Exception:
                        pass
                    try:
                        _ctol = _tv_theta_cfg.get("convergence_tol")
                        if _ctol is not None:
                            _ctol = float(_ctol)
                            if np.isfinite(_ctol) and _ctol > 0.0:
                                _DATASET_GOMPERTZ_THETA_CFG_CACHE["convergence_tol"] = _ctol
                    except Exception:
                        pass
                    try:
                        _mit = _tv_theta_cfg.get("max_iterations")
                        if _mit is not None:
                            _mit = int(_mit)
                            if _mit >= 1:
                                _DATASET_GOMPERTZ_THETA_CFG_CACHE["max_iterations"] = _mit
                    except Exception:
                        pass
                    if DEBUG_VERBOSE:
                        print(
                            f"[DEBUG] Loaded Gompertz theta fit config from {_dataset_yaml_path}: {_DATASET_GOMPERTZ_THETA_CFG_CACHE}",
                            flush=True,
                        )
        except Exception as _e_config:
            # Only print warning for non-ImportError exceptions (file read errors, etc.)
            if DEBUG_VERBOSE and 'yaml' not in str(_e_config).lower() and 'import' not in str(_e_config).lower():
                print(f"[DEBUG] Could not load dose pairs from {_dataset_yaml_path}: {_e_config}", flush=True)
    
    return _DATASET_DOSE_PAIRS_CACHE

def get_dose_pairs(sheet_name):
    """
    Get dose pairs based on sheet name.
    
    This function implements sheet-specific dose configurations to handle different
    vaccination schedules and data availability across different enrollment periods.
    
    The dose pairs are designed so that the lower dose is always the denominator,
    providing consistent relative risk comparisons across different vaccination levels.
    """
    # Global override for sensitivity: if provided, use it for all sheets
    if OVERRIDE_DOSE_PAIRS is not None:
        return OVERRIDE_DOSE_PAIRS

    sheet_name = _canonical_dose_enrollment_key(sheet_name)
    _dose_pairs_config = _load_dataset_dose_pairs_config()
    if sheet_name in _dose_pairs_config:
        return _dose_pairs_config[sheet_name]
    if "default" in _dose_pairs_config:
        return _dose_pairs_config["default"]

    # Hardcoded defaults (backward compatibility)
    if sheet_name in ("2021-13", "2021_13"):
        # Early 2021 sheet: max dose is 2, only doses 0, 1, 2
        return [(1,0), (2,0), (2,1)]
    elif sheet_name in ("2021-20", "2021_20"):
        # Mid 2021 sheet: max dose is 2, only doses 0, 1, 2
        return [(1,0), (2,0), (2,1)]
    elif sheet_name == "2021_24":
        # Mid 2021 sheet: max dose is 2, only doses 0, 1, 2
        return [(1,0), (2,0), (2,1)]
    elif sheet_name == "2022_06":
        # 2022 sheet: includes dose 3 comparisons (add 3 vs 1)
        return [(1,0), (2,0), (2,1), (3,2), (3,1), (3,0)]
    elif sheet_name in ("2022-26", "2022_26"):
        # 2022 sheet: "5 months after booster" cohort - includes dose 3 comparisons like 2022_06
        return [(1,0), (2,0), (2,1), (3,2), (3,1), (3,0)]
    elif sheet_name == "2022_47":
        # Late 2022 sheet: include all combinations from 2022_06 plus 4 vs lower doses
        return [
            (1,0), (2,0), (2,1), (3,2), (3,1), (3,0),
            (4,3), (4,2), (4,1), (4,0)
        ]
    else:
        # Default: max dose is 2
        return [(1,0), (2,0), (2,1)]

def compute_group_slopes_lookup(df, sheet_name, logger=None):
    """[Deprecated] Lookup-based slopes removed. Use compute_group_slopes_dynamic instead."""
    slopes = {}
    for (yob, dose), g in df.groupby(["YearOfBirth", "Dose"], sort=False):
        slopes[(yob, dose)] = 0.0
        return slopes
    
def _parse_iso_year_week(s: str):
    # Note: datetime is already imported at module level
    y, w = s.split("-")
    # ISO week to date: Monday of that ISO week
    return datetime.fromisocalendar(int(y), int(w), 1)

def get_covid_correction_config():
    """Return parsed NPH correction config or None.

    Supported config surface:
      - `mode`: `off | identified_only | forced_alpha`
      - `identified_alpha`: optional identified production alpha source
      - `forced_alpha`: explicit sensitivity alpha
      - `neutralization`: currently `symmetric_all_cohorts`
    """
    _load_dataset_dose_pairs_config()
    if not _DATASET_COVID_CORRECTION_CACHE:
        return None
    start_str = _DATASET_COVID_CORRECTION_CACHE.get("startDate")
    end_str = _DATASET_COVID_CORRECTION_CACHE.get("endDate")
    correction_mode = str(os.environ.get("KCOR_NPH_MODE") or _DATASET_COVID_CORRECTION_CACHE.get("mode", "identified_only")).strip()
    neutralization = str(
        _DATASET_COVID_CORRECTION_CACHE.get("neutralization", "symmetric_all_cohorts")
    ).strip()
    forced_alpha = _DATASET_COVID_CORRECTION_CACHE.get("forced_alpha")
    identified_alpha = _DATASET_COVID_CORRECTION_CACHE.get("identified_alpha")
    apply_alpha = None
    alpha_source = None
    skip_reason = None
    if correction_mode == "off":
        skip_reason = "mode_off"
    elif correction_mode == "identified_only":
        if identified_alpha is None:
            skip_reason = "missing_identified_alpha"
        else:
            alpha_val = float(identified_alpha)
            if not np.isfinite(alpha_val) or alpha_val <= 0.0:
                skip_reason = "invalid_identified_alpha"
            else:
                apply_alpha = alpha_val
                alpha_source = "identified_alpha"
    elif correction_mode == "forced_alpha":
        if forced_alpha is None:
            skip_reason = "missing_forced_alpha"
        else:
            alpha_val = float(forced_alpha)
            if not np.isfinite(alpha_val) or alpha_val <= 0.0:
                skip_reason = "invalid_forced_alpha"
            else:
                apply_alpha = alpha_val
                alpha_source = "forced_alpha"
    else:
        raise ValueError(f"Unsupported NPH_correction.mode: {correction_mode!r}")
    try:
        start_dt = _parse_iso_year_week(str(start_str))
        end_dt = _parse_iso_year_week(str(end_str))
    except (TypeError, ValueError) as exc:
        if apply_alpha is None:
            return None
        raise ValueError(
            "Active NPH_correction requires valid startDate and endDate as ISO year-week numbers (for example, 2021-40) "
            f"(got {start_str!r} and {end_str!r})"
        ) from exc
    if neutralization != "symmetric_all_cohorts":
        raise ValueError(f"Unsupported NPH_correction.neutralization: {neutralization!r}")
    if apply_alpha is not None and start_dt > end_dt:
        raise ValueError(f"NPH_correction.startDate ({start_str}) must be on or before endDate ({end_str})")
    return {
        "start_dt": start_dt,
        "end_dt": end_dt,
        "mode": correction_mode,
        "neutralization": neutralization,
        "apply_alpha": apply_alpha,
        "alpha_source": alpha_source,
        "apply_correction": bool(apply_alpha is not None),
        "skip_reason": skip_reason,
        "forced_alpha": None if forced_alpha is None else float(forced_alpha),
        "identified_alpha": None if identified_alpha is None else float(identified_alpha),
        "tolerance": NPH_IDENTITY_TOL,
    }


def get_theta_estimation_windows():
    """Return parsed theta_estimation_windows from dataset YAML."""
    _load_dataset_dose_pairs_config()
    if not _DATASET_THETA_ESTIMATION_WINDOWS_CACHE:
        return []
    return list(_DATASET_THETA_ESTIMATION_WINDOWS_CACHE)


def get_theta_degenerate_fit_config():
    """Return theta degenerate-fit guard config with defaults."""
    _load_dataset_dose_pairs_config()
    cfg = _DATASET_THETA_DEGENERATE_CFG_CACHE or {}
    out = {
        "min_quiet_deaths": 30,
        "theta0_max": 500.0,
        "bad_fit_relrmse_threshold": 1e5,
        "action": "set_zero",
    }
    if isinstance(cfg, dict):
        try:
            min_quiet_deaths = int(cfg.get("min_quiet_deaths", out["min_quiet_deaths"]))
            if min_quiet_deaths >= 0:
                out["min_quiet_deaths"] = min_quiet_deaths
        except Exception:
            pass
        try:
            theta0_max = float(cfg.get("theta0_max", out["theta0_max"]))
            if np.isfinite(theta0_max) and theta0_max > 0.0:
                out["theta0_max"] = theta0_max
        except Exception:
            pass
        try:
            bad_fit_relrmse_threshold = float(
                cfg.get("bad_fit_relrmse_threshold", out["bad_fit_relrmse_threshold"])
            )
            if np.isfinite(bad_fit_relrmse_threshold) and bad_fit_relrmse_threshold > 0.0:
                out["bad_fit_relrmse_threshold"] = bad_fit_relrmse_threshold
        except Exception:
            pass
        action = str(cfg.get("action", out["action"])).strip().lower()
        if action in ("set_zero", "warn_only"):
            out["action"] = action
    return out


def get_gompertz_theta_fit_config():
    """Return Gompertz theta0 fit parameters from dataset YAML (with defaults)."""
    _load_dataset_dose_pairs_config()
    cfg = _DATASET_GOMPERTZ_THETA_CFG_CACHE or {
        "gamma_per_year": 0.085,
        "k_anchor_weeks": 4,
        "gamma_per_week": 0.085 / 52.0,
        "k_anchor_tolerance": 0.20,
        "convergence_tol": 1e-8,
        "max_iterations": DEFAULT_GOMPERTZ_MAX_ITERATIONS,
    }
    return {
        "gamma_per_year": float(cfg["gamma_per_year"]),
        "k_anchor_weeks": int(cfg["k_anchor_weeks"]),
        "gamma_per_week": float(cfg["gamma_per_week"]),
        "k_anchor_tolerance": float(cfg["k_anchor_tolerance"]),
        "convergence_tol": float(cfg["convergence_tol"]),
        "max_iterations": int(cfg["max_iterations"]),
    }


def _apply_theta_degenerate_guard(theta_hat, cfg):
    """Apply configurable degeneracy rule to theta estimates.

    Degenerate detector:
      theta_hat > theta0_max
    """
    flagged = False
    reason = ""
    theta_eff = theta_hat
    if not np.isfinite(theta_hat):
        return theta_eff, flagged, reason

    theta0_max = float(cfg.get("theta0_max", 500.0))
    action = str(cfg.get("action", "set_zero")).strip().lower()
    if bool(theta_hat > theta0_max):
        flagged = True
        reason = f"theta0>{theta0_max:g}"
        if action == "set_zero":
            theta_eff = 0.0
    return theta_eff, flagged, reason


def _log_kcor7_degenerate_or_unidentifiable(
    degenerate_flag,
    theta0_raw,
    k_hat,
    gamma_per_week,
    theta0_max,
    enroll_label,
    yob_val,
    dose_val,
    relrmse_hspan,
    theta_applied,
    dual_print_fn,
):
    """If degenerate: log Gompertz unidentifiable when gamma_per_week/k_hat exceeds screen.

    k_hat is the anchor mean of hazard_eff = hazard_from_mr(MR), i.e. **per-week** integrated
    hazard increment (MR is weekly D_t/Y_t). gamma_per_week matches the Gompertz fit in
    fit_theta0_gompertz (gamma_per_year/52). The screen

        gamma_per_week / k_hat > theta0_max / 52

    is equivalent to the previously used (but unit-mixed) gamma_per_year / k_hat > theta0_max.
    """
    if not degenerate_flag:
        return
    tmax = float(theta0_max)
    ratio_threshold = tmax / 52.0
    ratio = np.nan
    if np.isfinite(k_hat) and float(k_hat) > 0.0 and np.isfinite(gamma_per_week) and float(gamma_per_week) > 0.0:
        ratio = float(gamma_per_week) / float(k_hat)
    rel_str = f"{float(relrmse_hspan):.6g}" if np.isfinite(relrmse_hspan) else "nan"
    if np.isfinite(ratio) and ratio > ratio_threshold:
        dual_print_fn(
            f"[KCOR7_GOMPERTZ_UNIDENTIFIABLE] enroll={enroll_label}, yob={yob_val}, dose={int(dose_val)}\n"
            f"  gamma_per_week/k_hat = {ratio:.4g} > theta0_max/52 = {ratio_threshold:g}\n"
            f"  Gompertz model unidentifiable for this cohort — theta0 set to 0"
        )
    else:
        dual_print_fn(
            f"[KCOR7_DEGENERATE] enroll={enroll_label}, yob={yob_val}, dose={int(dose_val)}, "
            f"theta0_raw={float(theta0_raw):.6g}, relRMSE={rel_str} -> theta0_applied={float(theta_applied):.1f}"
        )


def _apply_theta_min_deaths_guard(theta_hat, total_quiet_deaths, cfg):
    """If quiet-window deaths are too sparse, force no correction."""
    flagged = False
    reason = ""
    theta_eff = theta_hat
    try:
        deaths = float(total_quiet_deaths)
    except Exception:
        return theta_eff, flagged, reason
    if not np.isfinite(deaths):
        return theta_eff, flagged, reason
    min_quiet_deaths = int(cfg.get("min_quiet_deaths", 30))
    if deaths < float(min_quiet_deaths):
        flagged = True
        reason = f"quiet_deaths<{min_quiet_deaths}"
        theta_eff = 0.0
    return theta_eff, flagged, reason


def _format_theta_windows_label(theta_windows):
    if not theta_windows:
        return f"{KCOR6_QUIET_START_ISO}..{KCOR6_QUIET_END_ISO}"
    chunks = []
    for w in theta_windows:
        start_iso = str(w.get("start_iso", "")).strip()
        end_iso = str(w.get("end_iso", "")).strip()
        label = str(w.get("label", "")).strip()
        if label:
            chunks.append(f"{start_iso}..{end_iso} ({label})")
        else:
            chunks.append(f"{start_iso}..{end_iso}")
    return "; ".join(chunks)


def _build_theta_quiet_mask(iso_int, t_vals):
    """Build quiet-window mask for theta estimation.

    Uses `theta_estimation_windows` if configured; otherwise falls back to KCOR6 quietWindow.
    """
    t_arr = np.asarray(t_vals, dtype=float)
    if iso_int is None:
        return np.ones_like(t_arr, dtype=bool), "all_dates_fallback", "all_dates_fallback"

    iso_arr = np.asarray(iso_int, dtype=float)
    valid_iso = np.isfinite(iso_arr)
    quiet_mask = np.zeros_like(t_arr, dtype=bool)
    theta_windows = get_theta_estimation_windows()
    if theta_windows:
        for w in theta_windows:
            w_start = int(w["start_int"])
            w_end = int(w["end_int"])
            quiet_mask[valid_iso] |= (iso_arr[valid_iso] >= w_start) & (iso_arr[valid_iso] <= w_end)
        return quiet_mask, "theta_estimation_windows", _format_theta_windows_label(theta_windows)

    quiet_start_int = iso_label_to_int(KCOR6_QUIET_START_ISO)
    quiet_end_int = iso_label_to_int(KCOR6_QUIET_END_ISO)
    quiet_mask[valid_iso] = (iso_arr[valid_iso] >= quiet_start_int) & (iso_arr[valid_iso] <= quiet_end_int)
    return quiet_mask, "legacy_quiet_window", f"{KCOR6_QUIET_START_ISO}..{KCOR6_QUIET_END_ISO}"

def apply_covid_correction_in_place(df, covid_cfg, kcor6_params_map=None, sheet_name=None):
    """Adjust hazard_raw in-place during the configured NPH interval.

    DEPRECATED: pre-inversion raw-hazard correction replaced by
    apply_nph_correction_post_inversion() called after invert_gamma_frailty().
    This function is now a no-op; body preserved for audit.
    """
    return
    if covid_cfg is None:
        return
    if "hazard_raw" not in df.columns:
        return
    if not bool(covid_cfg.get("apply_correction", False)):
        return
    start_dt = covid_cfg["start_dt"]
    end_dt = covid_cfg["end_dt"]
    alpha = float(covid_cfg["apply_alpha"])
    correction_mode = str(covid_cfg.get("mode", "identified_only"))
    neutralization = str(covid_cfg.get("neutralization", "symmetric_all_cohorts"))
    tolerance = float(covid_cfg.get("tolerance", NPH_IDENTITY_TOL))
    if neutralization != "symmetric_all_cohorts":
        raise ValueError(f"Unsupported NPH neutralization mode: {neutralization!r}")
    if sheet_name is None or kcor6_params_map is None:
        return
    if not np.isfinite(alpha) or alpha <= 0.0:
        return
    hazard_before = df["hazard_raw"].to_numpy(dtype=float).copy()
    if correction_mode == "forced_alpha" and abs(alpha - 1.0) <= tolerance:
        max_delta = float(np.max(np.abs(df["hazard_raw"].to_numpy(dtype=float) - hazard_before))) if len(df) else 0.0
        if max_delta > tolerance:
            raise RuntimeError(
                f"NPH forced_alpha identity check failed: max hazard_raw delta {max_delta:.3e} exceeds tolerance {tolerance:.3e}"
            )
        return

    group_cols = ["YearOfBirth", "Dose"]
    if MONTE_CARLO_MODE and "mc_id" in df.columns:
        group_cols = ["mc_id"] + group_cols

    adjusted_any = False
    for group_key, group in df.groupby(group_cols, sort=False):
        if MONTE_CARLO_MODE and "mc_id" in df.columns:
            mc_id_val, yob_val, dose_val = group_key
            params = kcor6_params_map.get((sheet_name, int(mc_id_val), int(yob_val), int(dose_val)), None)
        else:
            yob_val, dose_val = group_key
            params = kcor6_params_map.get((sheet_name, int(yob_val), int(dose_val)), None)

        theta = 0.0
        if isinstance(params, dict):
            th = params.get("theta_applied", params.get("theta_hat", params.get("theta0_hat", np.nan)))
            ok = bool(params.get("success", False))
            if ok and np.isfinite(th) and float(th) >= 0.0:
                theta = float(th)

        ordered = group.sort_values("DateDied")
        ref_mask = ordered["DateDied"] == start_dt
        if not ref_mask.any():
            continue
        hazard_ref_component = float(np.nanmean(ordered.loc[ref_mask, "hazard_raw"].to_numpy(dtype=float)))
        if not np.isfinite(hazard_ref_component):
            continue
        h_raw = ordered["hazard_raw"].to_numpy(dtype=float)
        t_vals = ordered["t"].to_numpy(dtype=float) if "t" in ordered.columns else np.arange(len(ordered), dtype=float)
        h_eff_obs = np.where(t_vals >= float(DYNAMIC_HVE_SKIP_WEEKS), h_raw, 0.0)
        H_obs = np.cumsum(h_eff_obs)
        H0 = invert_gamma_frailty(H_obs, theta)
        theta_t = propagate_theta(theta, H0)
        f_vals = gamma_moment_alpha(theta_t, alpha)
        group_adjust_mask = (
            (ordered["DateDied"] >= start_dt)
            & (ordered["DateDied"] <= end_dt)
            & np.isfinite(f_vals)
            & (f_vals > EPS)
        )
        adjust_mask_arr = group_adjust_mask.to_numpy(dtype=bool)
        if not np.any(adjust_mask_arr):
            continue
        excess = h_raw - hazard_ref_component
        adjusted = hazard_ref_component + (excess / np.asarray(f_vals, dtype=float))
        df.loc[ordered.index[adjust_mask_arr], "hazard_raw"] = np.clip(adjusted[adjust_mask_arr], 0.0, None)
        adjusted_any = True
    if adjusted_any:
        df["hazard_raw"] = np.clip(df["hazard_raw"], 0.0, None)

def post_wave_baseline_increases(observed_increases, theta, alpha, baseline_end, wave_end):
    """Invert conditional survival from wave exit in log gamma-scale coordinates."""
    observed = np.asarray(observed_increases, dtype=float)
    if theta == 0:
        return observed.copy()
    survivor = _survivor_module()
    log_exit = float(survivor.log_gamma_scale(baseline_end, theta))
    proportional = wave_end == 0.0 or alpha == 1.0
    if alpha == 1.0 and wave_end > 0.0:
        log_exit = float(np.logaddexp(log_exit, math.log(theta) + math.log(wave_end)))

    result = np.zeros_like(observed)
    previous = 0.0
    try:
        wave_at_exit = 0.0 if proportional else survivor.wave_log_at_scale(log_exit, wave_end, theta, alpha)
    except ArithmeticError:
        result.fill(np.nan)
        return result

    def gain(log_increase):
        return ((log_increase / theta) + wave_at_exit
                - survivor.wave_log_at_scale(log_exit + log_increase, wave_end, theta, alpha))

    log_multiplier = log_exit - math.log(theta)
    for i, target in enumerate(observed):
        if target > 0 and (i == 0 or target != observed[i - 1]):
            try:
                bound = theta * target
                level = bound if proportional else survivor.solve_increase(
                    gain, target, bound - theta * wave_at_exit)
                if level > 0:
                    # log(expm1(level)) without overflowing at large level.
                    log_expm1 = level + math.log(-math.expm1(-level))
                    previous = math.exp(log_multiplier + log_expm1)
                else:
                    previous = 0.0
                if not math.isfinite(previous):
                    raise ArithmeticError("Post-wave exposure outside finite range")
                if previous > 0:
                    achieved = float(np.logaddexp(0.0, math.log(previous) - log_multiplier))
                    implied = achieved/theta if proportional else gain(achieved)
                else:
                    implied = 0.0
                if abs(implied - target) > survivor.SURVIVAL_ATOL + survivor.SURVIVAL_RTOL * abs(target):
                    raise ArithmeticError("Post-wave exposure does not reproduce the target hazard")
            except ArithmeticError:
                result[i:] = np.nan
                break
        result[i] = previous
    return result



def _apply_nph_identity_or_fallback(
    H0,
    t_vals,
    dates,
    theta_applied,
    alpha,
    start_dt,
    end_dt,
    k_hat,
    gamma_per_week,
    t_rebased=None,
    observed_cumhaz=None,
):
    """Apply NPH alpha correction to frailty-neutral cumulative hazard H0(t).

    This is the post-inversion replacement for apply_covid_correction_in_place.
    It operates entirely in cumulative-hazard space after gamma-frailty inversion,
    using the cohort's fitted Gompertz baseline path as the wave-excess reference.

    The correction divides only the strictly positive wave excess above the Gompertz
    baseline by a divisor on the inverted scale. At the first modeled wave week
    this is the opening survivor alpha moment divided by the opening survivor
    mean, assuming baseline-only selection up to entry. Points where H0 is at or
    below the baseline (delta <= 0) are left unchanged (H_corr = H0 there), since
    negative delta is a valid signal that H0 is below the baseline and should not be
    corrected.

    The H_ref path starts at the cumulative hazard before the first modeled wave
    week (zero at the origin) and includes that week's and each following week's Gompertz
    baseline integrated over the full week, using the same growth factor as the fitter.

    Parameters
    ----------
    H0 : np.ndarray, shape (n,)
        Frailty-neutral cumulative hazard from invert_gamma_frailty.
    t_vals : np.ndarray, shape (n,)
        Cohort time index (same convention as KCOR pipeline).
    dates : np.ndarray, shape (n,)
        DateDied array aligned with H0.
    theta_applied : float
        Cohort theta used in invert_gamma_frailty.
    alpha : float
        NPH alpha parameter.
    start_dt : datetime-like
        Wave window start date.
    end_dt : datetime-like
        Wave window end date.
    k_hat : float
        Gompertz k from kcor6_params_map["k_hat"].
    gamma_per_week : float
        Gompertz slope from get_gompertz_theta_fit_config()["gamma_per_week"].
    t_rebased : np.ndarray or None
        t - DYNAMIC_HVE_SKIP_WEEKS; derived from t_vals if None.

    observed_cumhaz : np.ndarray or None
        Observed cumulative hazard before gamma inversion. The production path
        supplies it directly. When omitted, recover it from H0 on its model scale.
    After wave exit the existing baseline and attributed wave hazard define the
    survivor distribution. Invert subsequent survival relative to that boundary.

    Returns
    -------
    H_corr : np.ndarray, shape (n,)
        NPH-corrected cumulative hazard (monotone non-decreasing).
    diagnostics : dict
        Keys: correction_mode, max_abs_change, wave_points, corrected_points,
        skipped_nonpositive_excess, f_min, f_max, any_nonmonotone_fixed,
        post_wave_level_shift (level difference at exit), post_wave_exposure.
    """
    diag = {
        "correction_mode": "forced_alpha",
        "max_abs_change": 0.0,
        "wave_points": 0,
        "corrected_points": 0,
        "skipped_nonpositive_excess": 0,
        "f_min": float("nan"),
        "f_max": float("nan"),
        "any_nonmonotone_fixed": False,
        "post_wave_level_shift": 0.0,
        "post_wave_exposure": 0.0,
    }

    # Guard: identity shortcut
    if abs(alpha - 1.0) <= NPH_IDENTITY_TOL:
        diag["correction_mode"] = "identity"
        return H0.copy(), diag

    # Guard: missing / non-finite Gompertz parameters
    if not (np.isfinite(k_hat) and np.isfinite(gamma_per_week) and k_hat > 0.0):
        diag["correction_mode"] = "skipped_missing_params"
        return H0.copy(), diag

    n = len(H0)
    if n == 0:
        return H0.copy(), diag

    # Wave mask — convert bounds to numpy.datetime64 so the comparison works
    # whether dates is an array of numpy.datetime64 (from pd.to_datetime().to_numpy())
    # or of Python datetime objects.
    start_np = np.datetime64(start_dt, "ns")
    end_np = np.datetime64(end_dt, "ns")
    dates_arr = np.asarray(dates, dtype="datetime64[ns]")
    # t_rebased
    if t_rebased is None:
        t_reb = t_vals - float(DYNAMIC_HVE_SKIP_WEEKS)
    else:
        t_reb = np.asarray(t_rebased, dtype=float)

    wave_mask = (dates_arr >= start_np) & (dates_arr <= end_np) & (t_reb >= 0)
    wave_indices = np.where(wave_mask)[0]
    diag["wave_points"] = int(wave_indices.size)

    if wave_indices.size == 0:
        diag["correction_mode"] = "no_wave_points"
        return H0.copy(), diag

    i0 = int(wave_indices[0])
    # H0 contains end-of-week totals. The first wave week's deaths have not
    # selected the survivors present at its opening.
    opening_total = H0[i0 - 1] if i0 > 0 else 0.0
    entry_mean, entry_moment = _wave_entry_moments(float(theta_applied), opening_total, alpha)
    # Later weeks retain the existing empirical factor. At entry, ordinary
    # gamma inversion scales observed hazard increments by 1 / entry_mean.
    theta_t = propagate_theta(float(theta_applied), H0)
    f_vals = gamma_moment_alpha(theta_t, alpha)
    f_vals[i0] = entry_moment / entry_mean
    diag["entry_survivor_mean"] = float(entry_mean)
    diag["entry_survivor_moment"] = float(entry_moment)

    f_wave = f_vals[wave_mask]
    finite_f = f_wave[np.isfinite(f_wave) & (f_wave > EPS)]
    if finite_f.size > 0:
        diag["f_min"] = float(finite_f.min())
        diag["f_max"] = float(finite_f.max())

    # Gompertz baseline path H_ref (only computed over wave window)
    h_base = k_hat * safe_exp(gamma_per_week * t_reb) * _gompertz_week_factor(gamma_per_week)
    H_ref = np.full(n, np.nan, dtype=float)

    H_ref[i0] = opening_total + h_base[i0]
    for i in wave_indices[1:]:
        H_ref[i] = H_ref[i - 1] + h_base[i]

    # Apply correction: only strictly positive excess above Gompertz baseline
    H_corr = H0.copy()
    delta = H0 - H_ref

    positive_excess = delta > EPS
    valid = (
        wave_mask
        & positive_excess
        & np.isfinite(f_vals)
        & (f_vals > EPS)
        & np.isfinite(H_ref)
    )

    skipped = int(np.sum(wave_mask & ~positive_excess))
    diag["skipped_nonpositive_excess"] = skipped

    if np.any(valid):
        H_corr[valid] = H_ref[valid] + delta[valid] / f_vals[valid]
    diag["corrected_points"] = int(np.sum(valid))

    # Monotonicity repair
    H_corr_mono = np.maximum.accumulate(H_corr)
    if not np.array_equal(H_corr_mono, H_corr):
        diag["any_nonmonotone_fixed"] = True
    H_corr = H_corr_mono

    # Keep the terminal wave attribution from the in-window calculation. The
    # cumulative maximum is a display/monotonicity repair, not wave exposure.
    i_end = int(wave_indices[-1])
    wave_end = float(delta[i_end] / f_vals[i_end]) if valid[i_end] else 0.0
    diag["post_wave_exposure"] = wave_end
    diag["post_wave_level_shift"] = float(H_corr[i_end] - H0[i_end])
    if i_end + 1 < n:
        tail = slice(i_end + 1, None)
        if wave_end == 0.0 or theta_applied < KCOR6_THETA_EPS:
            increases = H0[tail] - H0[i_end]
        else:
            if observed_cumhaz is None:
                observed_cumhaz = np.log1p(theta_applied * H0) / theta_applied
            H_obs = np.asarray(observed_cumhaz, dtype=float)
            increases = post_wave_baseline_increases(
                H_obs[tail] - H_obs[i_end], theta_applied, alpha, H_ref[i_end], wave_end
            )
        H_corr[tail] = H_corr[i_end] + increases

    diag["max_abs_change"] = float(np.max(np.abs(H_corr - H0)))

    return H_corr, diag


def select_dynamic_anchor_offsets(enrollment_date, df_dates):
    """Deprecated; dynamic anchors removed. Return (None, None)."""
    return (None, None)

def compute_group_slopes_dynamic(df, sheet_name, dual_print_fn=None):
    """Deprecated: return zero slopes; slope2 handles normalization at hazard level."""
    slopes = {}
    for (yob, dose), _ in df.groupby(["YearOfBirth","Dose"], sort=False):
        slopes[(yob, dose)] = 0.0
    return slopes

def compute_death_slopes_lookup(df, sheet_name, logger=None):
    """[Deprecated] Deaths-based lookup slopes removed. Using 0.0 slopes here."""
    slopes = {}
    for (yob, dose), g in df.groupby(["YearOfBirth","Dose"], sort=False):
        slopes[(yob, dose)] = 0.0
    return slopes

def adjust_mr(df, slopes, t0=SLOPE_ANCHOR_T):
    """Multiplicative slope removal on MR with anchoring at week index t0 (enrollment)."""
    def f(row):
        b = slopes.get((row["YearOfBirth"], row["Dose"]), 0.0)
        return row["MR"] * safe_exp(-b * (row["t"] - float(t0)))
    return df.assign(MR_adj=df.apply(f, axis=1))

def safe_sqrt(x, eps=EPS):
    """Safe square root with clipping."""
    return np.sqrt(np.clip(x, eps, None))


def apply_moving_average(df, window=None, centered=None):
    """Apply centered moving average smoothing to MR values before quantile regression.
    
    Args:
        window: Total length of moving average (e.g., 8 weeks = 4 weeks on either side)
        centered: If True, use centered MA (4 weeks before + 4 weeks after each point)
    """
    df_smooth = df.copy()
    
    # Deprecated: return df unchanged, with MR_smooth equal to MR for compatibility
    df_smooth["MR_smooth"] = df_smooth.get("MR", np.nan)
    
    return df_smooth

def _iso_to_date_slope6(isostr: str):
    """Convert ISO week string (YYYY-WW) to datetime (Monday of that week)."""
    y, w = isostr.split("-")
    return datetime.fromisocalendar(int(y), int(w), 1)

def _iso_week_list_slope6(start_iso: str, end_iso: str):
    """Generate list of ISO week strings from start to end (inclusive)."""
    start_dt = _iso_to_date_slope6(start_iso)
    end_dt = _iso_to_date_slope6(end_iso)
    if end_dt < start_dt:
        raise RuntimeError("slope6 window end before start")
    weeks = []
    cur = start_dt
    while cur <= end_dt:
        iso = cur.isocalendar()
        weeks.append(f"{iso.year}-{int(iso.week):02d}")
        cur = cur + timedelta(weeks=1)
    return weeks

def select_slope6_baseline_window(df_all_sheets_list, dual_print_fn=None):
    """
    Select a single global baseline window for Slope6 normalization (fit window).
    
    Uses a fixed window: 2022-01 to SLOPE_FIT_END_ISO (week 1 of 2022 through the configured end week).
    
    Args:
        df_all_sheets_list: List of (sheet_name, df) tuples containing all enrollment sheets' data
        dual_print_fn: Optional logging function
        
    Returns:
        Tuple (start_iso_week, end_iso_week) in format ("YYYY-WW", "YYYY-WW")
    """
    def _print(msg):
        if dual_print_fn:
            dual_print_fn(msg)
        else:
            print(msg)
    
    # Fixed window: 2022-01 to SLOPE_FIT_END_ISO
    baseline_window = ("2022-01", SLOPE_FIT_END_ISO)
    
    _print(f"SLOPE6_FIT_WINDOW,selected={baseline_window[0]}..{baseline_window[1]} (week 1 of 2022 through {SLOPE_FIT_END_ISO}, fixed)")
    return baseline_window

def fit_linear_median(t, logh, tau=0.5):
    """
    Fit logh ≈ a_lin + b_lin * t_c using median quantile regression.
    
    Parameters
    ----------
    t : array-like
        Time values (1D array).
    logh : array-like
        log(hazard) values aligned with t.
    tau : float
        Quantile level, default 0.5 (median).
    
    Returns
    -------
    a_lin, b_lin, t_mean : floats
        Fitted intercept, slope, and the time centering constant t_mean.
    """
    t = np.asarray(t)
    logh = np.asarray(logh)
    t_mean = t.mean()
    t_c = t - t_mean
    
    # Use statsmodels QuantReg for quantile regression
    X = sm.add_constant(np.array(t_c))  # [1, t_c]
    y = np.array(logh)
    
    qr_model = sm.QuantReg(y, X)
    qr_res = qr_model.fit(q=tau)
    
    a_lin = float(qr_res.params[0])  # intercept
    b_lin = float(qr_res.params[1])   # slope
    
    return a_lin, b_lin, float(t_mean)

def fit_slope7_depletion(s, logh):
    """
    Fit depletion-mode normalization using Trust Region Reflective nonlinear least squares.
    
    Models log-hazard as: log h(s) = C + (k_0 + Δk)*s - Δk*τ*(1 - e^(-s/τ))
    where k_∞ = k_0 + Δk.
    
    Conditional constraint: When k_0 < 0 (depletion case), k_∞ ≥ k_0 (delta_k ≥ 0) is enforced.
    When k_0 ≥ 0, delta_k can be negative (no depletion constraint).
    
    Parameters
    ----------
    s : array-like
        Time values in weeks since enrollment (NOT centered, s=0 at enrollment).
    logh : array-like
        log(hazard) values aligned with s.
    
    Returns
    -------
    (C, k_inf, k_0, tau) : tuple of floats
        Fitted parameters:
        - C: intercept
        - k_inf (kb): long-run background slope = k_0 + Δk
        - k_0 (ka): slope at enrollment (may be negative or positive)
        - tau: depletion timescale in weeks (must be > 0)
        When k_0 < 0, the constraint k_inf ≥ k_0 ensures the slope b(s) is monotonically increasing.
        When k_0 ≥ 0, no such constraint is applied.
        Returns (np.nan, np.nan, np.nan, np.nan) on failure.
    initial_params : tuple
        (C_init, k_0_init, delta_k_init, tau_init) - initial parameter estimates
    """
    s = np.asarray(s, dtype=float)
    logh = np.asarray(logh, dtype=float)
    
    # Remove invalid values
    valid_mask = np.isfinite(s) & np.isfinite(logh)
    if valid_mask.sum() < SLOPE6_MIN_DATA_POINTS:
        return (np.nan, np.nan, np.nan, np.nan), (np.nan, np.nan, np.nan, np.nan)
    
    s_valid = s[valid_mask]
    logh_valid = logh[valid_mask]
    
    # Initial parameter estimates
    # C: intercept from first few points
    if len(logh_valid) >= 3:
        C_init = np.mean(logh_valid[:3])
    else:
        C_init = logh_valid[0] if len(logh_valid) > 0 else 0.0
    
    # k_0: initial slope (can be negative)
    if len(s_valid) >= 2:
        k_0_init = (logh_valid[1] - logh_valid[0]) / (s_valid[1] - s_valid[0] + EPS)
    else:
        k_0_init = 0.0
    
    # Δk: difference between long-run and initial slope
    # Conditional constraint: delta_k >= 0 only when k_0 < 0 (depletion case)
    # When k_0 >= 0, delta_k can be negative (no depletion constraint)
    MIN_DELTA_K = -0.1  # Allow negative delta_k when k_0 >= 0
    MIN_TAU = 1e-3      # Minimum value for tau bound (weeks)
    
    if len(logh_valid) >= 5:
        later_slope = (logh_valid[-1] - logh_valid[-3]) / (s_valid[-1] - s_valid[-3] + EPS)
        # Initial guess: if k_0 < 0, ensure delta_k >= 0; otherwise allow negative
        if k_0_init < 0:
            delta_k_init = max(later_slope - k_0_init, 0.001)  # Ensure Δk ≥ 0 for depletion case
        else:
            delta_k_init = later_slope - k_0_init  # Can be negative when k_0 >= 0
    else:
        # If we can't estimate later slope, use small positive for depletion case, zero otherwise
        delta_k_init = 0.001 if k_0_init < 0 else 0.0
    
    # tau: depletion timescale (weeks), initial guess based on data span
    tau_init = max((s_valid.max() - s_valid.min()) / 3.0, max(MIN_TAU * 10, 1.0))  # Ensure well above bound
    
    # Store initial estimates for return (before clipping)
    initial_params = (float(C_init), float(k_0_init), float(delta_k_init), float(tau_init))
    
    # Parameter vector: [C, k_0, Δk, tau]
    p0 = np.array([C_init, k_0_init, delta_k_init, tau_init], dtype=float)
    
    # Bounds: delta_k can be negative when k_0 >= 0, tau > MIN_TAU, C and k_0 unbounded
    lower_bounds = np.array([-np.inf, -np.inf, MIN_DELTA_K, MIN_TAU], dtype=float)
    upper_bounds = np.array([ np.inf,  np.inf,        np.inf,    np.inf], dtype=float)
    
    # Ensure initial guess is within bounds before calling least_squares
    p0 = np.clip(p0, lower_bounds, upper_bounds)
    bounds = (lower_bounds, upper_bounds)
    
    def residual_func(p):
        """Residual function for least squares with conditional constraint."""
        C, k_0, delta_k, tau = p
        
        # Conditional constraint: if k_0 < 0, delta_k must be >= 0 (depletion constraint)
        # If k_0 >= 0, delta_k can be negative (no constraint)
        # Add penalty to residuals if constraint is violated
        penalty = 0.0
        if k_0 < 0 and delta_k < 0:
            # Violation of depletion constraint: add large penalty
            penalty = 1e6 * (abs(delta_k) + 1.0)
        
        # Model: log h(s) = C + (k_0 + Δk)*s - Δk*τ*(1 - exp(-s/τ))
        # This is equivalent to: C + k_∞*s + (k_0 - k_∞)*τ*(1 - exp(-s/τ)) where k_∞ = k_0 + Δk
        k_inf = k_0 + delta_k
        predicted = C + k_inf * s_valid - delta_k * tau * (1.0 - np.exp(-s_valid / (tau + EPS)))
        residuals = logh_valid - predicted
        
        # Add penalty as additional residual component
        if penalty > 0:
            residuals = np.append(residuals, np.sqrt(penalty))
        
        return residuals
    
    try:
        result = least_squares(
            residual_func,
            p0,
            method='trf',  # Trust Region Reflective (supports bounds)
            bounds=bounds,
            max_nfev=1000,
            ftol=1e-8,
            xtol=1e-8
        )
        
        if result.success:
            C, k_0, delta_k, tau = result.x
            # Conditional constraint: only enforce delta_k >= 0 when k_0 < 0 (depletion case)
            # When k_0 >= 0, allow delta_k to be negative
            if k_0 < 0:
                # Depletion case: enforce k_inf >= k_0 (delta_k >= 0)
                delta_k = max(delta_k, 0.0)
            # else: k_0 >= 0, delta_k can be negative (no constraint)
            
            tau = max(tau, MIN_TAU)
            # Compute k_∞ = k_0 + Δk
            k_inf = k_0 + delta_k
            # Verify all parameters are finite
            if np.isfinite(C) and np.isfinite(k_inf) and np.isfinite(k_0) and np.isfinite(tau):
                return (float(C), float(k_inf), float(k_0), float(tau)), initial_params
            else:
                # Parameters are not finite
                return (np.nan, np.nan, np.nan, np.nan), initial_params
        else:
            # Fit did not converge
            return (np.nan, np.nan, np.nan, np.nan), initial_params
    except Exception as e:
        # Log the exception for debugging
        import warnings
        warnings.warn(f"fit_slope7_depletion failed: {str(e)}", RuntimeWarning)
        return (np.nan, np.nan, np.nan, np.nan), initial_params


def fit_slope7_depletion_lm(s, logh):
    """
    Comparator fit: depletion-mode normalization using unbounded Levenberg–Marquardt (method='lm').
    
    Uses the same functional form as fit_slope7_depletion, but WITHOUT bounds and with method='lm'
    for nonlinear least squares. Intended for diagnostics/comparison only; results are logged but
    not currently used for normalization.
    
    Returns
    -------
    (C, k_inf, k_0, tau) : tuple of floats
        Fitted parameters (same as fit_slope7_depletion)
    initial_params : tuple
        (C_init, k_0_init, delta_k_init, tau_init) - initial parameter estimates
    """
    s = np.asarray(s, dtype=float)
    logh = np.asarray(logh, dtype=float)
    
    # Remove invalid values
    valid_mask = np.isfinite(s) & np.isfinite(logh)
    if valid_mask.sum() < SLOPE6_MIN_DATA_POINTS:
        return (np.nan, np.nan, np.nan, np.nan), (np.nan, np.nan, np.nan, np.nan)
    
    s_valid = s[valid_mask]
    logh_valid = logh[valid_mask]
    
    # Initial parameter estimates (same strategy as bounded fit, but no clipping)
    if len(logh_valid) >= 3:
        C_init = np.mean(logh_valid[:3])
    else:
        C_init = logh_valid[0] if len(logh_valid) > 0 else 0.0
    
    if len(s_valid) >= 2:
        k_0_init = (logh_valid[1] - logh_valid[0]) / (s_valid[1] - s_valid[0] + EPS)
    else:
        k_0_init = 0.0
    
    if len(logh_valid) >= 5:
        later_slope = (logh_valid[-1] - logh_valid[-3]) / (s_valid[-1] - s_valid[-3] + EPS)
        # Initial guess: if k_0 < 0, ensure delta_k >= 0; otherwise allow negative
        if k_0_init < 0:
            delta_k_init = max(later_slope - k_0_init, 0.001)  # Ensure Δk ≥ 0 for depletion case
        else:
            delta_k_init = later_slope - k_0_init  # Can be negative when k_0 >= 0
    else:
        # If we can't estimate later slope, use small positive for depletion case, zero otherwise
        delta_k_init = 0.001 if k_0_init < 0 else 0.0
    
    tau_init = max((s_valid.max() - s_valid.min()) / 3.0, 1.0)
    
    # Store initial estimates for return
    initial_params = (float(C_init), float(k_0_init), float(delta_k_init), float(tau_init))
    
    p0 = np.array([C_init, k_0_init, delta_k_init, tau_init], dtype=float)
    
    def residual_func(p):
        """Residual function with conditional constraint."""
        C, k_0, delta_k, tau = p
        
        # Conditional constraint: if k_0 < 0, delta_k must be >= 0 (depletion constraint)
        # If k_0 >= 0, delta_k can be negative (no constraint)
        # Add penalty to residuals if constraint is violated
        penalty = 0.0
        if k_0 < 0 and delta_k < 0:
            # Violation of depletion constraint: add large penalty
            penalty = 1e6 * (abs(delta_k) + 1.0)
        
        k_inf = k_0 + delta_k
        predicted = C + k_inf * s_valid - delta_k * tau * (1.0 - np.exp(-s_valid / (tau + EPS)))
        residuals = logh_valid - predicted
        
        # Add penalty as additional residual component
        if penalty > 0:
            residuals = np.append(residuals, np.sqrt(penalty))
        
        return residuals
    
    try:
        result = least_squares(
            residual_func,
            p0,
            method='lm',  # Unbounded Levenberg–Marquardt for comparison
            max_nfev=1000,
            ftol=1e-8,
            xtol=1e-8
        )
        if result.success:
            C, k_0, delta_k, tau = result.x
            # Conditional constraint: only enforce delta_k >= 0 when k_0 < 0 (depletion case)
            # When k_0 >= 0, allow delta_k to be negative
            if k_0 < 0:
                # Depletion case: enforce k_inf >= k_0 (delta_k >= 0)
                delta_k = max(delta_k, 0.0)
            # else: k_0 >= 0, delta_k can be negative (no constraint)
            
            k_inf = k_0 + delta_k
            if np.isfinite(C) and np.isfinite(k_inf) and np.isfinite(k_0) and np.isfinite(tau):
                return (float(C), float(k_inf), float(k_0), float(tau)), initial_params
            else:
                return (np.nan, np.nan, np.nan, np.nan), initial_params
        else:
            return (np.nan, np.nan, np.nan, np.nan), initial_params
    except Exception:
        return (np.nan, np.nan, np.nan, np.nan), initial_params

def fit_slope8_depletion(s, logh):
    """
    Fit depletion-mode normalization using quantile regression with L-BFGS-B optimization.
    
    Models log-hazard as: log h(s) = C + (k_0 + Δk)*s - Δk*τ*(1 - e^(-s/τ))
    where k_∞ = k_0 + Δk.
    
    Conditional constraint: When k_0 < 0 (depletion case), k_∞ ≥ k_0 (delta_k ≥ 0) is enforced.
    When k_0 ≥ 0, delta_k can be negative (no depletion constraint).
    
    Uses quantile (check) loss instead of L2 loss for robustness to outliers.
    Uses improved windowed OLS initial guess algorithm for robust parameter initialization.
    
    Parameters
    ----------
    s : array-like
        Time values in weeks since enrollment (NOT centered, s=0 at enrollment).
    logh : array-like
        log(hazard) values aligned with s.
    
    Returns
    -------
    (C, k_inf, k_0, tau) : tuple of floats
        Fitted parameters:
        - C: intercept
        - k_inf (kb): long-run background slope = k_0 + Δk
        - k_0 (ka): slope at enrollment (may be negative or positive)
        - tau: depletion timescale in weeks (must be > 0)
        When k_0 < 0, the constraint k_inf ≥ k_0 ensures the slope b(s) is monotonically increasing.
        When k_0 ≥ 0, no such constraint is applied.
        Returns (np.nan, np.nan, np.nan, np.nan) on failure.
    initial_params : tuple
        (C_init, k_0_init, delta_k_init, tau_init) - initial parameter estimates
    diagnostics : dict
        Dictionary with optimizer diagnostics:
        - success: bool - whether optimizer reported success
        - fun: float - final loss value
        - nfev: int - number of function evaluations
        - nit: int - number of iterations
        - message: str - optimizer message
        - C_valid: bool - whether C parameter is valid (finite)
        - ka_valid: bool - whether ka parameter is valid (finite)
        - kb_valid: bool - whether kb parameter is valid (finite)
        - tau_valid: bool - whether tau parameter is valid (finite and > EPS)
    """
    s = np.asarray(s, dtype=float)
    logh = np.asarray(logh, dtype=float)
    
    # Remove invalid values
    valid_mask = np.isfinite(s) & np.isfinite(logh)
    if valid_mask.sum() < SLOPE6_MIN_DATA_POINTS:
        diagnostics = {
            "success": False,
            "fun": None,
            "nfev": 0,
            "nit": 0,
            "message": "insufficient_data_points",
            "optimizer_status": None,
            "optimizer_warnflag": None,
            "optimizer_grad_norm": None,
            "failure_detail": "insufficient_data_points",
            "C_valid": False,
            "ka_valid": False,
            "kb_valid": False,
            "tau_valid": False,
        }
        return (np.nan, np.nan, np.nan, np.nan), (np.nan, np.nan, np.nan, np.nan), diagnostics
    
    s_valid = s[valid_mask]
    logh_valid = logh[valid_mask]
    
    # Use improved initial guess algorithm (windowed OLS approach)
    C_init, k_0_init, delta_k_init, tau_init = make_slope8_initial_guess(s_valid, logh_valid)
    
    # Bounds for the quantile fit
    # Note: delta_k constraint is conditional: delta_k >= 0 only when k_0 < 0 (depletion case)
    # When k_0 >= 0, delta_k can be negative (no depletion constraint)
    MIN_DELTA_K = -0.1  # Allow negative delta_k when k_0 >= 0
    MAX_DELTA_K = 0.1   # long-run minus initial slope
    MIN_TAU = 1e-3      # Minimum value for tau bound (weeks)
    MAX_TAU = 260.0     # e.g., 5 years; avoids 600-year degeneracy
    
    # Store initial estimates for return (before clipping)
    initial_params = (float(C_init), float(k_0_init), float(delta_k_init), float(tau_init))
    
    # Parameter vector: [C, k_0, Δk, tau]
    p0 = np.array([C_init, k_0_init, delta_k_init, tau_init], dtype=float)
    
    # Bounds for the quantile fit
    # C ~ log(h). Hazards are ~1e-5–1e-3, so C is safely around [-20, -5].
    C_MIN, C_MAX = -25.0, 0.0
    
    # Weekly log-slope is small (~±0.01). Keep a generous but finite box.
    K_MIN, K_MAX = -0.1, 0.1
    
    bounds = [
        (C_MIN, C_MAX),                 # C
        (K_MIN, K_MAX),                 # k_0
        (MIN_DELTA_K, MAX_DELTA_K),     # Δk (can be negative when k_0 >= 0)
        (MIN_TAU, MAX_TAU),             # tau
    ]
    
    # Make sure starting point is inside the box
    p0 = np.clip(p0, [b[0] for b in bounds], [b[1] for b in bounds])
    
    tau_q = SLOPE8_QUANTILE_TAU  # quantile for the check loss
    
    def quantile_loss(p):
        """
        Quantile (check) loss on log h(s):
        
        ρ_τ(u) = τ*u      if u >= 0
               = (τ-1)*u  if u < 0
        
        Here u = logh_valid - predicted.
        
        Conditional constraint: When k_0 < 0 (depletion case), enforce delta_k >= 0 (k_inf >= k_0).
        When k_0 >= 0, delta_k can be negative (no depletion constraint).
        """
        C, k_0, delta_k, tau = p
        
        # Just in case the optimizer wanders slightly outside bounds numerically:
        if not np.isfinite(tau) or tau <= MIN_TAU:
            return 1e9
        
        # Conditional constraint: if k_0 < 0, delta_k must be >= 0 (depletion constraint)
        # If k_0 >= 0, delta_k can be negative (no constraint)
        # Use smooth penalty that increases gradually as constraint is violated
        # Allow small tolerance around delta_k = 0 to handle numerical precision and k_0 = k_inf case
        DELTA_K_TOLERANCE = 1e-6  # Small tolerance for numerical precision
        penalty = 0.0
        if k_0 < 0 and delta_k < -DELTA_K_TOLERANCE:
            # Violation of depletion constraint: add smooth quadratic penalty
            # Penalty increases quadratically with violation magnitude
            # Only penalize if violation is significant (beyond tolerance)
            violation = abs(delta_k + DELTA_K_TOLERANCE)  # Measure violation beyond tolerance
            penalty = 1e4 * violation * violation  # Quadratic penalty, smoother than hard cutoff
        
        k_inf = k_0 + delta_k
        
        # When delta_k is very close to 0, the depletion term becomes negligible
        # Handle this case to avoid numerical issues with tau when delta_k ≈ 0
        if abs(delta_k) < DELTA_K_TOLERANCE:
            # Linear model: log h(s) = C + k_inf * s (depletion term is negligible)
            predicted = C + k_inf * s_valid
            # When delta_k ≈ 0, tau is unidentifiable, so add small regularization
            # to prevent tau from wandering to extreme values
            tau_regularization = 1e-6 * (tau - 52.0)**2  # Encourage tau near typical value
        else:
            # Full depletion model
            predicted = C + k_inf * s_valid - delta_k * tau * (
                1.0 - np.exp(-s_valid / (tau + EPS))
            )
            tau_regularization = 0.0  # No regularization needed when tau is identifiable
        
        resid = logh_valid - predicted  # u in the formula above
        pos = resid >= 0.0
        loss = np.where(pos, tau_q * resid, (tau_q - 1.0) * resid)
        
        # Optional very small ridge to help numerics:
        ridge = 1e-4 * np.sum(resid**2)
        
        # Add penalty for constraint violation (if any) and tau regularization
        total_loss = float(np.sum(loss) + ridge + penalty + tau_regularization)
        
        return total_loss
    
    try:
        # Adjust convergence tolerances based on number of data points
        # With very few points, use looser tolerances to avoid excessive iterations
        n_data = len(s_valid)
        if n_data < 15:
            # Very few data points: use looser tolerances
            ftol = 1e-4
            gtol = 1e-3
        elif n_data < 30:
            # Few data points: moderate tolerances
            ftol = 1e-5
            gtol = 1e-4
        else:
            # Normal case: standard tolerances
            ftol = 1e-6
            gtol = 1e-5
        
        result = minimize(
            quantile_loss,
            p0,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": 5000,  # Increased from 2000 to handle slow convergence cases
                "ftol": ftol,     # Function tolerance (adjusted by data size)
                "gtol": gtol,     # Gradient tolerance (adjusted by data size)
                "maxfun": 15000,  # Maximum function evaluations
            }
        )
        
        # Extract fitted parameters (always extract, even if invalid)
        C, k_0, delta_k, tau = result.x
        
        # Conditional constraint: only enforce delta_k >= 0 when k_0 < 0 (depletion case)
        # When k_0 >= 0, allow delta_k to be negative
        if k_0 < 0:
            # Depletion case: enforce k_inf >= k_0 (delta_k >= 0)
            delta_k = max(delta_k, 0.0)
        # else: k_0 >= 0, delta_k can be negative (no constraint)
        
        tau = min(max(tau, MIN_TAU), MAX_TAU)
        k_inf = k_0 + delta_k
        
        # Check validity of each parameter
        C_valid = np.isfinite(C)
        ka_valid = np.isfinite(k_0)
        kb_valid = np.isfinite(k_inf)
        tau_valid = np.isfinite(tau) and tau > EPS
        
        # Extract message with proper handling of bytes/string and all possible message sources
        def extract_message(msg):
            """Extract full message string, handling bytes and ensuring full content."""
            if msg is None:
                return None
            if isinstance(msg, bytes):
                try:
                    decoded = msg.decode('utf-8', errors='replace')
                    # Check if decoded message is just "ABNORMAL: " - might be incomplete
                    if decoded.strip() == "ABNORMAL:" or decoded.strip().startswith("ABNORMAL:"):
                        # Try to get more info from the raw bytes
                        try:
                            # Sometimes the message might have null bytes or other encoding issues
                            full_bytes = bytes(msg)
                            # Look for printable characters after "ABNORMAL:"
                            if b'ABNORMAL:' in full_bytes:
                                idx = full_bytes.index(b'ABNORMAL:') + len(b'ABNORMAL:')
                                remainder = full_bytes[idx:]
                                if remainder:
                                    remainder_str = remainder.decode('utf-8', errors='replace').strip()
                                    if remainder_str:
                                        decoded = decoded + " " + remainder_str
                        except Exception:
                            pass
                    return decoded
                except Exception:
                    return str(msg)
            msg_str = str(msg)
            # Check if message appears truncated
            if msg_str.strip() == "ABNORMAL:" or (msg_str.strip().startswith("ABNORMAL:") and len(msg_str.strip()) <= 10):
                # Message might be incomplete - try to get more from result object
                pass
            return msg_str
        
        # Get full message string - check multiple possible sources
        full_message = None
        if hasattr(result, 'message'):
            full_message = extract_message(result.message)
        
        # Also check for additional message information in other attributes
        # L-BFGS-B sometimes stores additional info in different places
        additional_info = []
        if hasattr(result, 'task'):
            task_msg = str(result.task) if result.task else None
            if task_msg and task_msg != full_message:
                additional_info.append(f"task={task_msg}")
        
        # Check if message is incomplete and try to reconstruct
        if full_message and (full_message.strip() == "ABNORMAL:" or full_message.strip().startswith("ABNORMAL:")):
            # Message appears incomplete - try to get more context
            if additional_info:
                full_message = full_message + " " + " ".join(additional_info)
        
        # Status code interpretation for L-BFGS-B
        status_code = None
        status_meaning = None
        if hasattr(result, 'status'):
            status_code = int(result.status)
            # L-BFGS-B status codes:
            status_meanings = {
                0: "success",
                1: "too_many_function_evaluations",
                2: "too_many_iterations", 
                3: "lower_bound_greater_than_upper_bound",
                4: "line_search_failed",
                5: "abnormal_termination",
                6: "rounding_errors_prevent_progress",
                7: "user_callback_requested_stop",
            }
            status_meaning = status_meanings.get(status_code, f"unknown_status_{status_code}")
        
        # Build diagnostics dict with comprehensive optimizer information
        diagnostics = {
            "success": bool(result.success),
            "fun": float(result.fun) if np.isfinite(result.fun) else None,
            "nfev": int(result.nfev) if hasattr(result, 'nfev') else None,
            "nit": int(result.nit) if hasattr(result, 'nit') else None,
            "message": full_message,
            "C_valid": C_valid,
            "ka_valid": ka_valid,
            "kb_valid": kb_valid,
            "tau_valid": tau_valid,
        }
        
        # Add additional optimizer details if available
        if status_code is not None:
            diagnostics["optimizer_status"] = status_code
        if status_meaning is not None:
            diagnostics["optimizer_status_meaning"] = status_meaning
        if hasattr(result, 'warnflag'):
            diagnostics["optimizer_warnflag"] = int(result.warnflag)
        if hasattr(result, 'allvecs'):
            diagnostics["optimizer_allvecs_count"] = len(result.allvecs) if result.allvecs else 0
        if hasattr(result, 'grad'):
            grad_norm = np.linalg.norm(result.grad) if result.grad is not None and np.isfinite(result.grad).any() else None
            diagnostics["optimizer_grad_norm"] = float(grad_norm) if grad_norm is not None else None
        
        # Build detailed message explaining what went wrong if optimizer didn't succeed
        if not result.success:
            detail_parts = []
            detail_parts.append(f"optimizer_success=False")
            if status_code is not None:
                detail_parts.append(f"status={status_code}({status_meaning})")
            if full_message:
                # Include full message, escaping quotes for CSV
                msg_escaped = full_message.replace('"', '""').replace('\n', ' ').replace('\r', ' ')
                detail_parts.append(f"message=\"{msg_escaped}\"")
            if not C_valid:
                detail_parts.append(f"C={C:.6e}(invalid)")
            if not ka_valid:
                detail_parts.append(f"ka={k_0:.6e}(invalid)")
            if not kb_valid:
                detail_parts.append(f"kb={k_inf:.6e}(invalid)")
            if not tau_valid:
                detail_parts.append(f"tau={tau:.6e}(invalid)")
            # Add parameter values for debugging abnormal terminations
            if status_code == 5:  # abnormal termination
                detail_parts.append(f"final_params:C={C:.6e},ka={k_0:.6e},kb={k_inf:.6e},tau={tau:.6e}")
                detail_parts.append(f"final_loss={result.fun:.6e}" if np.isfinite(result.fun) else "final_loss=invalid")
                if hasattr(result, 'nfev'):
                    detail_parts.append(f"nfev={result.nfev}")
                if hasattr(result, 'nit'):
                    detail_parts.append(f"nit={result.nit}")
                
                # Check for common patterns that cause abnormal termination
                pattern_parts = []
                # Check if tau is at or near lower bound (MIN_TAU = 1e-3 weeks)
                tau_at_lower_bound = abs(tau - MIN_TAU) < MIN_TAU * 10 or tau < MIN_TAU * 2
                if tau_at_lower_bound:
                    pattern_parts.append(f"tau_at_lower_bound(tau={tau:.6e},MIN_TAU={MIN_TAU})")
                
                # Check if tau is at or near upper bound (MAX_TAU = 260 weeks)
                tau_at_upper_bound = abs(tau - MAX_TAU) < 1.0 or tau > MAX_TAU * 0.99
                if tau_at_upper_bound:
                    pattern_parts.append(f"tau_at_upper_bound(tau={tau:.6e},MAX_TAU={MAX_TAU})")
                
                # Check if delta_k is very small (model collapsing to linear)
                delta_k_small = abs(delta_k) < 1e-5
                if delta_k_small:
                    pattern_parts.append(f"delta_k_very_small(delta_k={delta_k:.6e},ka≈kb)")
                
                # Check if delta_k is at upper bound
                delta_k_at_upper = abs(delta_k - MAX_DELTA_K) < 1e-5
                if delta_k_at_upper:
                    pattern_parts.append(f"delta_k_at_upper_bound(delta_k={delta_k:.6e},MAX_DELTA_K={MAX_DELTA_K})")
                
                # Check if we have very few data points
                if len(s_valid) < 10:
                    pattern_parts.append(f"few_data_points(n={len(s_valid)})")
                
                # Check if gradient norm is very large (numerical issues)
                if hasattr(result, 'grad') and result.grad is not None:
                    grad_norm = np.linalg.norm(result.grad)
                    if np.isfinite(grad_norm) and grad_norm > 1e6:
                        pattern_parts.append(f"large_gradient_norm({grad_norm:.2e})")
                
                if pattern_parts:
                    detail_parts.append("patterns:" + ",".join(pattern_parts))
            
            diagnostics["failure_detail"] = "; ".join(detail_parts)
        else:
            diagnostics["failure_detail"] = None
        
        # Return fitted parameters (even if invalid) along with diagnostics
        if result.success and C_valid and ka_valid and kb_valid and tau_valid:
            return (float(C), float(k_inf), float(k_0), float(tau)), initial_params, diagnostics
        else:
            # Return invalid parameters (as actual values, not NaN) so they can be logged
            return (float(C), float(k_inf), float(k_0), float(tau)), initial_params, diagnostics
    
    except Exception as e:
        import warnings
        warnings.warn(f"fit_slope8_depletion (quantile) failed: {str(e)}", RuntimeWarning)
        diagnostics = {
            "success": False,
            "fun": None,
            "nfev": None,
            "nit": None,
            "message": str(e),
            "optimizer_status": None,
            "optimizer_warnflag": None,
            "optimizer_grad_norm": None,
            "failure_detail": f"exception: {str(e)}",
            "C_valid": False,
            "ka_valid": False,
            "kb_valid": False,
            "tau_valid": False,
        }
        return (np.nan, np.nan, np.nan, np.nan), initial_params, diagnostics

def compute_slope6_normalization(df, baseline_window, enrollment_date_str, dual_print_fn=None, force_linear_mode=False):
    """
    Compute Slope8 normalization parameters for each cohort independently.
    
    For each cohort c (including dose 0 and YearOfBirth=-2 for all-ages):
    - Uses Slope8 quantile regression depletion-mode normalization as primary method
    - Fit window: enrollment_date to SLOPE_FIT_END_ISO
      - For highest dose: fit uses data from s >= SLOPE_FIT_DELAY_WEEKS (default 15 weeks)
      - For other doses: fit uses all data from enrollment
    - Application: normalization applied from s=0 (enrollment) for all cohorts
    - Fit depletion curve: log h(s) = C + k_∞*s + (k_0 - k_∞)*τ*(1 - e^(-s/τ))
    - Normalization: h_norm = h * exp(-kb*s - (ka - kb)*tau*(1 - exp(-s/tau)))  [C term excluded so adjustment is 1 at s=0]
    - Falls back to linear mode if Slope8 fit fails or insufficient data
    - Tracks abnormal fits via optimizer diagnostics (status=5 or not success)
    - Returns dict with mode, parameters, and abnormal_fit flag
    
    This normalizes each cohort independently using Slope8 quantile regression,
    which provides robust handling of depletion-driven curvature.
    
    Args:
        df: DataFrame for one enrollment sheet with columns YearOfBirth, Dose, DateDied, MR, etc.
        baseline_window: Tuple (start_iso_week, end_iso_week) - kept for compatibility, not used for Slope8
        enrollment_date_str: Enrollment date string (e.g., "2021_24") for fit window start
        dual_print_fn: Optional logging function
        force_linear_mode: If True, skip slope8 attempts and use linear fits only (for MC mode)
        
    Returns:
        Dict mapping (YearOfBirth, Dose) -> params dict with keys:
        {
            "mode": "slope8", "linear", or "none",
            "C": intercept (slope8 mode),
            "ka": k_0 starting slope (slope8 mode),
            "kb": k_∞ final slope (slope8 mode),
            "tau": depletion timescale (slope8 mode),
            "b_original": original b_lin value from linear fit (slope8 mode),
            "abnormal_fit": bool - True if optimizer reported abnormal termination or failure,
            "a": intercept (linear fallback mode),
            "b": linear slope (linear fallback mode),
            "t_mean": time centering constant (linear fallback mode) or 0.0 (slope8 mode),
            "c": quadratic coefficient (always 0.0),
            "tau": quantile level (linear fallback mode)
        }
        For cohorts with insufficient data: dict with mode="linear", abnormal_fit=False, all params 0.0
    """
    def _print(msg):
        if dual_print_fn:
            dual_print_fn(msg)
    
    normalization_params = {}
    
    # Compute hazards
    df = df.copy()
    df["hazard"] = hazard_from_mr(df["MR"])
    
    # Create all-ages cohort (YearOfBirth=-2) by aggregating across regular YearOfBirth values
    # This is done before processing so it's treated like any other cohort
    # NOTE: If KCOR_CMR.py already outputs YearOfBirth=-2, skip creation to avoid duplicates
    if -2 not in df["YearOfBirth"].values:
        df_sorted = df.sort_values("DateDied")
        # Exclude any existing aggregate rows from aggregation (shouldn't be any, but be safe)
        df_for_agg = df_sorted[df_sorted["YearOfBirth"] > 0].copy()
        if not df_for_agg.empty:
            all_ages_agg = df_for_agg.groupby(["Dose", "DateDied"]).agg({
                "ISOweekDied": "first",
                "Alive": "sum",
                "Dead": "sum",
                "PT": "sum"
            }).reset_index()
            all_ages_agg["MR"] = np.where(all_ages_agg["PT"] > 0,
                                          all_ages_agg["Dead"] / all_ages_agg["PT"],
                                          np.nan)
            all_ages_agg["hazard"] = hazard_from_mr(all_ages_agg["MR"])
            all_ages_agg = all_ages_agg.sort_values(["Dose", "DateDied"])
            all_ages_agg["t"] = all_ages_agg.groupby("Dose").cumcount().astype(float)
            all_ages_agg["YearOfBirth"] = -2  # Mark as all-ages cohort
            
            # Append all-ages cohort to main dataframe (iso_label will be added for all rows below)
            df = pd.concat([df, all_ages_agg[["YearOfBirth", "Dose", "DateDied", "MR", "hazard", "t", "ISOweekDied", "Alive", "Dead", "PT"]]], ignore_index=True)
    
    # Annotate ISO week labels
    iso_parts = df["DateDied"].dt.isocalendar()
    df["iso_label"] = iso_parts.year.astype(str) + "-" + iso_parts.week.astype(str).str.zfill(2)
    
    # Get fit window weeks (for regression)
    fit_weeks = _iso_week_list_slope6(*baseline_window)
    
    # Determine application window: enrollment_date to 2024-16
    # Parse enrollment date to get start of application window
    enrollment_dt = _parse_enrollment_date(enrollment_date_str)
    application_end_dt = _iso_to_date_slope6(SLOPE6_APPLICATION_END_ISO)
    
    # Determine highest dose for this enrollment date (for slope8 delayed fit)
    sheet_name = df['sheet_name'].iloc[0] if 'sheet_name' in df.columns and len(df) > 0 else enrollment_date_str
    dose_pairs = get_dose_pairs(sheet_name)
    max_dose = max(max(pair) for pair in dose_pairs) if dose_pairs else 0
    
    # Determine all expected cohorts: all YearOfBirth values × all doses that appear in dose_pairs
    # This ensures we log all cohorts, even if they have no data
    all_doses = set()
    for pair in dose_pairs:
        all_doses.add(pair[0])
        all_doses.add(pair[1])
    all_yobs = set(df["YearOfBirth"].unique()) if len(df) > 0 else set()
    # Also include -2 (all-ages) if it's not already there
    if len(df) > 0:
        all_yobs.add(-2)
    
    # Track which cohorts we've processed
    processed_cohorts = set()
    
    # Process each cohort independently
    for (yob, dose), g in df.groupby(["YearOfBirth", "Dose"], sort=False):
        processed_cohorts.add((yob, dose))
        # Sort by DateDied to ensure t values are in order
        g_sorted = g.sort_values("DateDied").reset_index(drop=True)
        
        # Extract cohort hazards and time indices by ISO week
        # Group by ISO week and get both hazard and t (time since enrollment)
        cohort_data = g_sorted.groupby("iso_label").agg({
            "hazard": "mean",
            "t": "first",  # Use first t value for each ISO week
            "DateDied": "first"  # Need date for application window filtering
        }).to_dict(orient="index")
        
        # Build application window time values (for determining t_mean)
        application_t_values = []
        for week, week_data in cohort_data.items():
            date_died = week_data.get("DateDied")
            if date_died is not None and enrollment_dt <= date_died <= application_end_dt:
                t_actual = week_data.get("t")
                if t_actual is not None and pd.notna(t_actual):
                    application_t_values.append(float(t_actual))
        
        # Compute t_mean from application window
        if len(application_t_values) == 0:
            # Fallback: use all available t values
            application_t_values = [float(week_data.get("t")) for week_data in cohort_data.values() 
                                   if week_data.get("t") is not None and pd.notna(week_data.get("t"))]
        
        if len(application_t_values) == 0:
            sheet_name = df['sheet_name'].iloc[0] if 'sheet_name' in df.columns and len(df) > 0 else 'unknown'
            _print(f"SLOPE6_FIT,EnrollmentDate={sheet_name},YoB={int(yob)},Dose={int(dose)},status=no_application_window_data")
            normalization_params[(yob, dose)] = {
                "mode": "none",
                "a": 0.0,
                "b": 0.0,
                "c": 0.0,
                "t_mean": 0.0,
                "tau": None  # tau only valid for slope8 mode
            }
            continue
        
        t_mean = np.mean(application_t_values)
        
        # Determine fit window: enrollment_date + skip weeks to SLOPE_FIT_END_ISO
        # Skip weeks: DYNAMIC_HVE_SKIP_WEEKS (2 weeks) for all doses, plus SLOPE_FIT_DELAY_WEEKS (15 weeks) for highest dose
        slope8_end_dt = _iso_to_date_slope6(SLOPE_FIT_END_ISO)
        is_highest_dose = (dose == max_dose)
        fit_start_weeks = DYNAMIC_HVE_SKIP_WEEKS + (SLOPE_FIT_DELAY_WEEKS if is_highest_dose else 0)
        
        # Build log h_c(t) for t in fit_window, using actual t values (time since enrollment)
        # Fit window: enrollment_date + fit_start_weeks to SLOPE_FIT_END_ISO
        log_h_values = []
        h_values = []  # Store raw hazard values for debugging
        t_values = []
        iso_weeks_used = []  # Track ISO weeks actually used in fit
        
        for week, week_data in cohort_data.items():
            date_died = week_data.get("DateDied")
            if date_died is not None and enrollment_dt <= date_died <= slope8_end_dt:
                hc = week_data.get("hazard")
                t_actual = week_data.get("t")
                
                # Calculate weeks since enrollment
                weeks_since_enrollment = (date_died - enrollment_dt).days / 7.0
                
                # Only include data from fit_start_weeks onwards
                if weeks_since_enrollment >= fit_start_weeks:
                    # Must be valid and positive
                    if hc is not None and t_actual is not None and hc > EPS and pd.notna(t_actual):
                        try:
                            log_h_val = np.log(hc)
                            if np.isfinite(log_h_val) and np.isfinite(t_actual):
                                log_h_values.append(log_h_val)
                                h_values.append(float(hc))  # Store raw hazard for debugging
                                t_values.append(float(t_actual))  # Actual time since enrollment
                                iso_weeks_used.append(week)  # Track which ISO week was used
                        except Exception:
                            continue
        
        # For linear fit, compute t_mean from fit window (not application window)
        # This ensures time-centering is based on the actual fit window
        if len(t_values) > 0:
            t_mean_fit_window = np.mean(t_values)
        else:
            t_mean_fit_window = t_mean  # Fallback to application window mean
        
        # Initialize slope8_attempted before any try blocks that might fail
        slope8_attempted = False
        
        # Fit linear median regression first
        sheet_name = df['sheet_name'].iloc[0] if 'sheet_name' in df.columns and len(df) > 0 else 'unknown'
        if len(log_h_values) >= SLOPE6_MIN_DATA_POINTS:
            try:
                # Use time-centered approach: t_c = t - t_mean_fit_window
                t_c_fit = np.array(t_values) - t_mean_fit_window
                a_lin, b_lin, _ = fit_linear_median(t_c_fit, np.array(log_h_values), tau=SLOPE6_QUANTILE_TAU)
                
                # Use t_mean from fit window for normalization
                t_mean = t_mean_fit_window
                predicted_lin = a_lin + b_lin * t_c_fit
                residuals_lin = np.array(log_h_values) - predicted_lin
                rms_error_lin = np.sqrt(np.mean(residuals_lin**2))
                # Mean Absolute Deviation (MAD) - independent of quantile tau
                mad_error_lin = np.mean(np.abs(residuals_lin))
                # Median Absolute Error (MedAE) - robust to outliers
                medae_lin = np.median(np.abs(residuals_lin))
                # Median Absolute Deviation of target variable (MAD(y))
                logh_median_lin = np.median(log_h_values)
                mad_y_lin = np.median(np.abs(log_h_values - logh_median_lin))
                # Relative Median Absolute Error (rMedAE) = MedAE / MAD(y)
                rmedae_lin = medae_lin / mad_y_lin if mad_y_lin > EPS else None
                # Classify fit quality based on rMedAE
                if rmedae_lin is not None and np.isfinite(rmedae_lin):
                    if rmedae_lin <= 0.1:
                        fit_quality_lin = "excellent"
                    elif rmedae_lin <= 0.3:
                        fit_quality_lin = "very_good"
                    elif rmedae_lin <= 0.5:
                        fit_quality_lin = "good"
                    else:
                        fit_quality_lin = "poor"
                else:
                    fit_quality_lin = None

                # Always log linear fit (first of three methods)
                try:
                    log_slope7_fit_debug({
                        "enrollment_date": sheet_name,
                        "mode": "linear",
                        "YearOfBirth": int(yob),
                        "Dose": int(dose),
                        "n_points": len(log_h_values),
                        "b_original": float(b_lin),
                        "C": float(a_lin),
                        "ka": None,
                        "kb": None,
                        "tau": None,
                        "rms_error": float(rms_error_lin),
                        "mad_error": float(mad_error_lin) if np.isfinite(mad_error_lin) else None,
                        "medae": float(medae_lin) if np.isfinite(medae_lin) else None,
                        "rmedae": float(rmedae_lin) if rmedae_lin is not None and np.isfinite(rmedae_lin) else None,
                        "fit_quality": fit_quality_lin,
                        "note": f"linear_fit_t_mean={t_mean:.6f},skip_weeks={fit_start_weeks}",
                        "error": None,
                        "s_values": t_values,
                        "logh_values": log_h_values,
                        "h_values": h_values,  # Include raw hazard values for debugging
                        "iso_weeks_used": iso_weeks_used,  # Track ISO weeks actually used
                    })
                except Exception:
                    pass
            except Exception as e:
                # Log linear fit failure
                try:
                    log_slope7_fit_debug({
                        "enrollment_date": sheet_name,
                        "mode": "linear",
                        "YearOfBirth": int(yob),
                        "Dose": int(dose),
                        "n_points": len(log_h_values),
                        "error": str(e),
                        "note": "linear_fit_failed",
                        "s_values": t_values,
                        "logh_values": log_h_values,
                        "h_values": h_values,
                        "iso_weeks_used": iso_weeks_used,
                    })
                except Exception:
                    pass
                a_lin = None
                b_lin = None
                rms_error_lin = None
                mad_error_lin = None
                medae_lin = None
                rmedae_lin = None
                fit_quality_lin = None
        else:
            # Insufficient data for linear fit - log this case
            _print(f"SLOPE6_FIT,EnrollmentDate={sheet_name},YoB={int(yob)},Dose={int(dose)},status=insufficient_data,points={len(log_h_values)}")
            try:
                log_slope7_fit_debug({
                    "enrollment_date": sheet_name,
                    "mode": "linear",
                    "YearOfBirth": int(yob),
                    "Dose": int(dose),
                    "n_points": len(log_h_values),
                    "error": None,
                    "note": f"insufficient_data_for_fit (need {SLOPE6_MIN_DATA_POINTS}, have {len(log_h_values)})",
                    "s_values": t_values if len(t_values) > 0 else None,
                    "logh_values": log_h_values if len(log_h_values) > 0 else None,
                    "h_values": h_values if len(h_values) > 0 else None,
                    "iso_weeks_used": iso_weeks_used if len(iso_weeks_used) > 0 else None,
                })
            except Exception:
                pass
            normalization_params[(yob, dose)] = {
                "mode": "none",
                "a": 0.0,
                "b": 0.0,
                "c": 0.0,
                "t_mean": t_mean,
                "tau": None  # tau only valid for slope8 mode
            }
            # Also log that slope8 wasn't attempted
            try:
                log_slope7_fit_debug({
                    "enrollment_date": sheet_name,
                    "mode": "slope8",
                    "YearOfBirth": int(yob),
                    "Dose": int(dose),
                    "n_points": len(log_h_values),
                    "error": None,
                    "note": f"slope8_not_attempted_insufficient_data (need {SLOPE6_MIN_DATA_POINTS}, have {len(log_h_values)})",
                    "optimizer_success": False,
                    "param_C_valid": False,
                    "param_ka_valid": False,
                    "param_kb_valid": False,
                    "param_tau_valid": False,
                })
            except Exception:
                pass
            continue
        
        # Need at least SLOPE6_MIN_DATA_POINTS points for quantile regression fit
        # (This check is now redundant since we already checked above, but keeping for clarity)
        if len(log_h_values) < SLOPE6_MIN_DATA_POINTS:
            # This should not happen since we already handled this case above, but just in case:
            continue
        
        # --- Slope8 quantile regression fit ---
        # Only attempt slope8 for cohorts born before SLOPE8_MAX_YOB (1940)
        # Cohorts >= 1940 and all-ages cohort (YOB=-2) will use linear fit (already computed above)
        # In MC mode (force_linear_mode=True), always use linear fits
        use_slope8 = (yob < SLOPE8_MAX_YOB and not is_special_aggregate_yob(yob)) and not force_linear_mode
        
        if use_slope8:
            # Build slope8 deployment window: enrollment_date to SLOPE_FIT_END_ISO
            # Skip weeks: DYNAMIC_HVE_SKIP_WEEKS (2 weeks) for all doses, plus SLOPE_FIT_DELAY_WEEKS (15 weeks) for highest dose
            # Fit region = adjustment region (same window for both fitting and applying normalization)
            # Note: slope8_end_dt, is_highest_dose, and fit_start_weeks are already defined above
            
            # Build full deployment window data (s=0 at enrollment_date for all doses)
            # This will be used for logging predictions
            s_values_slope8_full = []
            log_h_slope8_values_full = []
            h_slope8_values_full = []
            iso_weeks_slope8_full = []
            
            # Build fit window data (with skip weeks applied)
            s_values_slope8_fit = []
            log_h_slope8_values_fit = []
            
            # Build s_values: s=0 corresponds to enrollment_date
            for week, week_data in cohort_data.items():
                    date_died = week_data.get("DateDied")
                    if date_died is not None and enrollment_dt <= date_died <= slope8_end_dt:
                        hc = week_data.get("hazard")
                        if hc is not None and hc > EPS:
                            try:
                                log_h_val = np.log(hc)
                                if np.isfinite(log_h_val):
                                    # Calculate s as weeks since enrollment_date
                                    weeks_since_enrollment = (date_died - enrollment_dt).days / 7.0
                                    
                                    # Always add to full dataset (for logging)
                                    s_values_slope8_full.append(weeks_since_enrollment)
                                    log_h_slope8_values_full.append(log_h_val)
                                    h_slope8_values_full.append(float(hc))
                                    iso_weeks_slope8_full.append(week)
                                    
                                    # Only add to fit dataset if weeks_since_enrollment >= fit_start_weeks
                                    # This skips DYNAMIC_HVE_SKIP_WEEKS for all doses, plus SLOPE_FIT_DELAY_WEEKS for highest dose
                                    if weeks_since_enrollment >= fit_start_weeks:
                                        s_values_slope8_fit.append(weeks_since_enrollment)
                                        log_h_slope8_values_fit.append(log_h_val)
                            except Exception:
                                continue
        else:
            # For cohorts >= 1940, skip slope8 and use linear fit
            s_values_slope8_fit = []
            log_h_slope8_values_fit = []
            s_values_slope8_full = []
            log_h_slope8_values_full = []
            h_slope8_values_full = []
            iso_weeks_slope8_full = []
        
        # Fit slope8 using only the fit window data (only for cohorts < 1940)
        # Store results for later use in normalization
        # ALWAYS use slope8 parameters if fit was attempted, even if unreliable
        # Note: slope8_attempted was initialized earlier, but reset here for clarity
        slope8_attempted = False
        abnormal_fit_flag = False
        C_slope8_norm = None
        kb_slope8_norm = None
        ka_slope8_norm = None
        tau_slope8_norm = None
        rms_error_slope8_norm = None
        mad_error_slope8_norm = None
        medae_slope8_norm = None
        rmedae_slope8_norm = None
        fit_quality_slope8_norm = None
        mode_str = None
        note_str = None
        
        if use_slope8 and len(s_values_slope8_fit) >= SLOPE6_MIN_DATA_POINTS:
            try:
                (C_slope8, kb_slope8, ka_slope8, tau_slope8), (C_init_slope8, ka_init_slope8, delta_k_init_slope8, tau_init_slope8), diagnostics_slope8 = fit_slope8_depletion(
                    np.array(s_values_slope8_fit), np.array(log_h_slope8_values_fit)
                )
                slope8_attempted = True
                
                # Always try to compute RMS error and MAD, even if parameters are invalid
                # This helps diagnose how bad the fit actually is
                rms_error_slope8 = None
                mad_error_slope8 = None
                try:
                    # Try to compute prediction even if some parameters are invalid
                    # Use np.nan_to_num to handle invalid values gracefully
                    C_safe = np.nan_to_num(C_slope8, nan=0.0, posinf=0.0, neginf=0.0)
                    kb_safe = np.nan_to_num(kb_slope8, nan=0.0, posinf=0.0, neginf=0.0)
                    ka_safe = np.nan_to_num(ka_slope8, nan=0.0, posinf=0.0, neginf=0.0)
                    tau_safe = np.nan_to_num(tau_slope8, nan=1.0, posinf=1.0, neginf=1.0)
                    tau_safe = max(tau_safe, EPS)  # Ensure tau > 0 for exp calculation
                    
                    predicted_slope8_fit = C_safe + kb_safe * np.array(s_values_slope8_fit) + (ka_safe - kb_safe) * tau_safe * (1.0 - np.exp(-np.array(s_values_slope8_fit) / (tau_safe + EPS)))
                    residuals_slope8_fit = np.array(log_h_slope8_values_fit) - predicted_slope8_fit
                    rms_error_slope8 = np.sqrt(np.mean(residuals_slope8_fit**2))
                    # Mean Absolute Deviation (MAD) - independent of quantile tau
                    mad_error_slope8 = np.mean(np.abs(residuals_slope8_fit))
                    # Median Absolute Error (MedAE) - robust to outliers
                    medae_slope8 = np.median(np.abs(residuals_slope8_fit))
                    # Median Absolute Deviation of target variable (MAD(y))
                    logh_median = np.median(log_h_slope8_values_fit)
                    mad_y_slope8 = np.median(np.abs(log_h_slope8_values_fit - logh_median))
                    # Relative Median Absolute Error (rMedAE) = MedAE / MAD(y)
                    rmedae_slope8 = medae_slope8 / mad_y_slope8 if mad_y_slope8 > EPS else None
                    # Classify fit quality based on rMedAE
                    if rmedae_slope8 is not None and np.isfinite(rmedae_slope8):
                        if rmedae_slope8 <= 0.1:
                            fit_quality_slope8 = "excellent"
                        elif rmedae_slope8 <= 0.3:
                            fit_quality_slope8 = "very_good"
                        elif rmedae_slope8 <= 0.5:
                            fit_quality_slope8 = "good"
                        else:
                            fit_quality_slope8 = "poor"
                    else:
                        fit_quality_slope8 = None
                    
                    # If RMS error is not finite, set to None
                    if not np.isfinite(rms_error_slope8):
                        rms_error_slope8 = None
                    # If MAD error is not finite, set to None
                    if not np.isfinite(mad_error_slope8):
                        mad_error_slope8 = None
                    # If MedAE is not finite, set to None
                    if not np.isfinite(medae_slope8):
                        medae_slope8 = None
                    # If rMedAE is not finite, set to None
                    if rmedae_slope8 is not None and not np.isfinite(rmedae_slope8):
                        rmedae_slope8 = None
                except Exception:
                    # If prediction fails completely, leave RMS error as None
                    pass
                
                # ALWAYS use slope8 parameters, even if invalid or abnormal
                # Replace NaN/inf values with safe defaults for normalization
                C_slope8_norm = C_slope8 if np.isfinite(C_slope8) else 0.0
                kb_slope8_norm = kb_slope8 if np.isfinite(kb_slope8) else 0.0
                ka_slope8_norm = ka_slope8 if np.isfinite(ka_slope8) else 0.0
                tau_slope8_norm = tau_slope8 if (np.isfinite(tau_slope8) and tau_slope8 > EPS) else 1.0
                rms_error_slope8_norm = rms_error_slope8
                mad_error_slope8_norm = mad_error_slope8
                medae_slope8_norm = medae_slope8
                rmedae_slope8_norm = rmedae_slope8
                fit_quality_slope8_norm = fit_quality_slope8
                
                # Determine if fit was abnormal/unreliable:
                # - Optimizer not successful
                # - Abnormal termination (status=5)
                # - Invalid parameters
                abnormal_fit_flag = (
                    not diagnostics_slope8.get("success", False) or
                    diagnostics_slope8.get("optimizer_status") == 5 or
                    not (diagnostics_slope8["C_valid"] and diagnostics_slope8["ka_valid"] and 
                         diagnostics_slope8["kb_valid"] and diagnostics_slope8["tau_valid"])
                )
                
                # Build note describing issues if any
                if abnormal_fit_flag:
                    note_parts = []
                    if not diagnostics_slope8.get("success", False):
                        note_parts.append("optimizer_not_successful")
                    if diagnostics_slope8.get("optimizer_status") == 5:
                        note_parts.append("abnormal_termination")
                    failed_params = []
                    if not diagnostics_slope8["C_valid"]:
                        failed_params.append("C")
                    if not diagnostics_slope8["ka_valid"]:
                        failed_params.append("ka")
                    if not diagnostics_slope8["kb_valid"]:
                        failed_params.append("kb")
                    if not diagnostics_slope8["tau_valid"]:
                        failed_params.append("tau")
                    if failed_params:
                        note_parts.append(f"invalid_params:{','.join(failed_params)}")
                    note_str = "; ".join(note_parts) if note_parts else "unreliable_fit"
                
                mode_str = "slope8"
                
                # Log with full deployment window data (s=0 onwards for all doses)
                # Always log fitted parameters (even if invalid) and diagnostics
                log_slope7_fit_debug({
                    "enrollment_date": sheet_name,
                    "mode": mode_str,
                    "YearOfBirth": int(yob),
                    "Dose": int(dose),
                    "n_points": len(s_values_slope8_fit),  # Number of points used in fit
                    "s_values": list(map(float, s_values_slope8_full)),  # Full range for logging
                    "logh_values": list(map(float, log_h_slope8_values_full)),  # Full range for logging
                    "h_values": h_slope8_values_full,  # Full range for logging
                    "iso_weeks_used": iso_weeks_slope8_full,  # Full range for logging
                    "C": float(C_slope8) if np.isfinite(C_slope8) else None,
                    "ka": float(ka_slope8) if np.isfinite(ka_slope8) else None,
                    "kb": float(kb_slope8) if np.isfinite(kb_slope8) else None,
                    "tau": float(tau_slope8) if np.isfinite(tau_slope8) else None,
                    **format_initial_params(C_init_slope8, ka_init_slope8, delta_k_init_slope8, tau_init_slope8),
                    "b_original": float(b_lin),
                    "rms_error": float(rms_error_slope8) if rms_error_slope8 is not None else None,
                    "mad_error": float(mad_error_slope8) if mad_error_slope8 is not None else None,
                    "medae": float(medae_slope8) if medae_slope8 is not None else None,
                    "rmedae": float(rmedae_slope8) if rmedae_slope8 is not None else None,
                    "fit_quality": fit_quality_slope8,
                    "note": note_str,
                    "optimizer_success": diagnostics_slope8["success"],
                    "optimizer_fun": diagnostics_slope8["fun"],
                    "optimizer_nfev": diagnostics_slope8["nfev"],
                    "optimizer_nit": diagnostics_slope8["nit"],
                    "optimizer_message": diagnostics_slope8["message"],
                    "optimizer_status": diagnostics_slope8.get("optimizer_status"),
                    "optimizer_status_meaning": diagnostics_slope8.get("optimizer_status_meaning"),
                    "optimizer_warnflag": diagnostics_slope8.get("optimizer_warnflag"),
                    "optimizer_grad_norm": diagnostics_slope8.get("optimizer_grad_norm"),
                    "failure_detail": diagnostics_slope8.get("failure_detail"),
                    "param_C_valid": diagnostics_slope8["C_valid"],
                    "param_ka_valid": diagnostics_slope8["ka_valid"],
                    "param_kb_valid": diagnostics_slope8["kb_valid"],
                    "param_tau_valid": diagnostics_slope8["tau_valid"],
                })
            except Exception as e:
                # Even on exception, use slope8 with default parameters (mark as abnormal)
                slope8_attempted = True
                # Use safe default parameters (no normalization effect, but still slope8 mode)
                C_slope8_norm = 0.0
                kb_slope8_norm = 0.0
                ka_slope8_norm = 0.0
                tau_slope8_norm = 1.0
                rms_error_slope8_norm = None
                mad_error_slope8_norm = None
                medae_slope8_norm = None
                rmedae_slope8_norm = None
                fit_quality_slope8_norm = None
                abnormal_fit_flag = True
                mode_str = "slope8_exception"
                note_str = f"exception during slope8 fit: {str(e)}"
                
                # Log exception case
                log_slope7_fit_debug({
                    "enrollment_date": sheet_name,
                    "mode": "slope8_exception",
                    "YearOfBirth": int(yob),
                    "Dose": int(dose),
                    "n_points": len(s_values_slope8_fit),
                    "s_values": list(map(float, s_values_slope8_full)),
                    "logh_values": list(map(float, log_h_slope8_values_full)),
                    "h_values": h_slope8_values_full,
                    "iso_weeks_used": iso_weeks_slope8_full,
                    "error": str(e),
                    "b_original": float(b_lin),
                    "note": note_str,
                    "optimizer_success": False,
                    "optimizer_fun": None,
                    "optimizer_nfev": None,
                    "optimizer_nit": None,
                    "optimizer_message": str(e),
                    "param_C_valid": False,
                    "param_ka_valid": False,
                    "param_kb_valid": False,
                    "param_tau_valid": False,
                })
        
        # Determine which mode to use based on YOB threshold
        if use_slope8 and slope8_attempted and C_slope8_norm is not None:
            # Use slope8 for cohorts < 1940
            params = {
                "mode": "slope8",
                "C": C_slope8_norm,
                "ka": ka_slope8_norm,  # k_0 starting slope
                "kb": kb_slope8_norm,  # k_∞ final slope
                "tau": tau_slope8_norm,
                "b_original": b_lin,
                "abnormal_fit": abnormal_fit_flag,
                "t_mean": 0.0,  # No centering for slope8
                "a": 0.0,  # Not used in slope8
                "b": 0.0,  # Not used in slope8 (use b_original instead)
                "c": 0.0,  # Not used in slope8
            }
            normalization_params[(yob, dose)] = params
            abnormal_str = " (abnormal/unreliable)" if abnormal_fit_flag else ""
            note_str_display = f", note={note_str}" if note_str else ""
            rms_error_str = f"{rms_error_slope8_norm:.6e}" if rms_error_slope8_norm is not None else "nan"
            _print(f"SLOPE8_FIT,EnrollmentDate={sheet_name},YoB={int(yob)},Dose={int(dose)},mode=slope8,C={C_slope8_norm:.6e},ka={ka_slope8_norm:.6e},kb={kb_slope8_norm:.6e},tau={tau_slope8_norm:.6e},b_original={b_lin:.6e},rms_error={rms_error_str},points={len(s_values_slope8_fit)}{abnormal_str}{note_str_display}")
        elif not use_slope8:
            # Use linear mode for cohorts >= 1940 (YOB threshold) or all-ages cohort (YOB=-2)
            if a_lin is not None and b_lin is not None:
                params = {
                    "mode": "linear",
                    "a": a_lin,
                    "b": b_lin,
                    "c": 0.0,
                    "t_mean": t_mean,
                    "tau": None,  # tau only valid for slope8 mode
                    "abnormal_fit": False,  # Normal case for cohorts >= 1940
                }
                normalization_params[(yob, dose)] = params
                # Suppress SLOPE8_FIT messages in MC mode (force_linear_mode=True)
                if not force_linear_mode:
                    rms_error_str = f"{rms_error_lin:.6e}" if rms_error_lin is not None else "nan"
                    _print(f"SLOPE8_FIT,EnrollmentDate={sheet_name},YoB={int(yob)},Dose={int(dose)},mode=linear(yob_threshold),a={a_lin:.6e},b={b_lin:.6e},c=0.000000e+00,t_mean={t_mean:.6e},rms_error={rms_error_str},points={len(log_h_values)},skip_weeks={fit_start_weeks}")
            else:
                # Linear fit failed - mark as abnormal
                params = {
                    "mode": "linear",
                    "a": 0.0,
                    "b": 0.0,
                    "c": 0.0,
                    "t_mean": t_mean,
                    "tau": None,
                    "abnormal_fit": True,
                }
                normalization_params[(yob, dose)] = params
                # Suppress SLOPE8_FIT messages in MC mode (force_linear_mode=True)
                if not force_linear_mode:
                    _print(f"SLOPE8_FIT,EnrollmentDate={sheet_name},YoB={int(yob)},Dose={int(dose)},mode=linear(yob_threshold_failed),a=0.0,b=0.0,c=0.0,t_mean={t_mean:.6e},points={len(log_h_values)} (abnormal - linear fit failed)")
        else:
            # Fallback: slope8 was attempted but failed (insufficient data or exception)
            # In this case, use linear mode but mark as abnormal since slope8 should have been used
            if a_lin is not None and b_lin is not None:
                params = {
                    "mode": "linear",
                    "a": a_lin,
                    "b": b_lin,
                    "c": 0.0,
                    "t_mean": t_mean,
                    "tau": None,  # tau only valid for slope8 mode
                    "abnormal_fit": True,  # Mark as abnormal since slope8 wasn't attempted
                }
                normalization_params[(yob, dose)] = params
                # Suppress SLOPE8_FIT messages in MC mode (force_linear_mode=True)
                if not force_linear_mode:
                    rms_error_str = f"{rms_error_lin:.6e}" if rms_error_lin is not None else "nan"
                    _print(f"SLOPE8_FIT,EnrollmentDate={sheet_name},YoB={int(yob)},Dose={int(dose)},mode=linear(fallback_slope8_not_attempted),a={a_lin:.6e},b={b_lin:.6e},c=0.000000e+00,t_mean={t_mean:.6e},rms_error={rms_error_str},points={len(log_h_values)} (abnormal - slope8 should have been used)")
            else:
                # Both failed - use defaults
                params = {
                    "mode": "none",
                    "a": 0.0,
                    "b": 0.0,
                    "c": 0.0,
                    "t_mean": t_mean,
                    "tau": None,
                    "abnormal_fit": True,
                }
                normalization_params[(yob, dose)] = params
                _print(f"SLOPE8_FIT,EnrollmentDate={sheet_name},YoB={int(yob)},Dose={int(dose)},mode=none,points={len(log_h_values)} (abnormal - both slope8 and linear failed)")
    
    # ------------------------------------------------------------------
    # All-ages (YoB = -2) cohort is now processed as a regular cohort in compute_slope6_normalization
    # No special handling needed here - it's included in the main processing loop
    
    # After processing all cohorts that exist in dataframe, log missing cohorts
    # This ensures all expected cohorts are logged, even if they have no data
    for yob in all_yobs:
        for dose in all_doses:
            if (yob, dose) not in processed_cohorts:
                # Log missing cohort
                try:
                    log_slope7_fit_debug({
                        "enrollment_date": sheet_name,
                        "mode": "linear",
                        "YearOfBirth": int(yob),
                        "Dose": int(dose),
                        "n_points": 0,
                        "error": None,
                        "note": "cohort_not_present_in_data",
                        "s_values": None,
                        "logh_values": None,
                        "h_values": None,
                        "iso_weeks_used": None,
                    })
                    log_slope7_fit_debug({
                        "enrollment_date": sheet_name,
                        "mode": "slope8",
                        "YearOfBirth": int(yob),
                        "Dose": int(dose),
                        "n_points": 0,
                        "error": None,
                        "note": "cohort_not_present_in_data",
                        "optimizer_success": False,
                        "param_C_valid": False,
                        "param_ka_valid": False,
                        "param_kb_valid": False,
                        "param_tau_valid": False,
                    })
                except Exception:
                    pass
                normalization_params[(yob, dose)] = {
                    "mode": "none",
                    "a": 0.0,
                    "b": 0.0,
                    "c": 0.0,
                    "t_mean": 0.0,
                    "tau": None
                }
    
    return normalization_params

def _parse_enrollment_date(enrollment_date_str):
    from iso_weeks import parse_iso_week

    return parse_iso_week(enrollment_date_str)


def _complete_week_history(t):
    """The ordered rows must cover every calendar week from enrollment."""
    t = np.asarray(t, dtype=float)
    return bool(len(t) and np.array_equal(t, np.arange(len(t), dtype=float)))


def _all_age_source_mask(frame, *, missing_only=False):
    """Use the same explicit population layout for aggregate fit and inversion.

    In a batched Monte Carlo workbook, supplied totals belong to a single
    replicate (and, for exhaustive disjoint inputs, to a single dose). Select
    reconstructed components only where an appropriate supplied total is absent.
    """
    supplied = frame["YearOfBirth"] == -2
    layout = os.environ.get("KCOR_BOOTSTRAP_LAYOUT", "disjoint")
    if layout == "table8":
        # The 1960 pseudo-birth-year is inclusive of the 1940 and 1950 groups.
        components = frame["YearOfBirth"] == 1960
    else:
        components = (frame["YearOfBirth"] > 0) | (frame["YearOfBirth"] == -1)
    if MONTE_CARLO_MODE and "mc_id" in frame.columns:
        from fixed_cohort_history import aggregate_scope
        groups = [frame["mc_id"]]
        # Partial component populations cannot substitute for a supplied full
        # total of another dose. Preserve the ordinary population rule.
        if layout == "disjoint" and aggregate_scope(layout) == "exhaustive":
            groups.append(frame["Dose"])
        has_total = supplied.groupby(groups, sort=False).transform("any")
        reconstruct = components & ~has_total
        return reconstruct if missing_only else supplied | reconstruct
    if supplied.any():
        return supplied & False if missing_only else supplied
    return components


def _mc_birth_bucket(age):
    width = int(AGE_RANGE or 1)
    return age if age < 0 else (age // width) * width


def _prepare_mc_population(frame, enrollment_date, layout, total_scope, dual_print, sheet, original_horizon=None):
    """Validate and select direct aggregate populations before MC display filtering.

    Each replicate has its own source calendar and source coverage. The
    ordinary source-history and inclusive-total reconciliation rules apply
    to the original rows, not the display subset. Return one supplied or
    reconstructed all-ages history per dose, never both.
    """
    from fixed_cohort_history import invalid_components, aggregate_reconciliation, missing_known_younger_totals, weekly_horizon
    source_bad, aggregate_bad, available, coverage = {}, {}, {}, {}
    prepared = []
    has_id = "mc_id" in frame.columns
    groups = frame.groupby("mc_id", sort=False) if has_id else [(None, frame)]
    reference = frame.loc[frame.mc_id.eq(0)] if has_id else frame.iloc[:0]
    if not reference.empty:
        original_horizon = weekly_horizon(reference, enrollment_date, layout)
    for draw, raw in groups:
        raw = raw.copy()
        totals = raw.YearOfBirth.isin(SPECIAL_AGGREGATE_YOBS)
        # MC aggregate rows may omit optional stratum metadata; their
        # inclusive label already identifies those fields as aggregate.
        for col, inclusive in [("Sex", "O"), ("DCCI", -1)]:
            if col in raw:
                raw.loc[totals & raw[col].isna(), col] = inclusive
        horizon = original_horizon if original_horizon is not None else weekly_horizon(raw, enrollment_date, layout)
        bad = invalid_components(raw, enrollment_date, horizon, layout)
        for key in raw.loc[raw.DateDied.gt(horizon), ["YearOfBirth", "Dose"]].drop_duplicates().itertuples(index=False, name=None):
            bad.setdefault(key, []).append((key, "source history exceeds the original fitting calendar"))
        # DateDied is the validated weekly calendar. Compare the optional
        # separately supplied ISO label before any aggregation: a conflicting
        # label invalidates the source age/dose, even when its dates and
        # counts form an otherwise complete history. Retain the rows to
        # propagate the explicit unavailability to dependent comparisons.
        canonical_iso = raw.DateDied.dt.strftime("%G-%V")
        if "ISOweekDied" in raw:
            supplied_iso = raw.ISOweekDied.astype("string").str.strip().str.extract(
                r"^(\d{4})[-_](\d{1,2})$")
            normalized_iso = supplied_iso[0] + "-" + supplied_iso[1].str.zfill(2)
            discordant = ~normalized_iso.eq(canonical_iso).fillna(False)
            for key, conflicting in raw.loc[discordant].groupby(["YearOfBirth", "Dose"], sort=False):
                bad.setdefault(tuple(key), []).append((tuple(key),
                    "discordant ISOweekDied and DateDied (%d rows)" % len(conflicting)))
        raw["ISOweekDied"] = canonical_iso
        bad_totals = {}
        if layout == "disjoint":
            bad_totals, _ = aggregate_reconciliation(raw, total_scope)
            if total_scope == "exhaustive":
                for (age, dose), reasons in list(bad.items()):
                    if age in SPECIAL_AGGREGATE_YOBS:
                        continue
                    for total_age in (-2, -60):
                        if (total_age == -60 and age < 1960) or not ((raw.YearOfBirth == total_age) & (raw.Dose == dose)).any():
                            continue
                        bad_totals.setdefault((total_age, dose), []).extend(reasons)
            for key, reasons in bad_totals.items():
                bad.setdefault(key, []).extend(reasons)
        if MC_INCLUDE_AGGREGATES and layout == "disjoint" and total_scope == "exhaustive":
            younger = missing_known_younger_totals(raw, enrollment_date, horizon, bad)
            if not younger.empty:
                if has_id:
                    younger["mc_id"] = draw
                raw = pd.concat([raw, younger], ignore_index=True)
        supplied = raw.YearOfBirth.eq(-2)
        components = raw[(raw.YearOfBirth > 0) | raw.YearOfBirth.eq(-1)]
        available[draw] = layout == "disjoint" and total_scope == "partial" and not supplied.any()
        coverage[draw] = {}
        displayed = components.loc[components.YearOfBirth.between(MC_YOB_START, MC_YOB_END)].copy()
        displayed["bucket"] = displayed.YearOfBirth.map(_mc_birth_bucket)
        for (bucket, dose), part in displayed.groupby(["bucket", "Dose"], sort=False):
            ages = sorted(int(age) for age in part.YearOfBirth.unique())
            coverage[draw][bucket, dose] = (",".join(map(str, ages)), "")
        if available[draw]:
            for dose, part in components.groupby("Dose"):
                ages = sorted(int(a) for a in part.YearOfBirth.unique())
                opening = part[part.DateDied.eq(pd.Timestamp(enrollment_date))].groupby("YearOfBirth").Alive.sum()
                zeros = sorted(int(a) for a, n in opening.items() if n == 0)
                coverage[draw][dose] = (",".join(map(str, ages)) or "none", ",".join(map(str, zeros)) or "none")
        if MC_INCLUDE_AGGREGATES:
            if supplied.any():
                missing = components[~components.Dose.isin(raw.loc[supplied, "Dose"])] if layout == "disjoint" and total_scope == "exhaustive" else components.iloc[:0]
            else:
                missing = raw[raw.YearOfBirth.eq(1960)] if layout == "table8" else components
            if not missing.empty:
                aggregate = missing.groupby(["Dose", "DateDied"], as_index=False).agg(
                    ISOweekDied=("ISOweekDied", "first"), Alive=("Alive", "sum"), Dead=("Dead", "sum"))
                aggregate["YearOfBirth"] = -2
                if has_id:
                    aggregate["mc_id"] = draw
                for (age, dose), reasons in list(bad.items()):
                    if ((missing.YearOfBirth == age) & (missing.Dose == dose)).any():
                        bad.setdefault((-2, dose), []).extend(reasons)
                raw = pd.concat([raw, aggregate], ignore_index=True)
        prefix = (draw,) if has_id else ()
        for key, reasons in bad.items():
            source_bad[prefix + key] = reasons
            dual_print(f"[WARN] KCOR_SOURCE_HISTORY,EnrollmentDate={sheet},mc_id={draw},yob={key[0]},dose={key[1]},reason={reasons}")
        for key, reasons in bad_totals.items():
            aggregate_bad[prefix + key] = reasons
        prepared.append(raw)
    return (pd.concat(prepared, ignore_index=True) if prepared else frame, source_bad, aggregate_bad, available, coverage)


def _flag_unavailable_normalization(rows, frame, sheet):
    """Do not report a different contrast by dropping a failed contributor."""
    if rows.empty or "normalization_status" not in frame:
        return rows
    rows = rows.copy()
    invalid_pool = rows["anchor_status"].eq("invalid_pool_weights")
    rows["normalization_status"] = np.where(invalid_pool, "invalid_pool_weights", "ok")
    rows["unanchored_normalization_status"] = rows["normalization_status"]
    rows["unanchored_abnormal_fit"] = rows["abnormal_fit"].astype(object)
    bad = frame[~frame["normalization_status"].eq("ok")]
    if bad.empty:
        return rows
    rows["abnormal_fit"] = rows["abnormal_fit"].astype(object)
    group_cols = ["YearOfBirth", "Dose"]
    mc = "mc_id" in frame.columns and "mc_id" in rows.columns
    if mc:
        group_cols = ["mc_id"] + group_cols
    for key, g in bad.groupby(group_cols, sort=False):
        draw, yob, dose = key if mc else (None, *key)
        group = frame[frame["YearOfBirth"] == yob]
        if mc:
            group = group[group.mc_id == draw]
        status_by_date = g.set_index("DateDied")["normalization_status"]
        for status, dates in status_by_date.groupby(status_by_date):
            affected = (rows["Dose_num"] == dose) | (rows["Dose_den"] == dose)
            if status == "risk_set_exhausted" or (status not in ("missing_week_history", "invalid_risk_history", "invalid_aggregate_counts", "invalid_iso_calendar", "normalization_failed") and not (
                    g.loc[g.normalization_status.eq(status), "t"] <= KCOR_NORMALIZATION_WEEKS_EFFECTIVE).any()):
                affected &= pd.to_datetime(rows["Date"]).isin(dates.index)
            if mc:
                affected &= rows.mc_id == draw
            direct = rows["YearOfBirth"] == yob
            # A pooled comparison requires both source dose groups and positive
            # weight. Do not renormalize over the remaining groups on failure.
            paired = rows["Dose_num"].isin(group.Dose) & rows["Dose_den"].isin(group.Dose)
            weighted_pairs = {(n,d) for n,d in rows[["Dose_num","Dose_den"]].drop_duplicates().itertuples(index=False,name=None)
                              if _asmr_weights_for(sheet,draw,n,d).get(yob,0.)>0}
            weight_ok = pd.Series([(n,d) in weighted_pairs for n,d in rows[["Dose_num","Dose_den"]].itertuples(index=False,name=None)],index=rows.index)
            pooled = (rows["YearOfBirth"] == 0) & paired & (yob > 0) & weight_ok
            affected &= direct | pooled
            rows.loc[affected, "normalization_status"] = status
            rows.loc[affected, "abnormal_fit"] = True
            cols = [c for c in ("KCOR","KCOR_anchored","CI_lower","CI_upper") if c in rows]
            rows.loc[affected, cols] = np.nan
            # An unavailable presentation reference does not invalidate an
            # otherwise supported earlier unanchored hazard ratio.
            unanchored_affected = affected
            if status not in ("missing_week_history","invalid_risk_history","invalid_aggregate_counts","invalid_iso_calendar","normalization_failed"):
                unanchored_affected = affected & pd.to_datetime(rows["Date"]).isin(dates.index)
            rows.loc[unanchored_affected,"unanchored_normalization_status"] = status
            rows.loc[unanchored_affected,"unanchored_abnormal_fit"] = True
            if "KCOR_unanchored" in rows:
                rows.loc[unanchored_affected,"KCOR_unanchored"] = np.nan
    return rows


def _finite_hazard_ratio(numerator, denominator):
    """Nonnegative finite ratio; no arbitrary near-zero floor.

    A genuine zero numerator is valid. A positive numerator that overflows
    or underflows to zero is numerically unavailable, not clipped.
    """
    num,den=np.broadcast_arrays(np.asarray(numerator,float),np.asarray(denominator,float))
    valid=np.isfinite(num)&np.isfinite(den)&(num>=0)&(den>0)
    with np.errstate(divide="ignore",over="ignore",under="ignore",invalid="ignore"):
        ratio=np.divide(num,den,out=np.full(num.shape,np.nan),where=valid)
    ratio=np.where(np.isfinite(ratio)&((ratio>0)|(num==0)),ratio,np.nan)
    return float(ratio) if ratio.ndim==0 else ratio


def _set_kcor_reference(merged):
    """Keep the two estimands separate, using the actual configured week."""
    num = merged["CH_num"].to_numpy(float)
    den = merged["CH_den"].to_numpy(float)
    raw = _finite_hazard_ratio(num,den)
    ref = np.flatnonzero((merged["t_num"].to_numpy() == KCOR_NORMALIZATION_WEEKS_EFFECTIVE)
                         & (merged["t_den"].to_numpy() == KCOR_NORMALIZATION_WEEKS_EFFECTIVE))
    idx = int(ref[0]) if len(ref) == 1 else None
    ratio = raw[idx] if idx is not None else np.nan
    valid = bool(np.isfinite(ratio) and ratio > 0)
    merged["K_raw"] = raw
    merged["KCOR_unanchored"] = raw
    merged["KCOR_anchored"] = _finite_hazard_ratio(raw,ratio) if valid else np.nan
    merged["KCOR"] = merged["KCOR_anchored"]  # backwards-compatible anchored column
    merged["anchor_status"] = "ok" if valid else ("missing_reference_week" if idx is None else "undefined_reference_ratio")
    if valid:
        # Distinguish a valid reference with an unrepresentable later quotient.
        raw_range_error=np.isfinite(num)&np.isfinite(den)&(num>0)&(den>0)&~np.isfinite(raw)
        anchored_range_error=np.isfinite(raw)&(raw>0)&~np.isfinite(merged["KCOR_anchored"].to_numpy(float))
        merged.loc[raw_range_error|anchored_range_error,"anchor_status"]="numerical_range"
    merged["anchor_date"] = merged["DateDied"].iloc[idx] if idx is not None else pd.NaT
    merged["anchor_ratio"] = ratio
    return idx, valid


def build_kcor_rows(df, sheet_name, dual_print=None, slope6_params_map=None, kcor6_params_map=None, iteration_number=None, *, invalid_weight_cells=()):
    """
    Build per-age KCOR rows and ASMR pooled rows (YearOfBirth=0).

    Compare the depletion-normalized cumulative hazards supplied by the
    cohort fitter, and anchor their ratio at the prespecified accumulating
    week when available. Ordinary-mode confidence intervals are attached
    by the full-refit person bootstrap after point estimation.
    """
    out_rows = []
    # Fast access by (age,dose) - in MC mode, also group by mc_id to preserve separate iterations
    groupby_cols = ["YearOfBirth","Dose"]
    if MONTE_CARLO_MODE and "mc_id" in df.columns:
        groupby_cols = ["mc_id"] + groupby_cols
    # CRITICAL FIX: When grouping by mc_id, pandas puts it in the groupby key, not as a column
    # We need to extract it from the key and add it back as a column so it's preserved
    by_age_dose = {}
    for key, g in df.groupby(groupby_cols, sort=False):
        g_sorted = g.sort_values("DateDied").copy()
        # If we grouped by mc_id, extract it from the key and add it as a column
        if MONTE_CARLO_MODE and "mc_id" in groupby_cols:
            # Key is a tuple: (mc_id, YearOfBirth, Dose) when grouping by ["mc_id", "YearOfBirth", "Dose"]
            if isinstance(key, tuple) and len(key) == len(groupby_cols):
                mc_id_from_key = key[0]  # First element is mc_id
                g_sorted["mc_id"] = mc_id_from_key
        by_age_dose[key] = g_sorted
    
    # Scale factors logic removed (FINAL_KCOR_* deprecated)

    # -------- per-age KCOR rows --------
    dose_pairs = get_dose_pairs(sheet_name)
    yob_values = [y for y in df["YearOfBirth"].unique() if y != -2]
    if MONTE_CARLO_MODE and MC_INCLUDE_AGGREGATES:
        pass
    elif MONTE_CARLO_MODE:
        yob_values = [y for y in yob_values if not is_special_aggregate_yob(y)]
    if MONTE_CARLO_MODE:
        try:
            if int(AGE_RANGE) and int(AGE_RANGE) > 1:
                mc_yob_buckets_local = {
                    _mc_birth_bucket(int(y))
                    for y in range(int(MC_YOB_START), int(MC_YOB_END) + 1)
                }
            else:
                mc_yob_buckets_local = set(range(int(MC_YOB_START), int(MC_YOB_END) + 1))
            yob_values = [y for y in yob_values if int(y) in mc_yob_buckets_local or (MC_INCLUDE_AGGREGATES and is_special_aggregate_yob(y))]
        except Exception:
            pass
    for yob in yob_values:
        for num, den in dose_pairs:
            # Apply debug dose pair filter
            if DEBUG_DOSE_PAIR_ONLY and (num, den) != DEBUG_DOSE_PAIR_ONLY:
                continue
            # In MC mode, process each mc_id separately
            mc_id_values_for_yob = [None]
            if MONTE_CARLO_MODE and "mc_id" in df.columns:
                mc_id_values_for_yob = sorted(df["mc_id"].dropna().unique().tolist())
                if not mc_id_values_for_yob:
                    mc_id_values_for_yob = [None]
            
            for mc_id_val_yob in mc_id_values_for_yob:
                # Get the right group key based on whether we're grouping by mc_id
                if mc_id_val_yob is not None and MONTE_CARLO_MODE and "mc_id" in df.columns:
                    key_v = (mc_id_val_yob, yob, num)
                    key_u = (mc_id_val_yob, yob, den)
                else:
                    key_v = (yob, num)
                    key_u = (yob, den)
                
                gv = by_age_dose.get(key_v)
                gu = by_age_dose.get(key_u)
                if gv is None or gu is None:
                    continue
                # Ensure we have exactly one row per date by taking the first occurrence
                # Include mc_id if present (Monte Carlo mode)
                base_cols = ["DateDied","ISOweekDied","MR","MR_adj","CH","CH_actual","cumD_adj","cumD_unadj","hazard_raw","slope","scale_factor","MR_smooth","t","Alive","Dead"]
                has_mc_id = "mc_id" in gv.columns
                # Check if mc_id should be present
                if MONTE_CARLO_MODE and mc_id_val_yob is not None:
                    if not has_mc_id:
                        dual_print(f"[WARNING] mc_id_val_yob={mc_id_val_yob} but gv.columns doesn't have mc_id. gv.columns: {list(gv.columns)}")
                if has_mc_id:
                    base_cols = ["mc_id"] + base_cols
                    # In MC mode, preserve mc_id when dropping duplicates (each iteration has its own rows)
                    gv_unique = gv[base_cols].drop_duplicates(subset=["DateDied", "mc_id"], keep="first")
                    gu_unique = gu[base_cols].drop_duplicates(subset=["DateDied", "mc_id"], keep="first")
                else:
                    gv_unique = gv[base_cols].drop_duplicates(subset=["DateDied"], keep="first")
                    gu_unique = gu[base_cols].drop_duplicates(subset=["DateDied"], keep="first")
                
                # Merge on DateDied (and mc_id if present)
                merge_on = ["DateDied"]
                if has_mc_id:
                    merge_on = ["DateDied", "mc_id"]
                merged = pd.merge(
                    gv_unique,
                    gu_unique,
                    on=merge_on, suffixes=("_num","_den"), how="inner"
                ).sort_values(["DateDied"] + (["mc_id"] if has_mc_id else []))
                if MONTE_CARLO_MODE and mc_id_val_yob is not None and "mc_id" not in merged.columns:
                    dual_print(f"[WARNING] mc_id missing from merged after merge! merge_on={merge_on}, has_mc_id={has_mc_id}")
                if merged.empty:
                    continue
                # Ensure standalone frame (not a slice) to avoid chained-assignment warnings downstream
                merged = merged.reset_index(drop=True).copy(deep=True)
                
                # Debug: Print detailed info for each date
            # if DEBUG_VERBOSE:
            #     print(f"\n[DEBUG] Age {yob}, Doses {num} vs {den}")
            #     print(f"  Number of merged rows: {len(merged)}")
            #     print(f"  Date range: {merged['DateDied'].min().strftime('%m/%d/%Y')} to {merged['DateDied'].max().strftime('%m/%d/%Y')}")
            #     
            #     # Check for duplicate dates
            #     date_counts = merged['DateDied'].value_counts()
            #     if date_counts.max() > 1:
            #         print(f"  WARNING: Found duplicate dates!")
            #         print(f"    Max rows per date: {date_counts.max()}")
            #         print(f"    Dates with multiple rows: {len(date_counts[date_counts > 1])}")
            #         print(f"    Sample duplicate dates:")
            #         for date, count in date_counts[date_counts > 1].head(3).items():
            #             print(f"      {date.strftime('%m/%d/%Y')}: {count} rows")
            #     
            #     print(f"  Sample data points:")
            #     for i, row in merged.head(5).iterrows():
            #         print(f"    Date: {row['DateDied'].strftime('%m/%d/%Y')}")
            #         print(f"      Dose {num}: MR={row['MR_num']:.6f}, MR_adj={row['MR_adj_num']:.6f}, CH={row['CH_num']:.6f}, cumD_adj={row['cumD_adj_num']:.6f}")
            #         print(f"      Dose {den}: MR={row['MR_den']:.6f}, MR_adj={row['MR_adj_den']:.6f}, CH={row['CH_den']:.6f}, cumD_adj={row['cumD_adj_den']:.6f}")
            #     print()

                _set_kcor_reference(merged)
                
                # Debug: Check for suspiciously large KCOR values
            # if merged["KCOR"].max() > 10:
            #     print(f"\n[DEBUG] Large KCOR detected in {sheet_name}, Age {yob}, Doses {num} vs {den}")
            #     print(f"  CH_num range: {merged['CH_num'].min():.6f} to {merged['CH_num'].max():.6f}")
            #     print(f"  CH_den range: {merged['CH_den'].min():.6f} to {merged['CH_den'].max():.6f}")
            #     print(f"  K_raw range: {merged['K_raw'].min():.6f} to {merged['K_raw'].max():.6f}")
            #     print(f"  Anchor value: {anchor:.6f}")
            #     print(f"  KCOR range: {merged['KCOR'].min():.6f} to {merged['KCOR'].max():.6f}")
            #     print(f"  Sample data points:")
            #     for i, row in merged.head(3).iterrows():
            #         print(f"    Date: {row['DateDied']}, CH_num: {row['CH_num']:.6f}, CH_den: {row['CH_den']:.6f}, K_raw: {row['K_raw']:.6f}, KCOR: {row['KCOR']:.6f}")
            #     print()

                # Intervals are supplied only by the refitted person bootstrap.
                merged["CI_lower"] = np.nan
                merged["CI_upper"] = np.nan

                # Build explicit hazard columns: hazard, cum_hazard, adj_cum_hazard
                merged["hazard_num"] = merged.get("hazard_raw_num", np.nan)
                merged["hazard_den"] = merged.get("hazard_raw_den", np.nan)
                merged["cum_hazard_num"] = merged.get("CH_actual_num", np.nan)
                merged["cum_hazard_den"] = merged.get("CH_actual_den", np.nan)
                merged["adj_cum_hazard_num"] = merged.get("CH_num", np.nan)
                merged["adj_cum_hazard_den"] = merged.get("CH_den", np.nan)
            
                # Check if either numerator or denominator cohort had abnormal fit
                abnormal_fit_num = False
                abnormal_fit_den = False
                if slope6_params_map is not None:
                    params_num = slope6_params_map.get((sheet_name, int(yob), int(num)), {})
                    params_den = slope6_params_map.get((sheet_name, int(yob), int(den)), {})
                    if isinstance(params_num, dict):
                        abnormal_fit_num = params_num.get("abnormal_fit", False)
                    if isinstance(params_den, dict):
                        abnormal_fit_den = params_den.get("abnormal_fit", False)
                # Set abnormal_fit: blank if normal fit, True if abnormal
                abnormal_fit_value = abnormal_fit_num or abnormal_fit_den
                merged["abnormal_fit"] = True if abnormal_fit_value else ""  # Blank for normal fit
            
                # Extract theta_num and theta_den from KCOR6 params map
                theta_num = np.nan
                theta_den = np.nan
                theta0_status_num = ""
                theta0_status_den = ""
                if kcor6_params_map is not None:
                    # In Monte Carlo mode, include mc_id in the lookup key
                    if MONTE_CARLO_MODE and mc_id_val_yob is not None:
                        params_num_kcor6 = kcor6_params_map.get((sheet_name, int(mc_id_val_yob), int(yob), int(num)), {})
                        params_den_kcor6 = kcor6_params_map.get((sheet_name, int(mc_id_val_yob), int(yob), int(den)), {})
                    else:
                        params_num_kcor6 = kcor6_params_map.get((sheet_name, int(yob), int(num)), {})
                        params_den_kcor6 = kcor6_params_map.get((sheet_name, int(yob), int(den)), {})
                    if isinstance(params_num_kcor6, dict):
                        theta_num_val = params_num_kcor6.get("theta_hat", np.nan)
                        if np.isfinite(theta_num_val):
                            theta_num = float(theta_num_val)
                        theta0_status_num = str(params_num_kcor6.get("theta0_status", "") or "")
                    if isinstance(params_den_kcor6, dict):
                        theta_den_val = params_den_kcor6.get("theta_hat", np.nan)
                        if np.isfinite(theta_den_val):
                            theta_den = float(theta_den_val)
                        theta0_status_den = str(params_den_kcor6.get("theta0_status", "") or "")
                merged["theta_num"] = theta_num
                merged["theta_den"] = theta_den
                merged["theta0_status_num"] = theta0_status_num
                merged["theta0_status_den"] = theta0_status_den
            
                # Output columns: hazard=raw, cum_hazard=raw cumulative, adj_cum_hazard=adjusted cumulative
                # Include mc_id if present (Monte Carlo mode)
                output_cols = ["DateDied","ISOweekDied_num","KCOR","CI_lower","CI_upper", "KCOR_unanchored", "KCOR_anchored", "anchor_status", "anchor_date", "anchor_ratio",
                              "hazard_num","cum_hazard_num","adj_cum_hazard_num","t_num",
                              "hazard_den","cum_hazard_den","adj_cum_hazard_den","t_den",
                              "theta_num","theta_den","theta0_status_num","theta0_status_den","abnormal_fit"]
                # CRITICAL FIX: Always include mc_id if it exists in merged, regardless of has_mc_id flag
                # (has_mc_id might be False if gv/gu don't have it, but merged might have it from the merge)
                if "mc_id" in merged.columns:
                    output_cols = ["mc_id"] + output_cols
                elif has_mc_id:
                    # mc_id should be in merged but isn't - this is a bug, but try to preserve from gv
                    if "mc_id" in gv.columns:
                        # Try to add mc_id from gv (should be same for all rows in this group)
                        merged["mc_id"] = gv["mc_id"].iloc[0] if len(gv) > 0 else None
                        output_cols = ["mc_id"] + output_cols
                out = merged[output_cols].copy()

                # MR fields are written raw; no display scaling
                # Remove redundant merged suffix columns like *_den copies of ISOweek
                if "ISOweekDied_den" in out.columns and "ISOweekDied" not in out.columns:
                    out.rename(columns={"ISOweekDied_num":"ISOweekDied"}, inplace=True)
                    out.drop(columns=[c for c in out.columns if c.endswith("_den") and c.startswith("ISOweekDied")], inplace=True)
                out["EnrollmentDate"] = sheet_name
                out["YearOfBirth"] = yob
                out["Dose_num"] = num
                out["Dose_den"] = den
                out.rename(columns={"ISOweekDied_num":"ISOweekDied",
                                    "DateDied":"Date"}, inplace=True)
                # CI_95 column removed as it's redundant with CI_lower and CI_upper columns
                # Convert Date to standard pandas date format (same as debug sheet)
                out["Date"] = pd.to_datetime(out["Date"]).apply(lambda x: x.date())
            
                # Add mc_id column in MC mode (iteration number)
                # In MC mode, mc_id should already be in the dataframe from KCOR_CMR.py
                # If not present, try to derive it from iteration_number parameter or sheet_name
                if MONTE_CARLO_MODE:
                    # CRITICAL FIX: Check if mc_id column exists AND has valid values
                    # If column exists but is empty/NaN, we need to set it from mc_id_val_yob
                    mc_id_needs_setting = False
                    if "mc_id" not in out.columns:
                        mc_id_needs_setting = True
                    elif out["mc_id"].isna().all() or len(out["mc_id"].dropna().unique()) == 0:
                        # Column exists but is empty - need to set it
                        mc_id_needs_setting = True
                    
                    if mc_id_needs_setting:
                        # Try to use mc_id_val_yob first (most reliable)
                        if mc_id_val_yob is not None:
                            out["mc_id"] = mc_id_val_yob
                        elif iteration_number is not None:
                            # Use explicitly passed iteration number
                            try:
                                out["mc_id"] = int(iteration_number)
                            except (ValueError, TypeError):
                                out["mc_id"] = None
                        else:
                            # Fallback: try to parse sheet_name as integer (iteration number)
                            try:
                                if sheet_name.isdigit():
                                    out["mc_id"] = int(sheet_name)
                                else:
                                    out["mc_id"] = None
                            except (ValueError, AttributeError):
                                out["mc_id"] = None
                    # If mc_id already exists with valid values, keep it (it was set by KCOR_CMR.py)
                else:
                    out["mc_id"] = None
            
                # Rename columns to match requested format
                # t = t_num (same as t_den)
                # Keep cum_hazard_num, cum_hazard_den, adj_cum_hazard_num, adj_cum_hazard_den as-is
                out.rename(columns={
                    "t_num": "t"
                }, inplace=True)
            
                # Reorder columns: Date first, mc_id last
                column_order = [
                    "Date", "ISOweekDied", "KCOR", "CI_lower", "CI_upper",
            "KCOR_unanchored", "KCOR_anchored", "anchor_status", "anchor_date", "anchor_ratio",
                    "EnrollmentDate", "YearOfBirth", "Dose_num", "Dose_den",
                    "theta_num", "theta_den", "theta0_status_num", "theta0_status_den",
                    "hazard_num", "cum_hazard_num", "adj_cum_hazard_num", "t",
                    "hazard_den", "cum_hazard_den", "adj_cum_hazard_den", "abnormal_fit", "mc_id"
                ]
                # Only include columns that exist, in the specified order
                existing_cols = [c for c in column_order if c in out.columns]
                # Add any remaining columns that weren't in the order list (before mc_id)
                remaining_cols = [c for c in out.columns if c not in column_order]
                # Final order: Date first, then ordered cols (excluding Date and mc_id), then remaining cols, then mc_id last
                if existing_cols:
                    ordered_without_date_mc = [c for c in existing_cols if c not in ["Date", "mc_id"]]
                    date_col = ["Date"] if "Date" in existing_cols else []
                    mc_col = ["mc_id"] if "mc_id" in existing_cols else []
                    out = out[date_col + ordered_without_date_mc + remaining_cols + mc_col]
                else:
                    # Fallback if no ordered cols exist
                    out = out[remaining_cols]
            
                out_rows.append(out)

    # Use the exact per-age reporting flags, restricted to contributors at
    # this date and draw, when constructing pooled rows.
    from bootstrap_reporting import flagged
    flagged_age_rows = set()
    for age_rows in out_rows:
        for row in age_rows.loc[flagged(age_rows)].itertuples(index=False):
            draw = None if pd.isna(row.mc_id) else row.mc_id
            flagged_age_rows.add((row.YearOfBirth, row.Dose_num, row.Dose_den,
                                  pd.Timestamp(row.Date), draw))

    if OVERRIDE_YOBS is not None and not MONTE_CARLO_MODE:
        out_rows = [rows for rows in out_rows if not rows.empty and rows.YearOfBirth.iloc[0] in OVERRIDE_YOBS]

    def contributor_flag(ages, num, den, date, mc_id):
        draw = None if pd.isna(mc_id) else mc_id
        return any((age, num, den, pd.Timestamp(date), draw) in flagged_age_rows for age in ages)

    # -------- ASMR pooled rows (YearOfBirth = 0) --------
    # Expected-deaths weights retain the existing four-week formula,
    # but independent MC replicates must never share observations.
    df_sorted = df.sort_values("DateDied")
    mc_id_values = [None]
    if MONTE_CARLO_MODE and "mc_id" in df_sorted.columns:
        mc_id_values = sorted(df_sorted["mc_id"].dropna().unique().tolist()) or [None]
        df_sorted = df.sort_values(["DateDied","YearOfBirth","Dose","mc_id"])
    from pooling import expected_deaths_weights
    global ASMR_WEIGHTS_BY_SHEET
    # Discard obsolete cached replicate keys for this enrollment.
    for key in list(ASMR_WEIGHTS_BY_SHEET):
        if key==sheet_name or (isinstance(key,tuple) and key[0]==sheet_name):
            del ASMR_WEIGHTS_BY_SHEET[key]
    iteration_frames={}
    invalid_weight_pairs = set()
    for draw in mc_id_values:
        part=df_sorted if draw is None else df_sorted[df_sorted.mc_id.eq(draw)]
        iteration_frames[draw]=part
        quiet_window_dates = pd.date_range(_parse_enrollment_date(sheet_name), periods=4, freq="7D")
        positive_ages=part[part.YearOfBirth>0]
        for num,den in get_dose_pairs(sheet_name):
            # Only pair-eligible ages may donate a positive fallback rate.
            opening = positive_ages[positive_ages.DateDied.eq(quiet_window_dates[0])]
            verified_empty = set(opening.loc[opening.Alive.eq(0), ["YearOfBirth", "Dose"]].itertuples(index=False, name=None))
            eligible_ages=[age for age,g in positive_ages.groupby("YearOfBirth",sort=False)
                           if {num,den}.issubset(set(g.Dose))
                           and not any((age, dose) in verified_empty for dose in (num, den))]
            quiet_data=positive_ages[positive_ages.YearOfBirth.isin(eligible_ages)&positive_ages.DateDied.isin(quiet_window_dates)]
            if any(flag_draw == draw and age in eligible_ages for flag_draw, age, _ in invalid_weight_cells):
                invalid_weight_pairs.add((draw, num, den))
                continue
            age_groups=list(quiet_data.groupby("YearOfBirth",sort=False))
            normalized=expected_deaths_weights([g["MR_smooth"].to_numpy() for _,g in age_groups],
                                               [g["PT"].sum() for _,g in age_groups],EPS)
            ASMR_WEIGHTS_BY_SHEET[(sheet_name,draw,num,den)]=dict(zip([age for age,_ in age_groups],normalized))
    pooled_rows = []
    dose_pairs = get_dose_pairs(sheet_name)
    for num, den in dose_pairs:
        # Process each mc_id separately in MC mode
        for mc_id_val in mc_id_values:
            iteration_frame=iteration_frames[mc_id_val]
            df_for_iteration=iteration_frame[iteration_frame.YearOfBirth>0]
            if df_for_iteration.empty:
                continue
            weights=_asmr_weights_for(sheet_name,mc_id_val,num,den)
            all_dates=sorted(iteration_frame.DateDied.unique())
            
            # Per-age anchors at t0 for this (num,den) and iteration
            anchors = {}
            # Use CH column directly - it's already the theta-adjusted cumulative hazard (adj_cum_hazard)
            # CH is computed from hazard_eff which comes from theta-adjusted hazard_adj
            for yob, g_age in df_for_iteration.groupby("YearOfBirth", sort=False):
                gvn = g_age[g_age["Dose"] == num].sort_values("DateDied")
                gdn = g_age[g_age["Dose"] == den].sort_values("DateDied")
                if gvn.empty or gdn.empty:
                    continue
                # CH is already the adjusted cumulative hazard (theta-adjusted)
                if "CH" not in gvn.columns or "CH" not in gdn.columns:
                    continue
                vn_ref = gvn[gvn["t"] == KCOR_NORMALIZATION_WEEKS_EFFECTIVE]
                dn_ref = gdn[gdn["t"] == KCOR_NORMALIZATION_WEEKS_EFFECTIVE]
                if len(vn_ref) != 1 or len(dn_ref) != 1 or vn_ref["DateDied"].iloc[0] != dn_ref["DateDied"].iloc[0]:
                    continue
                c1 = vn_ref["CH"].iloc[0]
                c0 = dn_ref["CH"].iloc[0]
                ratio = _finite_hazard_ratio(c1,c0)
                if np.isfinite(ratio) and ratio > 0:
                    anchors[yob] = ratio

            # Preserve an explicit unavailable row at each supported sheet date
            # when the weighted comparison cannot be calculated.
            expected_ages = sorted(int(yob) for yob, group in df_for_iteration.groupby("YearOfBirth")
                                   if weights.get(yob, 0.) > 0 and {num, den}.issubset(set(group["Dose"])))
            invalid_weights = (mc_id_val, num, den) in invalid_weight_pairs
            if invalid_weights:
                expected_ages = sorted(int(age) for age, group in df_for_iteration.groupby("YearOfBirth")
                                       if {num, den}.issubset(set(group.Dose)))
            if not expected_ages:
                continue
            expected_weight = sum(weights.get(a, 0.0) for a in expected_ages)
            expected_label = ",".join(map(str, expected_ages))

            def unavailable_pool(dt, status):
                return {"mc_id": mc_id_val,
                    "ISOweekDied": iteration_frame.loc[iteration_frame["DateDied"]==dt, "ISOweekDied"].iloc[0],
                    "Date": pd.to_datetime(dt), "KCOR": np.nan, "KCOR_anchored": np.nan,
                    "KCOR_unanchored": np.nan, "anchor_status": status,
                    "pool_contributors": "", "pool_expected_ages": expected_label,
                    "pool_retained_weight_fraction": 0., "pool_composition_status": "unavailable",
                    "CI_lower": np.nan, "CI_upper": np.nan, "EnrollmentDate": sheet_name,
                    "YearOfBirth": 0, "Dose_num": num, "Dose_den": den}

            if invalid_weights:
                for dt in all_dates:
                    row = unavailable_pool(dt, "invalid_pool_weights")
                    row.update(normalization_status="invalid_pool_weights", abnormal_fit=True)
                    pooled_rows.append(row)
                continue
            if not any(weights.get(yob, 0.) > 0 for yob in anchors):
                pooled_rows.extend(unavailable_pool(dt, "pooled_no_valid_reference") for dt in all_dates)
                continue

            for dt in all_dates:
                logs, wts = [], []
                contributors = []
                for yob, g_age in df_for_iteration.groupby("YearOfBirth", sort=False):
                    if yob not in anchors:
                        continue
                    gv = g_age[(g_age["Dose"]==num) & (g_age["DateDied"]==dt)]
                    gu = g_age[(g_age["Dose"]==den) & (g_age["DateDied"]==dt)]
                    if gv.empty or gu.empty:
                        continue
                    # Use CH column directly - it's already the theta-adjusted cumulative hazard (adj_cum_hazard)
                    gv_full = g_age[g_age["Dose"] == num].sort_values("DateDied")
                    gu_full = g_age[g_age["Dose"] == den].sort_values("DateDied")
                    if gv_full.empty or gu_full.empty or "CH" not in gv_full.columns or "CH" not in gu_full.columns:
                        continue
                    # Get CH (adjusted cumulative hazard) value at this date
                    gv_at_dt = gv_full[gv_full["DateDied"] == dt]
                    gu_at_dt = gu_full[gu_full["DateDied"] == dt]
                    if gv_at_dt.empty or gu_at_dt.empty:
                        continue
                    denom_ch = gu_at_dt["CH"].iloc[0]
                    k = _finite_hazard_ratio(gv_at_dt["CH"].iloc[0],denom_ch)
                    k0 = anchors[yob]
                    kstar = _finite_hazard_ratio(k,k0)
                    if not (np.isfinite(kstar) and kstar>=0):
                        continue
                    
                    # ASMR pooled values should not be scaled; use raw kstar
                    
                    logs.append(np.log(kstar) if kstar>0 else -np.inf)
                    wts.append(weights.get(yob, 0.0))
                    contributors.append(yob)

                # Pool only over valid, finite entries; ignore NaNs/inf entirely
                # Create ASMR row for this date if we have valid pooling data
                if logs and sum(wts) > 0:
                    logs_arr = np.array(logs, dtype=float)
                    wts_arr = np.array(wts, dtype=float)
                    valid_mask = (np.isfinite(logs_arr) | np.isneginf(logs_arr)) & (wts_arr > 0)
                    if np.any(valid_mask):
                        logs_arr = logs_arr[valid_mask]
                        wts_arr = wts_arr[valid_mask]
                        contributors = np.asarray(contributors)[valid_mask].tolist()
                        # Re-normalize weights among valid ages to avoid implicit down-weighting
                        w_sum = wts_arr.sum()
                        if w_sum <= 0:
                            continue
                        logK = np.average(logs_arr, weights=wts_arr)
                        with np.errstate(over="ignore", under="ignore"):
                            Kpool = float(np.exp(logK))
                        if not np.isfinite(Kpool) or (Kpool == 0 and not np.isneginf(logs_arr).any()):
                            pooled_rows.append(unavailable_pool(dt, "pooled_numerical_range"))
                            continue
                    
                        # Bootstrap reporting supplies the only inferential limits.
                        CI_lower = CI_upper = np.nan

                        abnormal_fit_pooled_value = contributor_flag(contributors, num, den, dt, mc_id_val) or ""
                    
                        # Debug: Check for suspiciously large pooled KCOR values
                        if Kpool > 10:
                            print(f"\n[DEBUG] Large pooled KCOR detected: {Kpool:.6f}")
                            print(f"  Dose combination: {num} vs {den}, Date: {dt}")
                            print(f"  Number of age groups: {len(logs)}")
                            print(f"  Log K values: {[f'{x:.6f}' for x in logs[:5]]}...")
                            print(f"  Weights: {[f'{w:.6f}' for w in wts[:5]]}...")
                            print(f"  Final logK: {logK:.6f}")
                            print()
                        # mc_id_val is already set from the outer loop
                        # Extract Date from dt (which is a pandas Timestamp)
                        # Keep as Timestamp for consistency with other rows (will be converted to datetime later)
                        date_val = pd.to_datetime(dt) if isinstance(dt, pd.Timestamp) else pd.to_datetime(dt)
                        asmr_row = {
                            "mc_id": mc_id_val,
                            "ISOweekDied": iteration_frame.loc[iteration_frame["DateDied"]==dt, "ISOweekDied"].iloc[0],
                            "Date": date_val,  # Add Date column for filtering at reporting date
                            "KCOR": Kpool,
                            "KCOR_anchored": Kpool,
                            "anchor_status": "pooled_available_strata",
                            "pool_contributors": ",".join(map(str, sorted(int(a) for a in contributors))),
                            "pool_expected_ages": expected_label,
                            "pool_retained_weight_fraction": float(w_sum / expected_weight),
                            "pool_composition_status": "complete" if set(contributors)==set(expected_ages) else "partial",
                            "CI_lower": CI_lower,
                            "CI_upper": CI_upper,
                            "EnrollmentDate": sheet_name,
                            "YearOfBirth": 0,      # ASMR pooled row
                            "Dose_num": num,
                            "Dose_den": den,
                            "theta_num": np.nan,
                            "theta_den": np.nan,
                            "theta0_status_num": "",
                            "theta0_status_den": "",
                            "hazard_num": np.nan,  # Pooled ASMR has no per-dose hazards
                            "cum_hazard_num": np.nan,  # Pooled ASMR has no per-dose cumulative hazards
                            "adj_cum_hazard_num": np.nan,  # Pooled ASMR has no per-dose adjusted cumulative hazards
                            "hazard_den": np.nan,
                            "cum_hazard_den": np.nan,
                            "adj_cum_hazard_den": np.nan,
                            "t": np.nan,  # Use t_num (same as t_den)
                            "abnormal_fit": abnormal_fit_pooled_value
                        }
                        pooled_rows.append(asmr_row)
                    else:
                        pooled_rows.append(unavailable_pool(dt, "pooled_no_valid_value"))
                else:
                    pooled_rows.append(unavailable_pool(dt, "pooled_no_valid_value"))

    # -------- All Ages ASMR rows (YearOfBirth = -3) --------
    # Pool KCOR values from individual birth years using ASMR (expected-deaths) weights
    # This is different from -2 All Ages which aggregates raw data first
    # Uses the same weights as ASMR pooling but pools all individual birth years
    all_ages_asmr_rows = []
    mc_id_values_asmr = mc_id_values

    dose_pairs_asmr = get_dose_pairs(sheet_name)
    for num, den in dose_pairs_asmr:
        # Process each mc_id separately in MC mode
        for mc_id_val_asmr in mc_id_values_asmr:
            df_for_iteration_asmr=iteration_frames[mc_id_val_asmr]
            if df_for_iteration_asmr.empty:
                continue
            weights_asmr=_asmr_weights_for(sheet_name,mc_id_val_asmr,num,den)
            all_dates_asmr=sorted(df_for_iteration_asmr.DateDied.unique())
            
            # Per-age anchors at t0 for this (num,den) and iteration
            anchors_asmr = {}
            for yob, g_age in df_for_iteration_asmr.groupby("YearOfBirth", sort=False):
                # Skip special ages (0=ASMR, -1=unknown, -2=aggregated all ages, -3=all ages ASMR)
                if yob <= 0:
                    continue
                gvn = g_age[g_age["Dose"] == num].sort_values("DateDied")
                gdn = g_age[g_age["Dose"] == den].sort_values("DateDied")
                if gvn.empty or gdn.empty:
                    continue
                t0_idx = KCOR_NORMALIZATION_WEEKS_EFFECTIVE if len(gvn) > KCOR_NORMALIZATION_WEEKS_EFFECTIVE and len(gdn) > KCOR_NORMALIZATION_WEEKS_EFFECTIVE else 0
                c1 = gvn["CH"].iloc[t0_idx]
                c0 = gdn["CH"].iloc[t0_idx]
                ratio = _finite_hazard_ratio(c1,c0)
                if np.isfinite(ratio) and ratio > 0:
                    anchors_asmr[yob] = ratio

            for dt in all_dates_asmr:
                logs_asmr, wts_asmr = [], []
                contributors_asmr = []
                for yob, g_age in df_for_iteration_asmr.groupby("YearOfBirth", sort=False):
                    # Skip special ages
                    if yob <= 0:
                        continue
                    if yob not in anchors_asmr:
                        continue
                    gv = g_age[(g_age["Dose"]==num) & (g_age["DateDied"]==dt)]
                    gu = g_age[(g_age["Dose"]==den) & (g_age["DateDied"]==dt)]
                    if gv.empty or gu.empty:
                        continue
                    # Take first occurrence if multiple rows per date
                    gv = gv.iloc[[0]]
                    gu = gu.iloc[[0]]
                    denom_ch = gu["CH"].values[0]
                    k = _finite_hazard_ratio(gv["CH"].values[0],denom_ch)
                    k0 = anchors_asmr[yob]
                    kstar = _finite_hazard_ratio(k,k0)
                    if not (np.isfinite(kstar) and kstar>=0):
                        continue
                    logs_asmr.append(np.log(kstar) if kstar>0 else -np.inf)
                    wts_asmr.append(weights_asmr.get(yob, 0.0))
                    contributors_asmr.append(yob)

                # Pool only over valid, finite entries; ignore NaNs/inf entirely
                if logs_asmr and sum(wts_asmr) > 0:
                    logs_arr_asmr = np.array(logs_asmr, dtype=float)
                    wts_arr_asmr = np.array(wts_asmr, dtype=float)
                    valid_mask_asmr = (np.isfinite(logs_arr_asmr) | np.isneginf(logs_arr_asmr)) & (wts_arr_asmr > 0)
                    if np.any(valid_mask_asmr):
                        logs_arr_asmr = logs_arr_asmr[valid_mask_asmr]
                        wts_arr_asmr = wts_arr_asmr[valid_mask_asmr]
                        contributors_asmr = np.asarray(contributors_asmr)[valid_mask_asmr].tolist()
                        # Re-normalize weights among valid ages to avoid implicit down-weighting
                        w_sum_asmr = wts_arr_asmr.sum()
                        if w_sum_asmr <= 0:
                            continue
                        logK_asmr = np.average(logs_arr_asmr, weights=wts_arr_asmr)
                        with np.errstate(over="ignore", under="ignore"):
                            Kpool_asmr = float(np.exp(logK_asmr))
                        if not np.isfinite(Kpool_asmr) or (Kpool_asmr == 0 and not np.isneginf(logs_arr_asmr).any()):
                            continue
                    else:
                        continue
                else:
                    continue
                
                CI_lower_asmr = CI_upper_asmr = np.nan

                abnormal_fit_pooled_value_asmr = contributor_flag(contributors_asmr, num, den, dt, mc_id_val_asmr) or ""
                
                date_val_asmr = pd.to_datetime(dt).date()
                all_ages_asmr_rows.append({
                    "mc_id": mc_id_val_asmr,
                    "ISOweekDied": df_for_iteration_asmr.loc[df_for_iteration_asmr["DateDied"]==dt, "ISOweekDied"].iloc[0],
                    "Date": date_val_asmr,
                    "KCOR": Kpool_asmr,
                    "CI_lower": CI_lower_asmr,
                    "CI_upper": CI_upper_asmr,
                    "EnrollmentDate": sheet_name,
                    "YearOfBirth": -3,      # All Ages ASMR pooled row
                    "Dose_num": num,
                    "Dose_den": den,
                    "theta_num": np.nan,
                    "theta_den": np.nan,
                    "theta0_status_num": "",
                    "theta0_status_den": "",
                    "CH_num": np.nan,  # Pooled All Ages ASMR has no per-dose CH
                    "CH_den": np.nan,
                    "hazard_num": np.nan,
                    "hazard_den": np.nan,
                    "hazard_adj_num": np.nan,
                    "hazard_adj_den": np.nan,
                    "t": np.nan,
                    "abnormal_fit": abnormal_fit_pooled_value_asmr
                })

    # -------- All Ages rows (YearOfBirth = -2) --------
    # Aggregate all ages together as a single cohort (no age grouping)
    # This is different from ASMR pooling which weights across age groups
    all_ages_rows = []
    df_sorted = df.sort_values("DateDied")
    all_ages_agg = df_sorted[df_sorted["YearOfBirth"] == -2].copy()
    if not all_ages_agg.empty:
        dedupe_cols = ["Dose", "DateDied"]
        if MONTE_CARLO_MODE and "mc_id" in all_ages_agg.columns:
            dedupe_cols = ["mc_id"] + dedupe_cols
        all_ages_agg = all_ages_agg.drop_duplicates(subset=dedupe_cols, keep="first")

    if kcor6_params_map is not None:
        # The ordinary normalization already processes the all-ages cohort
        # (and each Monte Carlo draw separately), including the optional
        # nonlinear survivor correction. Report that trajectory directly.
        # A second gamma inversion here would discard the wave correction.
        required = {"hazard_adj", "CH", "CH_actual"}
        if not all_ages_agg.empty and not required.issubset(all_ages_agg.columns):
            raise ValueError("all-ages report requires the normalized cumulative-hazard trajectory")
    else:
        # Legacy path: slope-based hazard normalization for all-ages cohort (used in SA mode + KCOR6 rollback)
        def apply_slope8_norm_all_ages(row):
            """Apply slope-based normalization to all-ages cohort using parameters from slope6_params_map."""
            if slope6_params_map is None:
                return row["hazard_raw"]

            params = slope6_params_map.get((sheet_name, -2, int(row["Dose"])), None)
            if params is None:
                params = slope6_params_map.get((sheet_name, -2, row["Dose"]), None)

            if params is None or not isinstance(params, dict) or params.get("mode") == "none":
                return row["hazard_raw"]

            mode = params.get("mode", "linear")

            if mode == "slope8":
                # C term excluded so adjustment is 1 at s=0
                ka = params.get("ka", 0.0)
                kb = params.get("kb", 0.0)
                tau = params.get("tau", 1.0)
                s = row["t"]
                if not np.isfinite(tau) or tau <= EPS:
                    tau = 1.0
                norm_factor = np.exp(-kb * s - (ka - kb) * tau * (1.0 - np.exp(-s / (tau + EPS))))
                if not np.isfinite(norm_factor):
                    norm_factor = 1.0
                return row["hazard_raw"] * norm_factor
            elif mode == "linear":
                b = params.get("b", 0.0)
                t_mean = params.get("t_mean", 0.0)
                t_c = row["t"] - t_mean
                return row["hazard_raw"] * np.exp(-b * t_c)
            else:
                return row["hazard_raw"]

        all_ages_agg["hazard_adj"] = all_ages_agg.apply(apply_slope8_norm_all_ages, axis=1)
        all_ages_agg["hazard_adj"] = np.clip(all_ages_agg["hazard_adj"].to_numpy(dtype=float), 0.0, None)
        # In MC mode, group by mc_id as well for cumsum
        groupby_for_ch_actual = ["Dose"]
        if MONTE_CARLO_MODE and "mc_id" in all_ages_agg.columns:
            groupby_for_ch_actual = ["mc_id", "Dose"]
        all_ages_agg["CH_actual"] = all_ages_agg.groupby(groupby_for_ch_actual)["MR_adj"].cumsum()

        # Add slope and scale_factor for consistency (using parameters from slope6_params_map)
        def get_slope_for_all_ages(row):
            if slope6_params_map is None:
                return 0.0
            params = slope6_params_map.get((sheet_name, -2, int(row["Dose"])), None)
            if params is None:
                params = slope6_params_map.get((sheet_name, -2, row["Dose"]), None)
            if params is None or not isinstance(params, dict):
                return 0.0
            mode = params.get("mode", "none")
            if mode == "slope8":
                return params.get("b_original", 0.0)
            if mode == "linear":
                return params.get("b", 0.0)
            return 0.0

        def get_scale_factor_for_all_ages(row):
            if slope6_params_map is None:
                return 1.0
            params = slope6_params_map.get((sheet_name, -2, int(row["Dose"])), None)
            if params is None:
                params = slope6_params_map.get((sheet_name, -2, row["Dose"]), None)
            if params is None or not isinstance(params, dict):
                return 1.0
            mode = params.get("mode", "none")
            s = row["t"]
            if mode == "slope8":
                ka = params.get("ka", 0.0)
                kb = params.get("kb", 0.0)
                tau = params.get("tau", 1.0)
                if not np.isfinite(tau) or tau <= EPS:
                    tau = 1.0
                norm_factor = np.exp(-kb * s - (ka - kb) * tau * (1.0 - np.exp(-s / (tau + EPS))))
                return norm_factor if np.isfinite(norm_factor) else 1.0
            if mode == "linear":
                b = params.get("b", 0.0)
                t_mean = params.get("t_mean", 0.0)
                t_c = s - t_mean
                return np.exp(-b * t_c) if np.isfinite(b) else 1.0
            return 1.0

        all_ages_agg["slope"] = all_ages_agg.apply(get_slope_for_all_ages, axis=1)
        all_ages_agg["scale_factor"] = all_ages_agg.apply(get_scale_factor_for_all_ages, axis=1)

        # Legacy CH from slope-normalized hazards (skip-week rule)
        # In MC mode, group by mc_id as well for cumsum
        groupby_for_ch_legacy = ["Dose"]
        if MONTE_CARLO_MODE and "mc_id" in all_ages_agg.columns:
            groupby_for_ch_legacy = ["mc_id", "Dose"]
        all_ages_agg["hazard_eff"] = np.where(all_ages_agg["t"] >= float(DYNAMIC_HVE_SKIP_WEEKS), all_ages_agg["hazard_adj"], 0.0)
        all_ages_agg["CH"] = all_ages_agg.groupby(groupby_for_ch_legacy)["hazard_eff"].cumsum()

    # hazard_eff is needed for downstream cumhaz consistency and some debug sheets
    if "hazard_eff" not in all_ages_agg.columns:
        all_ages_agg["hazard_eff"] = np.where(all_ages_agg["t"] >= float(DYNAMIC_HVE_SKIP_WEEKS), all_ages_agg["hazard_adj"], 0.0)
    # In MC mode, group by mc_id as well for cumsum operations
    groupby_for_cumsum = ["Dose"]
    if MONTE_CARLO_MODE and "mc_id" in all_ages_agg.columns:
        groupby_for_cumsum = ["mc_id", "Dose"]
    all_ages_agg["cumPT"] = all_ages_agg.groupby(groupby_for_cumsum)["PT"].cumsum()
    all_ages_agg["cumD_adj"] = all_ages_agg["CH"] * all_ages_agg["cumPT"]
    all_ages_agg["cumD_unadj"] = all_ages_agg.groupby(groupby_for_cumsum)["Dead"].cumsum()
    
    # Now compute KCOR for all-ages aggregated data
    dose_pairs = get_dose_pairs(sheet_name)
    # CRITICAL FIX: In Monte Carlo mode, process each mc_id separately for All Ages
    mc_id_values_all_ages = [None]
    if MONTE_CARLO_MODE and "mc_id" in all_ages_agg.columns:
        mc_id_values_all_ages = sorted(all_ages_agg["mc_id"].dropna().unique().tolist())
        if not mc_id_values_all_ages:
            mc_id_values_all_ages = [None]
    
    for mc_id_all_ages_val in mc_id_values_all_ages:
        for num, den in dose_pairs:
            # Apply debug dose pair filter
            if DEBUG_DOSE_PAIR_ONLY and (num, den) != DEBUG_DOSE_PAIR_ONLY:
                continue
                
            # Filter by dose and mc_id (if in Monte Carlo mode)
            gv_all = all_ages_agg[all_ages_agg["Dose"] == num].sort_values("DateDied")
            gu_all = all_ages_agg[all_ages_agg["Dose"] == den].sort_values("DateDied")
            if MONTE_CARLO_MODE and mc_id_all_ages_val is not None and "mc_id" in all_ages_agg.columns:
                gv_all = gv_all[gv_all["mc_id"] == mc_id_all_ages_val]
                gu_all = gu_all[gu_all["mc_id"] == mc_id_all_ages_val]
            
            if gv_all.empty or gu_all.empty:
                continue
            
            # Merge numerator and denominator
            # Include mc_id in merge if present (Monte Carlo mode)
            merge_cols_gv = ["DateDied", "ISOweekDied", "MR", "MR_adj", "CH", "CH_actual", "cumD_adj", "cumD_unadj", 
                             "hazard_raw", "slope", "scale_factor", "MR_smooth", "t", "Alive", "Dead", "PT"]
            merge_cols_gu = ["DateDied", "ISOweekDied", "MR", "MR_adj", "CH", "CH_actual", "cumD_adj", "cumD_unadj",
                             "hazard_raw", "slope", "scale_factor", "MR_smooth", "t", "Alive", "Dead", "PT"]
            merge_on = ["DateDied"]
            if MONTE_CARLO_MODE and "mc_id" in gv_all.columns and "mc_id" in gu_all.columns:
                merge_cols_gv = ["mc_id"] + merge_cols_gv
                merge_cols_gu = ["mc_id"] + merge_cols_gu
                merge_on = ["mc_id", "DateDied"]
            merged_all = pd.merge(
                gv_all[merge_cols_gv],
                gu_all[merge_cols_gu],
                on=merge_on, suffixes=("_num", "_den"), how="inner"
            ).sort_values(["DateDied"] + (["mc_id"] if "mc_id" in merge_on else []))
            
            if merged_all.empty:
                continue
            
            merged_all = merged_all.reset_index(drop=True).copy(deep=True)
            
            _set_kcor_reference(merged_all)
            merged_all["CI_lower"] = np.nan
            merged_all["CI_upper"] = np.nan

            # Check if either numerator or denominator cohort had abnormal fit (for all-ages)
            abnormal_fit_all_ages = False
            if slope6_params_map is not None:
                prefix = (sheet_name, int(mc_id_all_ages_val)) if MONTE_CARLO_MODE and mc_id_all_ages_val is not None else (sheet_name,)
                params_num_all = slope6_params_map.get((*prefix, -2, int(num)), {})
                params_den_all = slope6_params_map.get((*prefix, -2, int(den)), {})
                if isinstance(params_num_all, dict):
                    abnormal_fit_all_ages = abnormal_fit_all_ages or params_num_all.get("abnormal_fit", False)
                if isinstance(params_den_all, dict):
                    abnormal_fit_all_ages = abnormal_fit_all_ages or params_den_all.get("abnormal_fit", False)
            # Set abnormal_fit: blank if normal fit, True if abnormal
            abnormal_fit_all_ages_value = True if abnormal_fit_all_ages else ""
            
            # Extract theta_num and theta_den from KCOR6 params map for all-ages
            # In Monte Carlo mode, include mc_id in the lookup key
            theta_num_all = np.nan
            theta_den_all = np.nan
            theta0_status_num_all = ""
            theta0_status_den_all = ""
            if kcor6_params_map is not None:
                if MONTE_CARLO_MODE and mc_id_all_ages_val is not None:
                    params_num_all_kcor6 = kcor6_params_map.get((sheet_name, int(mc_id_all_ages_val), -2, int(num)), {})
                    params_den_all_kcor6 = kcor6_params_map.get((sheet_name, int(mc_id_all_ages_val), -2, int(den)), {})
                else:
                    params_num_all_kcor6 = kcor6_params_map.get((sheet_name, -2, int(num)), {})
                    params_den_all_kcor6 = kcor6_params_map.get((sheet_name, -2, int(den)), {})
                if isinstance(params_num_all_kcor6, dict):
                    theta_num_val = params_num_all_kcor6.get("theta_hat", np.nan)
                    if np.isfinite(theta_num_val):
                        theta_num_all = float(theta_num_val)
                    theta0_status_num_all = str(params_num_all_kcor6.get("theta0_status", "") or "")
                if isinstance(params_den_all_kcor6, dict):
                    theta_den_val = params_den_all_kcor6.get("theta_hat", np.nan)
                    if np.isfinite(theta_den_val):
                        theta_den_all = float(theta_den_val)
                    theta0_status_den_all = str(params_den_all_kcor6.get("theta0_status", "") or "")
            
            # Build output rows for all-ages: hazard, cum_hazard, adj_cum_hazard
            # Preserve mc_id from merged data if present
            for _, row in merged_all.iterrows():
                mc_id_val = None
                if MONTE_CARLO_MODE and "mc_id" in row:
                    mc_id_val = row["mc_id"]
                elif MONTE_CARLO_MODE:
                    # Fallback: use iteration_number parameter if available
                    if iteration_number is not None:
                        try:
                            mc_id_val = int(iteration_number)
                        except (ValueError, TypeError):
                            mc_id_val = None
                    elif sheet_name.isdigit():
                        mc_id_val = int(sheet_name)
                # Extract Date from DateDied (which should be in merged_all)
                date_val = row["DateDied"].date() if hasattr(row["DateDied"], 'date') else pd.to_datetime(row["DateDied"]).date()
                all_ages_rows.append({
                "mc_id": mc_id_val,
                "ISOweekDied": row["ISOweekDied_num"],
                "Date": date_val,  # Add Date column for filtering at reporting date
                "KCOR": row["KCOR"],
                "KCOR_unanchored": row["KCOR_unanchored"],
                "KCOR_anchored": row["KCOR_anchored"],
                "anchor_status": row["anchor_status"],
                "anchor_date": row["anchor_date"],
                "anchor_ratio": row["anchor_ratio"],
                "CI_lower": row["CI_lower"],
                "CI_upper": row["CI_upper"],
                "EnrollmentDate": sheet_name,
                "YearOfBirth": -2,  # -2 = all ages aggregated
                "Dose_num": num,
                "Dose_den": den,
                "theta_num": theta_num_all,
                "theta_den": theta_den_all,
                "theta0_status_num": theta0_status_num_all,
                "theta0_status_den": theta0_status_den_all,
                "hazard_num": row["hazard_raw_num"],
                "cum_hazard_num": row["CH_actual_num"],  # cum_hazard_num = raw cumulative hazard
                "adj_cum_hazard_num": row["CH_num"],  # adj_cum_hazard_num = adjusted cumulative hazard
                "hazard_den": row["hazard_raw_den"],
                "cum_hazard_den": row["CH_actual_den"],  # cum_hazard_den = raw cumulative hazard
                "adj_cum_hazard_den": row["CH_den"],  # adj_cum_hazard_den = adjusted cumulative hazard
                "t": row["t_num"],  # Use t_num (same as t_den)
                "abnormal_fit": abnormal_fit_all_ages_value
            })

    if out_rows or pooled_rows or all_ages_rows:
        # Note: all_ages_asmr_rows (YearOfBirth = -3) are computed but not included in output
        combined = pd.concat(out_rows + [pd.DataFrame(pooled_rows)] + [pd.DataFrame(all_ages_rows)], ignore_index=True)
        
        # STANDARD COLUMN FORMAT: Use Czech format consistently for all datasets
        # Clean up any merge suffixes that might have been left behind
        # Remove any columns with suffixes like _num, _den, _X, _y that shouldn't be in final output
        # Keep standard columns: Dose_num, Dose_den, theta_num, theta_den, hazard_num, hazard_den,
        # cum_hazard_num, cum_hazard_den, adj_cum_hazard_num, adj_cum_hazard_den
        cols_to_drop = [c for c in combined.columns if any(c.endswith(suffix) for suffix in ["_num", "_den", "_X", "_y", "_M", "_P"]) 
                       and c not in ["Dose_num", "Dose_den", "theta_num", "theta_den", "theta0_status_num", "theta0_status_den",
                                    "hazard_num", "hazard_den", "cum_hazard_num", "cum_hazard_den",
                                    "adj_cum_hazard_num", "adj_cum_hazard_den"]]
        for col in cols_to_drop:
            if col in combined.columns:
                combined.drop(columns=[col], inplace=True)
        
        # Ensure ISOweekDied is clean (no suffixes)
        if "ISOweekDied_num" in combined.columns and "ISOweekDied" not in combined.columns:
            combined.rename(columns={"ISOweekDied_num": "ISOweekDied"}, inplace=True)
        if "ISOweekDied_den" in combined.columns:
            combined.drop(columns=["ISOweekDied_den"], inplace=True)
        if "ISOweekDied_X" in combined.columns and "ISOweekDied" not in combined.columns:
            combined.rename(columns={"ISOweekDied_X": "ISOweekDied"}, inplace=True)
        if "ISOweekDied_y" in combined.columns:
            combined.drop(columns=["ISOweekDied_y"], inplace=True)
        
        # Ensure Date column exists and is clean
        if "DateDied" in combined.columns and "Date" not in combined.columns:
            combined.rename(columns={"DateDied": "Date"}, inplace=True)
        if "Date_num" in combined.columns and "Date" not in combined.columns:
            combined.rename(columns={"Date_num": "Date"}, inplace=True)
        if "Date_den" in combined.columns:
            combined.drop(columns=["Date_den"], inplace=True)
        
        # STANDARD COLUMN ORDER: Date first, mc_id last
        standard_columns = [
            "Date", "ISOweekDied", "KCOR", "CI_lower", "CI_upper",
            "KCOR_unanchored", "KCOR_anchored", "anchor_status", "anchor_date", "anchor_ratio",
            "pool_contributors", "pool_expected_ages", "pool_retained_weight_fraction", "pool_composition_status",
            "EnrollmentDate", "YearOfBirth", "Dose_num", "Dose_den",
            "theta_num", "theta_den", "theta0_status_num", "theta0_status_den",
            "hazard_num", "cum_hazard_num", "adj_cum_hazard_num", "t",
            "hazard_den", "cum_hazard_den", "adj_cum_hazard_den",
            "abnormal_fit", "mc_id"
        ]
        
        # Only include standard columns that exist in the data
        existing_standard_cols = [c for c in standard_columns if c in combined.columns]
        # Drop any non-standard columns to ensure consistency
        combined = combined[existing_standard_cols].copy()
        
        return combined
    return pd.DataFrame(columns=[
        "Date", "ISOweekDied", "KCOR", "CI_lower", "CI_upper",
            "KCOR_unanchored", "KCOR_anchored", "anchor_status", "anchor_date", "anchor_ratio",
        "EnrollmentDate", "YearOfBirth", "Dose_num", "Dose_den",
        "theta_num", "theta_den", "theta0_status_num", "theta0_status_den",
        "hazard_num", "cum_hazard_num", "adj_cum_hazard_num", "t",
        "hazard_den", "cum_hazard_den", "adj_cum_hazard_den",
        "abnormal_fit", "mc_id"
    ])

def build_kcor_o_rows(df, sheet_name):
    """Compute KCOR_o based on death-based slope adjustment and cumulative adjusted deaths.
    
    Steps:
      1) Compute death-based slopes via lookup windows.
      2) Adjust weekly deaths using multiplicative slope removal anchored at week KCOR_NORMALIZATION_WEEKS.
      3) Compute cumulative adjusted deaths per (YearOfBirth, Dose).
      4) For each dose pair and age, compute the ratio of cumulative deaths, then normalize by its
         value at week KCOR_NORMALIZATION_WEEKS to make it 1 at that anchor week.
    """
    # Compute death-based slopes
    death_slopes = compute_death_slopes_lookup(df, sheet_name)
    
    # Time index already exists; ensure sorting
    df = df.sort_values(["YearOfBirth","Dose","DateDied"]).copy()
    
    # Apply slope correction to weekly deaths using death-based slopes
    def apply_death_slope(row):
        b = death_slopes.get((row["YearOfBirth"], row["Dose"]), 0.0)
        # Anchor slope normalization at enrollment week (t0 = 0)
        scale = safe_exp(-np.clip(b, -10.0, 10.0) * row["t"])
        return row["Dead"] * scale
    df["Dead_adj_o"] = df.apply(apply_death_slope, axis=1)
    
    # Cumulative adjusted deaths per group
    # In MC mode, group by mc_id as well to preserve separate iterations
    groupby_cols_o = ["YearOfBirth","Dose"]
    if MONTE_CARLO_MODE and "mc_id" in df.columns:
        groupby_cols_o = ["mc_id"] + groupby_cols_o
    df["cumD_o"] = df.groupby(groupby_cols_o)['Dead_adj_o'].cumsum()
    
    out_rows = []
    # In MC mode, group by mc_id as well
    by_age_dose = {(y,d): g.sort_values("DateDied") for (y,d), g in df.groupby(groupby_cols_o, sort=False)}
    dose_pairs = get_dose_pairs(sheet_name)
    for yob in [y for y in df["YearOfBirth"].unique() if y != -2]:
        for num, den in dose_pairs:
            # In MC mode, need to process each mc_id separately
            mc_id_values_o = [None]
            if MONTE_CARLO_MODE and "mc_id" in df.columns:
                mc_id_values_o = sorted(df["mc_id"].dropna().unique().tolist())
                if not mc_id_values_o:
                    mc_id_values_o = [None]
            
            for mc_id_val_o in mc_id_values_o:
                # Get the right group key
                if mc_id_val_o is not None:
                    key_v = (mc_id_val_o, yob, num)
                    key_u = (mc_id_val_o, yob, den)
                else:
                    key_v = (yob, num)
                    key_u = (yob, den)
                
                gv = by_age_dose.get(key_v)
                gu = by_age_dose.get(key_u)
                if gv is None or gu is None:
                    continue
                
                # Include mc_id in drop_duplicates and merge if present
                base_cols_gv = ["DateDied","ISOweekDied","cumD_o"]
                base_cols_gu = ["DateDied","ISOweekDied","cumD_o"]
                drop_dup_cols = ["DateDied"]
                merge_on_cols = ["DateDied"]
                if MONTE_CARLO_MODE and "mc_id" in gv.columns and "mc_id" in gu.columns:
                    base_cols_gv = ["mc_id"] + base_cols_gv
                    base_cols_gu = ["mc_id"] + base_cols_gu
                    drop_dup_cols = ["mc_id", "DateDied"]
                    merge_on_cols = ["mc_id", "DateDied"]
                
                gv_unique = gv[base_cols_gv].drop_duplicates(subset=drop_dup_cols, keep="first")
                gu_unique = gu[base_cols_gu].drop_duplicates(subset=drop_dup_cols, keep="first")
                merged = pd.merge(gv_unique, gu_unique, on=merge_on_cols, suffixes=("_num","_den"), how="inner").sort_values(["DateDied"] + (["mc_id"] if "mc_id" in merge_on_cols else []))
                if merged.empty:
                    continue
                # Raw ratio of cumulative adjusted deaths
                valid = merged["cumD_o_den"] > EPS
                merged["K_raw_o"] = np.where(valid, merged["cumD_o_num"] / merged["cumD_o_den"], np.nan)
                reference = _parse_enrollment_date(sheet_name) + pd.Timedelta(weeks=KCOR_NORMALIZATION_WEEKS_EFFECTIVE)
                ref = merged.loc[pd.to_datetime(merged.DateDied).eq(reference),"K_raw_o"]
                k0 = float(ref.iloc[0]) if len(ref)==1 else np.nan
                merged["KCOR_o"] = _finite_hazard_ratio(merged["K_raw_o"], k0) if anchor_status == "ok" else np.nan
                out_cols = ["DateDied","ISOweekDied_num","KCOR_o"]
                if MONTE_CARLO_MODE and "mc_id" in merged.columns:
                    out_cols = ["mc_id"] + out_cols
                out = merged[out_cols].copy()
                out["EnrollmentDate"] = sheet_name
                out["YearOfBirth"] = yob
                out["Dose_num"] = num
                out["Dose_den"] = den
                out.rename(columns={"ISOweekDied_num":"ISOweekDied","DateDied":"Date"}, inplace=True)
                out["Date"] = pd.to_datetime(out["Date"]).apply(lambda x: x.date())
                out_rows.append(out)
    if out_rows:
        return pd.concat(out_rows, ignore_index=True)
    return pd.DataFrame(columns=["EnrollmentDate","ISOweekDied","Date","YearOfBirth","Dose_num","Dose_den","KCOR_o"])


def build_theta0_diagnostics_rows(kcor6_params_map):
    """Build one theta0 diagnostics row per cohort key in kcor6_params_map."""
    if not isinstance(kcor6_params_map, dict) or not kcor6_params_map:
        base_cols = [
            "EnrollmentDate", "YearOfBirth", "Dose", "k_hat", "theta0_init", "theta0_hat",
            "n_quiet_bins", "n_quiet_bins_prewave", "n_iter",
            "delta_negative", "delta_raw_scale", "sampling_flag", "sampling_min_tail", "sampling_threshold", "sampling_n", "sampling_pearson_sum", "legacy_relative_error_flag", "theta_hit_bound", "status", "quiet_window_start", "quiet_window_end",
            "fit_residual_max", "fit_residual_rms",
            "h_obs_quiet_slope", "h_obs_first4_mean", "h_obs_last4_mean",
            "h_obs_first4_vs_last4_ratio", "quiet_window_duration_weeks",
            "k_hat_first4", "k_hat_last4", "k_hat_vs_dose0_ratio", "near_tied_theta", "near_tied_relative_loss"
        ]
        return pd.DataFrame(columns=base_cols)

    def _as_float(v):
        try:
            fv = float(v)
            return fv if np.isfinite(fv) else np.nan
        except Exception:
            return np.nan

    def _as_int(v, default=0):
        try:
            return int(v)
        except Exception:
            return int(default)

    rows = []
    max_waves = 0
    has_mc_id = False

    for key, params in kcor6_params_map.items():
        if not isinstance(params, dict):
            continue
        enrollment = None
        mc_id = None
        yob = None
        dose = None
        if isinstance(key, tuple):
            if len(key) == 4:
                enrollment, mc_id, yob, dose = key
                has_mc_id = True
            elif len(key) == 3:
                enrollment, yob, dose = key
            else:
                continue
        else:
            continue

        delta_raw_values = params.get("delta_raw_values", [])
        delta_applied_values = params.get("delta_applied_values", [])
        if not isinstance(delta_raw_values, (list, tuple, np.ndarray)):
            delta_raw_values = []
        if not isinstance(delta_applied_values, (list, tuple, np.ndarray)):
            delta_applied_values = []
        max_waves = max(max_waves, len(delta_raw_values), len(delta_applied_values))

        row = {
            "EnrollmentDate": str(enrollment),
            "YearOfBirth": _as_int(yob, default=-1),
            "Dose": _as_int(dose, default=-1),
            "k_hat": _as_float(params.get("k_hat", np.nan)),
            "theta0_init": _as_float(params.get("theta0_init", np.nan)),
            "gap_seed_status": params.get("gap_seed_status", "not_assessed"),
            "seed_theta_hit_bound": params.get("seed_theta_hit_bound"),
            "seed_baseline_hit_bound": params.get("seed_baseline_hit_bound"),
            "theta0_hat": _as_float(params.get("theta0_hat", params.get("theta_hat", np.nan))),
            "n_quiet_bins": _as_int(params.get("n_quiet_bins", params.get("n_obs", 0)), default=0),
            "n_quiet_bins_prewave": _as_int(params.get("n_quiet_bins_prewave", 0), default=0),
            "n_iter": _as_int(params.get("n_iter", params.get("n_iterations", 0)), default=0),
            "delta_negative": bool(params.get("delta_negative", False)),
            "delta_raw_scale": str(params.get("delta_raw_scale", "baseline_exposure")),
            "theta_fit_status": params.get("theta_fit_status", ""),
            "profile_unresolved_candidates": _as_int(params.get("profile_unresolved_candidates", 0)),
            "near_tied_theta": _as_float(params.get("near_tied_theta")),
            "near_tied_relative_loss": _as_float(params.get("near_tied_relative_loss")),
            "sampling_flag": params.get("sampling_diagnostic", {}).get("sampling_flag", None),
            "sampling_min_tail": params.get("sampling_diagnostic", {}).get("sampling_min_tail", np.nan),
            "sampling_threshold": params.get("sampling_diagnostic", {}).get("sampling_threshold", np.nan),
            "sampling_n": params.get("sampling_diagnostic", {}).get("sampling_n", 0),
            "sampling_pearson_sum": params.get("sampling_diagnostic", {}).get("sampling_pearson_sum", np.nan),
            "legacy_relative_error_flag": params.get("sampling_diagnostic", {}).get("legacy_relative_error_flag", None),
            "theta_hit_bound": bool(params.get("theta_hit_bound", False)),
            "status": str(params.get("theta0_status", "") or ""),
            "quiet_window_start": _as_float(params.get("quiet_window_start", np.nan)),
            "quiet_window_end": _as_float(params.get("quiet_window_end", np.nan)),
            "fit_residual_max": _as_float(params.get("fit_residual_max", np.nan)),
            "fit_residual_rms": _as_float(params.get("fit_residual_rms", params.get("rmse_Hobs", np.nan))),
            "h_obs_quiet_slope": _as_float(params.get("h_obs_quiet_slope", np.nan)),
            "h_obs_first4_mean": _as_float(params.get("h_obs_first4_mean", np.nan)),
            "h_obs_last4_mean": _as_float(params.get("h_obs_last4_mean", np.nan)),
            "h_obs_first4_vs_last4_ratio": _as_float(params.get("h_obs_first4_vs_last4_ratio", np.nan)),
            "quiet_window_duration_weeks": _as_float(params.get("quiet_window_duration_weeks", np.nan)),
            "k_hat_first4": _as_float(params.get("k_hat_first4", np.nan)),
            "k_hat_last4": _as_float(params.get("k_hat_last4", np.nan)),
        }
        if mc_id is not None:
            row["mc_id"] = _as_int(mc_id, default=-1)

        for idx, val in enumerate(delta_raw_values, start=1):
            row[f"delta_raw_{idx}"] = _as_float(val)
        for idx, val in enumerate(delta_applied_values, start=1):
            row[f"delta_applied_{idx}"] = _as_float(val)
        rows.append(row)

    if not rows:
        base_cols = [
            "EnrollmentDate", "YearOfBirth", "Dose", "k_hat", "theta0_init", "theta0_hat",
            "n_quiet_bins", "n_quiet_bins_prewave", "n_iter",
            "delta_negative", "delta_raw_scale", "sampling_flag", "sampling_min_tail", "sampling_threshold", "sampling_n", "sampling_pearson_sum", "legacy_relative_error_flag", "theta_hit_bound", "status", "quiet_window_start", "quiet_window_end",
            "fit_residual_max", "fit_residual_rms",
            "h_obs_quiet_slope", "h_obs_first4_mean", "h_obs_last4_mean",
            "h_obs_first4_vs_last4_ratio", "quiet_window_duration_weeks",
            "k_hat_first4", "k_hat_last4", "k_hat_vs_dose0_ratio", "near_tied_theta", "near_tied_relative_loss"
        ]
        if has_mc_id:
            base_cols = ["mc_id"] + base_cols
        return pd.DataFrame(columns=base_cols)

    base_cols = [
        "EnrollmentDate", "YearOfBirth", "Dose", "k_hat", "theta0_init", "theta0_hat",
        "n_quiet_bins", "n_quiet_bins_prewave", "n_iter", "gap_seed_status", "seed_theta_hit_bound", "seed_baseline_hit_bound"
    ]
    wave_cols = []
    for idx in range(1, max_waves + 1):
        wave_cols.extend([f"delta_raw_{idx}", f"delta_applied_{idx}"])
    tail_cols = [
        "delta_negative", "delta_raw_scale", "sampling_flag", "sampling_min_tail", "sampling_threshold", "sampling_n", "sampling_pearson_sum", "legacy_relative_error_flag", "theta_hit_bound", "status", "quiet_window_start", "quiet_window_end",
        "fit_residual_max", "fit_residual_rms",
        "h_obs_quiet_slope", "h_obs_first4_mean", "h_obs_last4_mean",
        "h_obs_first4_vs_last4_ratio", "quiet_window_duration_weeks",
        "k_hat_first4", "k_hat_last4", "k_hat_vs_dose0_ratio", "near_tied_theta", "near_tied_relative_loss"
    ]

    df_diag = pd.DataFrame(rows)
    ref_keys = ["EnrollmentDate", "YearOfBirth"]
    if has_mc_id and "mc_id" in df_diag.columns:
        ref_keys = ["mc_id"] + ref_keys
    ref_dose0 = df_diag[df_diag["Dose"] == 0][ref_keys + ["k_hat"]].copy()
    ref_dose0 = ref_dose0.rename(columns={"k_hat": "k_hat_dose0_ref"})
    if not ref_dose0.empty:
        df_diag = df_diag.merge(ref_dose0, on=ref_keys, how="left")
    else:
        df_diag["k_hat_dose0_ref"] = np.nan
    df_diag["k_hat_vs_dose0_ratio"] = np.where(
        df_diag["Dose"] == 0,
        np.nan,
        df_diag["k_hat"] / df_diag["k_hat_dose0_ref"]
    )
    df_diag.drop(columns=["k_hat_dose0_ref"], inplace=True, errors="ignore")
    if has_mc_id:
        ordered = ["mc_id"] + base_cols + wave_cols + tail_cols
    else:
        ordered = base_cols + wave_cols + tail_cols
    for col in ordered:
        if col not in df_diag.columns:
            df_diag[col] = np.nan
    df_diag = df_diag[ordered].copy()

    sort_cols = ["EnrollmentDate", "YearOfBirth", "Dose"]
    if "mc_id" in df_diag.columns:
        sort_cols = ["mc_id"] + sort_cols
    return df_diag.sort_values(sort_cols).reset_index(drop=True)


def build_kcor_ns_rows(df, sheet_name):
    """Compute KCOR_ns assuming zero slopes for all cohorts (no slope normalization).

    Method:
      - Use raw discrete hazard (hazard_raw) without slope adjustment.
      - Apply the same accumulation start rule (DYNAMIC_HVE_SKIP_WEEKS) as standard KCOR.
      - Compute cumulative raw hazard CH_ns per (YearOfBirth, Dose).
      - For each age and dose pair, compute K_raw_ns = CH_ns_num / CH_ns_den and
        normalize to 1 at week KCOR_NORMALIZATION_WEEKS -> KCOR_ns.
    """
    # Ensure needed columns and sorting; work on a copy to avoid side effects
    df_ns = df.sort_values(["YearOfBirth","Dose","DateDied"]).copy()
    # Accumulation start consistent with main KCOR path, but using hazard_raw
    df_ns["hazard_eff_ns"] = np.where(df_ns["t"] >= float(DYNAMIC_HVE_SKIP_WEEKS), df_ns.get("hazard_raw", np.nan), 0.0)
    # Cumulative raw hazard per cohort/dose
    # In MC mode, group by mc_id as well to preserve separate iterations
    groupby_cols_ns = ["YearOfBirth","Dose"]
    if MONTE_CARLO_MODE and "mc_id" in df_ns.columns:
        groupby_cols_ns = ["mc_id"] + groupby_cols_ns
    for _, g in df_ns.groupby(groupby_cols_ns, sort=False):
        if not _complete_week_history(g["t"]):
            df_ns.loc[g.index, "hazard_eff_ns"] = np.nan
    df_ns["CH_ns"] = df_ns.groupby(groupby_cols_ns)["hazard_eff_ns"].cumsum()

    out_rows = []
    # Dictionary comprehension handles both 2-tuple (non-MC) and 3-tuple (MC) keys
    by_age_dose = {key: g.sort_values("DateDied") for key, g in df_ns.groupby(groupby_cols_ns, sort=False)}
    dose_pairs = get_dose_pairs(sheet_name)
    for yob in [y for y in df_ns["YearOfBirth"].unique() if y != -2 or MONTE_CARLO_MODE]:
        for num, den in dose_pairs:
            # In MC mode, process each mc_id separately
            mc_id_values_ns = [None]
            if MONTE_CARLO_MODE and "mc_id" in df_ns.columns:
                mc_id_values_ns = sorted(df_ns["mc_id"].dropna().unique().tolist())
                if not mc_id_values_ns:
                    mc_id_values_ns = [None]
            
            for mc_id_val_ns in mc_id_values_ns:
                # Get the right group key
                if mc_id_val_ns is not None:
                    key_v = (mc_id_val_ns, yob, num)
                    key_u = (mc_id_val_ns, yob, den)
                else:
                    key_v = (yob, num)
                    key_u = (yob, den)
                
                gv = by_age_dose.get(key_v)
                gu = by_age_dose.get(key_u)
                if gv is None or gu is None:
                    continue
                
                # Include mc_id in drop_duplicates and merge if present
                base_cols_gv = ["DateDied","ISOweekDied","CH_ns","t"]
                base_cols_gu = ["DateDied","ISOweekDied","CH_ns","t"]
                drop_dup_cols = ["DateDied"]
                merge_on_cols = ["DateDied"]
                if MONTE_CARLO_MODE and "mc_id" in gv.columns and "mc_id" in gu.columns:
                    base_cols_gv = ["mc_id"] + base_cols_gv
                    base_cols_gu = ["mc_id"] + base_cols_gu
                    drop_dup_cols = ["mc_id", "DateDied"]
                    merge_on_cols = ["mc_id", "DateDied"]
                
                gv_unique = gv[base_cols_gv].drop_duplicates(subset=drop_dup_cols, keep="first")
                gu_unique = gu[base_cols_gu].drop_duplicates(subset=drop_dup_cols, keep="first")
                merged = pd.merge(gv_unique, gu_unique, on=merge_on_cols, suffixes=("_num","_den"), how="inner").sort_values(["DateDied"] + (["mc_id"] if "mc_id" in merge_on_cols else []))
                if merged.empty:
                    continue
                # Raw ratio of cumulative raw hazards
                merged["K_raw_ns"] = _finite_hazard_ratio(merged["CH_ns_num"], merged["CH_ns_den"])
                # Normalize at anchor index
                ref = merged[(merged.t_num == KCOR_NORMALIZATION_WEEKS_EFFECTIVE) & (merged.t_den == KCOR_NORMALIZATION_WEEKS_EFFECTIVE)]
                k0 = ref["K_raw_ns"].iloc[0] if len(ref) == 1 else np.nan
                if not (np.isfinite(k0) and k0 > 0):
                    k0 = np.nan
                merged["KCOR_ns"] = _finite_hazard_ratio(merged["K_raw_ns"], k0)

                out_cols = ["DateDied","ISOweekDied_num","KCOR_ns"]
                if MONTE_CARLO_MODE and "mc_id" in merged.columns:
                    out_cols = ["mc_id"] + out_cols
                out = merged[out_cols].copy()
                out["EnrollmentDate"] = sheet_name
                out["YearOfBirth"] = yob
                out["Dose_num"] = num
                out["Dose_den"] = den
                out.rename(columns={"ISOweekDied_num":"ISOweekDied","DateDied":"Date"}, inplace=True)
                out["Date"] = pd.to_datetime(out["Date"]).apply(lambda x: x.date())
                out_rows.append(out)

    # MC all-ages histories were prepared from the complete source and were
    # paired above, using the same replicate-specific path as each age.
    if MONTE_CARLO_MODE:
        return pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()

    # -------- All Ages rows (YearOfBirth = -2) for KCOR_ns --------
    # Aggregate all ages together as a single cohort (no age grouping) for non-slope-corrected KCOR
    df_ns_sorted = df_ns.sort_values("DateDied")
    
    # Aggregate across all YearOfBirth values for each Dose and DateDied
    # First aggregate basic counts
    all_ages_agg_ns = df_ns_sorted[_all_age_source_mask(df_ns_sorted)].groupby(["Dose", "DateDied"]).agg({
        "ISOweekDied": "first",
        "Alive": "sum",
        "Dead": "sum",
        "PT": "sum",
        "t": "first"
    }).reset_index()
    
    # Recompute MR from aggregated counts
    all_ages_agg_ns["MR"] = np.where(all_ages_agg_ns["PT"] > 0, all_ages_agg_ns["Dead"] / all_ages_agg_ns["PT"], np.nan)
    
    # Sort and compute time index
    all_ages_agg_ns = all_ages_agg_ns.sort_values(["Dose", "DateDied"])
    
    # Compute hazard_raw from aggregated MR (no slope adjustment for KCOR_ns)
    all_ages_agg_ns["hazard_raw"] = hazard_from_mr(all_ages_agg_ns["MR"])
    
    # Apply accumulation start rule (DYNAMIC_HVE_SKIP_WEEKS)
    all_ages_agg_ns["hazard_eff_ns"] = np.where(all_ages_agg_ns["t"] >= float(DYNAMIC_HVE_SKIP_WEEKS), all_ages_agg_ns["hazard_raw"], 0.0)
    
    # Cumulative raw hazard per dose
    for _, g in all_ages_agg_ns.groupby("Dose", sort=False):
        if not _complete_week_history(g["t"]):
            all_ages_agg_ns.loc[g.index, "hazard_eff_ns"] = np.nan
    all_ages_agg_ns["CH_ns"] = all_ages_agg_ns.groupby("Dose")["hazard_eff_ns"].cumsum()
    
    # Compute KCOR_ns for all-ages aggregated data
    dose_pairs = get_dose_pairs(sheet_name)
    for num, den in dose_pairs:
        gv_all_ns = all_ages_agg_ns[all_ages_agg_ns["Dose"] == num].sort_values("DateDied")
        gu_all_ns = all_ages_agg_ns[all_ages_agg_ns["Dose"] == den].sort_values("DateDied")
        
        if gv_all_ns.empty or gu_all_ns.empty:
            continue
        
        # Merge numerator and denominator
        merged_all_ns = pd.merge(
            gv_all_ns[["DateDied", "ISOweekDied", "CH_ns", "t"]],
            gu_all_ns[["DateDied", "ISOweekDied", "CH_ns", "t"]],
            on="DateDied", suffixes=("_num", "_den"), how="inner"
        ).sort_values("DateDied")
        
        if merged_all_ns.empty:
            continue
        
        # Raw ratio of cumulative raw hazards
        merged_all_ns["K_raw_ns"] = _finite_hazard_ratio(merged_all_ns["CH_ns_num"], merged_all_ns["CH_ns_den"])
        
        # Normalize at anchor index
        ref = merged_all_ns[(merged_all_ns.t_num == KCOR_NORMALIZATION_WEEKS_EFFECTIVE) & (merged_all_ns.t_den == KCOR_NORMALIZATION_WEEKS_EFFECTIVE)]
        k0 = ref["K_raw_ns"].iloc[0] if len(ref) == 1 else np.nan
        if not (np.isfinite(k0) and k0 > 0):
            k0 = np.nan
        merged_all_ns["KCOR_ns"] = _finite_hazard_ratio(merged_all_ns["K_raw_ns"], k0)
        
        # Build output DataFrame for all-ages KCOR_ns (same format as regular age groups)
        out_all = merged_all_ns[["DateDied","ISOweekDied_num","KCOR_ns"]].copy()
        out_all["EnrollmentDate"] = sheet_name
        out_all["YearOfBirth"] = -2  # -2 = all ages aggregated
        out_all["Dose_num"] = num
        out_all["Dose_den"] = den
        out_all.rename(columns={"ISOweekDied_num":"ISOweekDied","DateDied":"Date"}, inplace=True)
        out_all["Date"] = pd.to_datetime(out_all["Date"]).apply(lambda x: x.date())
        out_rows.append(out_all)

    if out_rows:
        return pd.concat(out_rows, ignore_index=True)
    return pd.DataFrame(columns=["EnrollmentDate","ISOweekDied","Date","YearOfBirth","Dose_num","Dose_den","KCOR_ns"])

def build_kcor_o_deaths_details(df, sheet_name, component_breaks=None, rejected_totals=None, weekly_gaps=None, history_reasons=None):
    """For each dose pair and age, output deaths/week, adjusted deaths/week, cumulative adjusted deaths,
    and normalized cumulative ratio (normalized to 1 at week KCOR_NORMALIZATION_WEEKS).

    Columns:
      EnrollmentDate, Date, ISOweekDied, YearOfBirth, Dose_num, Dose_den,
      Dead_num, Dead_adj_num, cumD_num, Dead_den, Dead_adj_den, cumD_den,
      K_raw_o, KCOR_o
    """
    # Compute death-based slopes and adjusted deaths
    death_slopes = compute_death_slopes_lookup(df, sheet_name)
    df = df.sort_values(["YearOfBirth","Dose","DateDied"]).copy()

    def apply_death_slope(row):
        b = death_slopes.get((row["YearOfBirth"], row["Dose"]), 0.0)
        # Anchor slope normalization at enrollment week (t0 = 0)
        scale = safe_exp(-np.clip(b, -10.0, 10.0) * row["t"])
        return row["Dead"] * scale
    df["Dead_adj_o"] = df.apply(apply_death_slope, axis=1)
    enrollment = pd.Timestamp(_parse_enrollment_date(sheet_name))
    df = df.loc[df["DateDied"].ge(enrollment)].copy()
    by_age_dose = {}
    for key, group in df.groupby(["YearOfBirth", "Dose"], sort=False):
        group = group.set_index("DateDied").sort_index()
        calendar = pd.date_range(enrollment, group.index[-1], freq="7D")
        # A repeated week is ambiguous for a series that should already be aggregated.
        group = group.loc[~group.index.duplicated(keep=False)].reindex(calendar)
        week_observed = np.isfinite(group["Dead_adj_o"])
        first_break = (component_breaks or {}).get(key)
        if first_break is not None:
            if key in (rejected_totals or {}):
                unsupported = group.index >= first_break
            else:
                unsupported = group.index.isin((weekly_gaps or {}).get(key, ()))
            week_observed &= ~unsupported
            group.loc[unsupported, ["Dead", "Dead_adj_o"]] = np.nan
        complete = week_observed.cummin()
        if first_break is not None:
            complete &= group.index < first_break
        group["cumD_o"] = group["Dead_adj_o"].cumsum().where(complete)
        group["week_observed"] = week_observed
        reason = "invalid_aggregate_counts" if key in (rejected_totals or {}) else "missing_week_history"
        group["history_status"] = np.where(complete, "ok", (history_reasons or {}).get(key, reason))
        by_age_dose[key] = group[["Dead", "Dead_adj_o", "cumD_o", "week_observed", "history_status", "Alive"]]

    out_rows = []
    dose_pairs = get_dose_pairs(sheet_name)
    for yob in [y for y in df["YearOfBirth"].unique() if y != -2]:
        for num, den in dose_pairs:
            gv = by_age_dose.get((yob, num))
            gu = by_age_dose.get((yob, den))
            if gv is None or gu is None:
                continue
            merged = gv.join(gu, how="outer", lsuffix="_num", rsuffix="_den").sort_index()
            merged.index.name = "DateDied"
            merged = merged.reset_index()
            merged["ISOweekDied_num"] = merged.DateDied.dt.strftime("%G-%V")
            for side in ("num", "den"):
                status = f"history_status_{side}"
                merged[status] = merged[status].fillna("missing_week_history")
            if merged.empty:
                continue
            valid = merged["cumD_o_den"] > EPS
            merged["K_raw_o"] = np.where(valid, merged["cumD_o_num"] / merged["cumD_o_den"], np.nan)
            reference = enrollment + pd.Timedelta(weeks=KCOR_NORMALIZATION_WEEKS_EFFECTIVE)
            ref = merged.loc[merged.DateDied.eq(reference)]
            k0 = float(ref["K_raw_o"].iloc[0]) if len(ref)==1 else np.nan
            if ref.empty or not all(ref[f"week_observed_{side}"].eq(True).iloc[0] for side in ("num", "den")):
                anchor_status = "missing_reference_week"
            elif any(ref[f"history_status_{side}"].iloc[0] != "ok" for side in ("num", "den")):
                anchor_status = "incomplete_reference_history"
            elif not np.isfinite(k0) or k0 <= 0:
                anchor_status = "undefined_reference_ratio"
            else:
                anchor_status = "ok"
            merged["death_ratio_anchor_status"] = anchor_status
            merged["KCOR_o"] = _finite_hazard_ratio(merged["K_raw_o"], k0)

            # Add CMRR = (cumD_num/cumD_den) * (Alive_den0/Alive_num0)
            alive_num0 = float(gv.at[enrollment, "Alive"])
            alive_den0 = float(gu.at[enrollment, "Alive"])
            const_ratio = np.nan
            if np.isfinite(alive_num0) and np.isfinite(alive_den0) and alive_num0 > EPS:
                const_ratio = alive_den0 / alive_num0
            merged["CMRR"] = np.where(
                np.isfinite(merged["K_raw_o"]) & np.isfinite(const_ratio),
                merged["K_raw_o"] * const_ratio,
                np.nan,
            )

            out = merged[[
                "DateDied","ISOweekDied_num",
                "Dead_num","Dead_adj_o_num","cumD_o_num",
                "Dead_den","Dead_adj_o_den","cumD_o_den",
                "K_raw_o","KCOR_o","CMRR","history_status_num","history_status_den","death_ratio_anchor_status"
            ]].copy()
            out["EnrollmentDate"] = sheet_name
            out["YearOfBirth"] = yob
            out["Dose_num"] = num
            out["Dose_den"] = den
            out.rename(columns={"ISOweekDied_num":"ISOweekDied","DateDied":"Date",
                                "cumD_o_num":"cumD_num","cumD_o_den":"cumD_den",
                                "Dead_adj_o_num":"Dead_adj_num","Dead_adj_o_den":"Dead_adj_den"}, inplace=True)
            out["Date"] = pd.to_datetime(out["Date"]).apply(lambda x: x.date())
            out_rows.append(out)
    if out_rows:
        cols = [
            "EnrollmentDate","ISOweekDied","Date","YearOfBirth","Dose_num","Dose_den",
            "Dead_num","Dead_adj_num","cumD_num","Dead_den","Dead_adj_den","cumD_den",
            "K_raw_o","KCOR_o","CMRR","history_status_num","history_status_den","death_ratio_anchor_status"
        ]
        return pd.concat(out_rows, ignore_index=True)[cols]
    return pd.DataFrame(columns=[
        "EnrollmentDate","ISOweekDied","Date","YearOfBirth","Dose_num","Dose_den",
        "Dead_num","Dead_adj_num","cumD_num","Dead_den","Dead_adj_den","cumD_den",
        "K_raw_o","KCOR_o","CMRR","history_status_num","history_status_den","death_ratio_anchor_status"
    ])

def create_sa_grid_output(sa_results, out_path, dual_print, baseline_weeks_values, quiet_start_offsets, fit_warnings=None, cell_details=None):
    """
    Create Excel workbook with grid tables for sensitivity analysis.
    Each sheet represents one cohort+dose-pair, with baseline weeks as rows and quiet-start offsets as columns.

    Parameters:
    - sa_results: Dictionary mapping (cohort, dose_num, dose_den, baseline_weeks, quiet_start_offset_weeks) -> KCOR value
    - out_path: Requested grid workbook path
    - dual_print: Logging function
    - baseline_weeks_values: List of baseline week values used (KCOR_NORMALIZATION_WEEKS)
    - quiet_start_offsets: List of quiet-start offsets in weeks (relative to 2022-24)
    """
    try:
        sa_path = out_path

        # Group results by cohort and dose pair
        cohorts = set()
        dose_pairs = set()
        for (cohort, dose_num, dose_den, baseline_weeks, quiet_off) in sa_results.keys():
            cohorts.add(cohort)
            dose_pairs.add((cohort, dose_num, dose_den))

        dual_print(f"[SA] Creating grid output with {len(cohorts)} cohorts and {len(dose_pairs)} dose pairs")

        if len(cohorts) == 0 or len(dose_pairs) == 0:
            raise ValueError("No sensitivity results to write")

        with pd.ExcelWriter(sa_path, engine="openpyxl") as writer:
            # Create one sheet per cohort+dose-pair
            for cohort in sorted(cohorts):
                cohort_dose_pairs = [(dnum, dden) for (c, dnum, dden) in dose_pairs if c == cohort]

                for dose_num, dose_den in sorted(cohort_dose_pairs):
                    grid_data = []
                    for baseline_weeks in baseline_weeks_values:
                        row = {"Baseline_Weeks": int(baseline_weeks)}
                        for quiet_off in quiet_start_offsets:
                            key = (cohort, dose_num, dose_den, int(baseline_weeks), int(quiet_off))
                            kcor_val = sa_results.get(key, np.nan)
                            row[f"offset_{int(quiet_off)}w"] = kcor_val
                        grid_data.append(row)

                    grid_df = pd.DataFrame(grid_data)

                    # Sheet name: cohort_dose_num_vs_dose_den (e.g., "2021_24_1_vs_0")
                    sheet_name = f"{cohort}_{dose_num}_vs_{dose_den}"
                    if len(sheet_name) > 31:
                        sheet_name = sheet_name[:31]

                    grid_df.to_excel(writer, index=False, sheet_name=sheet_name)
                    # Keep the underlying Excel value numeric for sensitivity plots.
                    if fit_warnings:
                        from openpyxl.utils import get_column_letter
                        ws = writer.sheets[sheet_name]
                        for r, bw in enumerate(baseline_weeks_values, start=2):
                            for c, off in enumerate(quiet_start_offsets, start=2):
                                warning = fit_warnings.get((cohort, dose_num, dose_den, bw, off))
                                if warning:
                                    ws.cell(r, c).number_format = f'0.000000" [{warning}, audit-only]"'
                                    column = ws.column_dimensions[get_column_letter(c)]
                                    column.width = max(column.width, len(warning) + 28)
                    dual_print(f"[SA] Wrote grid for {cohort}, dose {dose_num} vs {dose_den} to sheet '{sheet_name}'")
            if cell_details is not None:
                cell_details.to_excel(writer, index=False, sheet_name="Cell details")
                ws = writer.sheets["Cell details"]
                ws.freeze_panes = "A2"
                ws.auto_filter.ref = ws.dimensions
                for column in ws[1]:
                    ws.column_dimensions[column.column_letter].width = max(16, len(column.value) + 3)

        dual_print(f"[SA] Wrote sensitivity analysis grids to {sa_path}")
    except Exception as e:
        dual_print(f"[SA] Error creating grid output: {e}")
        raise

def _manufacturer_results(src_path, sheets, log):
    """Use the ordinary fixed-cohort estimator for the auxiliary M/P sheets."""
    from manufacturer_history import TARGETS, reconcile
    from bootstrap_reporting import attach
    from types import SimpleNamespace
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from contextlib import redirect_stdout, redirect_stderr
    import io
    results = {}
    if os.environ.get("KCOR_BOOTSTRAP_LAYOUT", "disjoint") != "disjoint" or not any(sh in TARGETS for sh in sheets):
        return results
    with pd.ExcelFile(src_path) as source:
        for sheet in sheets:
            dose = TARGETS.get(sheet)
            source_sheet = f"{sheet}_MFG_D{dose}"
            if dose is None or source_sheet not in source.sheet_names:
                continue
            name = f"MFG_MP_{sheet}_D{dose}_decades"
            try:
                history = pd.read_excel(source, sheet_name=source_sheet)
                ordinary = pd.read_excel(source, sheet_name=sheet)
                start = _parse_enrollment_date(sheet)
                reconcile(history, ordinary, start, dose)
                history["DateDied"] = pd.to_datetime(history.DateDied)
                history = history.loc[history.DateDied.ge(start) & history.MFG.isin(["M","P"])].copy()
                if set(history.MFG) != {"M","P"}:
                    raise ValueError("Both manufacturers are required")
                # Internal group IDs only; both groups received the same actual dose.
                history["Dose"] = history.MFG.map({"P":0,"M":1})
                history = history.drop(columns="MFG")
                settings = globals()
                names = ("ENROLLMENT_DATES","OVERRIDE_DOSE_PAIRS","OVERRIDE_YOBS","AGE_RANGE",
                         "SLOPE_DEBUG_FILE","KCOR_NORMALIZATION_WEEKS","KCOR_NORMALIZATION_WEEKS_EFFECTIVE")
                previous = {k:settings[k] for k in names}
                weights = ASMR_WEIGHTS_BY_SHEET.copy()
                try:
                    settings.update(ENROLLMENT_DATES=[sheet], OVERRIDE_DOSE_PAIRS=[(1,0)], OVERRIDE_YOBS=None, AGE_RANGE=10)
                    with TemporaryDirectory(prefix="kcor-mfg-",ignore_cleanup_errors=True) as tmp:
                        path = Path(tmp)/"source.xlsx"
                        history.to_excel(path,sheet_name=sheet,index=False)
                        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                            rows = process_workbook(str(path),str(Path(tmp)/"output.xlsx"),return_rows=True)
                        rows = attach(SimpleNamespace(**settings),rows,str(path),[sheet],log)
                    rows = rows.loc[rows.YearOfBirth.gt(0) & rows.Dose_num.eq(1) & rows.Dose_den.eq(0)].copy()
                    rows["Dose_num"] = rows["Dose_den"] = dose
                    rows["MFG_num"], rows["MFG_den"] = "M","P"
                    rows["KCOR_MP"] = rows.KCOR
                    rows["manufacturer_status"] = np.where(np.isfinite(rows.KCOR),"ok","unavailable")
                    results[name] = rows
                finally:
                    settings.update(previous)
                    ASMR_WEIGHTS_BY_SHEET.clear()
                    ASMR_WEIGHTS_BY_SHEET.update(weights)
            except (ValueError,KeyError,ArithmeticError,OSError,TypeError) as e:
                log(f"[MFG] {sheet}: unavailable: {e}")
                results[name] = pd.DataFrame([dict(EnrollmentDate=sheet,Dose_num=dose,Dose_den=dose,
                    MFG_num="M",MFG_den="P",KCOR_MP=np.nan,CI_lower=np.nan,CI_upper=np.nan,
                    manufacturer_status="unavailable",reason=str(e))])
    return results


def _validate_workbook_source_age(source_age_present, frame):
    from krf_observation import COMMON_MORTALITY_END, common_mortality_end

    japan2 = os.environ.get("DATASET", "").lower() == "japan2"
    if not source_age_present and japan2:
        raise ValueError("Japan2 workbook lacks recorded age bands. Rebuild it from source before analysis.")
    if japan2 or COMMON_MORTALITY_END in frame:
        cutoff = common_mortality_end(frame, required=japan2)
        week_ends = pd.to_datetime(frame["DateDied"]).dt.normalize() + pd.Timedelta(days=6)
        if week_ends.isna().any() or week_ends.gt(cutoff).any():
            raise ValueError("Input workbook includes weeks beyond documented common mortality coverage")
        return cutoff.date().isoformat()
    return None


def _summary_workbook_name():
    return "KCOR_MC_summary.xlsx" if MONTE_CARLO_MODE else "KCOR_summary.xlsx"


def _detail_workbook_temp_path(out_path):
    directory = "/tmp" if os.path.isdir("/tmp") else os.path.dirname(out_path) or "."
    stem = os.path.splitext(os.path.basename(out_path))[0]
    return os.path.join(directory, stem + ".tmp.xlsx")


def _check_workbook_paths(paths):
    checked = {}
    for label, filename in paths.items():
        path = Path(filename).resolve()
        for previous_label, previous_path in checked.items():
            same_file = path.exists() and previous_path.exists() and path.samefile(previous_path)
            if path == previous_path or same_file:
                raise ValueError(f"{label} and {previous_label} must use different paths: {path}")
        checked[label] = path


def process_workbook(src_path: str, out_path: str, log_filename: str = "KCOR_summary.log", *, bootstrap_frames=None, return_rows=False, sensitivity_all_ages_only=False):
    
    # Set up dual output (console + file)
    global ENROLLMENT_DATES  # Declare global before any reference to ENROLLMENT_DATES
    global SLOPE_DEBUG_FILE
    global SLOPE8_QUANTILE_TAU, KCOR_NORMALIZATION_WEEKS, KCOR_NORMALIZATION_WEEKS_EFFECTIVE  # SA overrides
    global SLOPE6_QUANTILE_TAU  # SA overrides (linear fit tau used for YOB>=threshold and YOB=-2)
    global OVERRIDE_YOBS  # SA overrides
    from fixed_cohort_history import risk_history_policy, aggregate_scope
    layout = os.environ.get("KCOR_BOOTSTRAP_LAYOUT", "disjoint")
    history_policy = risk_history_policy(layout)
    total_scope = aggregate_scope(layout)
    output_dir = os.path.dirname(out_path)
    if not output_dir:
        output_dir = "."
    
    # Place slope debug CSV alongside the main KCOR output files
    SLOPE_DEBUG_FILE = os.path.join(output_dir, "KCOR_slope_debug.csv")
    if not return_rows:
        paths = {"input": src_path, "workbook": out_path, "log": os.path.join(output_dir, log_filename)}
        if _is_sa_mode():
            paths["sensitivity CSV"] = os.path.join(output_dir, "KCOR_SA_cells.csv")
        elif not NEGATIVE_CONTROL_MODE:
            paths["summary workbook"] = os.path.join(output_dir, _summary_workbook_name())
            paths["temporary detailed workbook"] = _detail_workbook_temp_path(out_path)
        if SLOPE_DEBUG_ENABLED:
            paths["slope debug CSV"] = SLOPE_DEBUG_FILE
        _check_workbook_paths(paths)
    # Clear the debug file at the start of each run
    if SLOPE_DEBUG_ENABLED:
        try:
            with open(SLOPE_DEBUG_FILE, "w", newline="", encoding="utf-8") as f:
                pass  # Create empty file or truncate existing file
        except Exception:
            pass  # Silently ignore errors in debug file setup
    dual_print, log_file_handle = setup_dual_output(output_dir, log_filename)
    
    # Print professional header
    # Note: datetime and timedelta are already imported at module level
    log_file_path = os.path.join(output_dir, log_filename)
    # Use forward slashes for display consistency
    log_file_display = log_file_path.replace('\\', '/')
    dual_print("="*80)
    dual_print(f"KCOR {VERSION} - Kirsch Cumulative Outcomes Ratio Analysis")
    dual_print("="*80)
    dual_print(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    mode_str = os.environ.get('KCOR_MODE', 'Primary Analysis')
    if MONTE_CARLO_MODE:
        dual_print(f"Mode: {mode_str} (Monte Carlo)")
    else:
        dual_print(f"Mode: {mode_str}")
    exit_ordering = "Uses the opening risk set. Hazard interpretation assumes deaths precede exits within each week."
    if history_policy == "allow_exits":
        dual_print(f"Exit-capable analysis: {exit_ordering}")
    if _is_sa_mode():
        sa_hdr_path = Path(out_path).as_posix()
        dual_print(f"Input File: {src_path}")
        dual_print(f"SA Output File: {sa_hdr_path}")
        dual_print(f"Log File: {log_file_display}")
        dual_print("(Standard multi-sheet workbook suppressed in SA mode)")
    else:
        dual_print(f"Input File: {src_path}")
        dual_print(f"Output File: {out_path}")
        dual_print(f"Log File: {log_file_display}")

    # Ensure dataset YAML is loaded before printing config parameters
    _load_dataset_dose_pairs_config()

    # Monte Carlo enrollment cohort (controls dose-pairs + reporting-date label for MC runs)
    mc_enrollment_label = None
    mc_enrollment_iso = None
    if MONTE_CARLO_MODE:
        _raw_mc = str(os.environ.get("MC_ENROLLMENT_DATE", "2021_24")).strip()
        if not _raw_mc:
            _raw_mc = "2021_24"
        mc_enrollment_label = _raw_mc.replace("-", "_")
        # Normalize/pad week if possible (YYYY_WW)
        try:
            _y_str, _w_str = mc_enrollment_label.split("_")
            mc_enrollment_label = f"{int(_y_str)}_{int(_w_str):02d}"
        except Exception:
            pass
        mc_enrollment_iso = mc_enrollment_label.replace("_", "-")

    # KCOR 6.0 (gamma-frailty) is always enabled (no legacy toggle).
    kcor6_enabled_effective = True
    mc_yob_buckets = None
    if MONTE_CARLO_MODE:
        try:
            if int(AGE_RANGE) and int(AGE_RANGE) > 1:
                mc_yob_buckets = sorted({
                    _mc_birth_bucket(int(y))
                    for y in range(int(MC_YOB_START), int(MC_YOB_END) + 1)
                })
            else:
                mc_yob_buckets = list(range(int(MC_YOB_START), int(MC_YOB_END) + 1))
        except Exception:
            mc_yob_buckets = None

    # Configuration parameter dump (always show effective values)
    dual_print("-"*80)
    dual_print("Configuration Parameters (effective):")
    # Removed FINAL_KCOR parameters
    dual_print(f"  KCOR_NORMALIZATION_WEEKS = {KCOR_NORMALIZATION_WEEKS}")
    # Anchor-based slope parameters removed
    dual_print(f"  DYNAMIC_HVE_SKIP_WEEKS = {DYNAMIC_HVE_SKIP_WEEKS}")
    dual_print(f"  AGE_RANGE             = {AGE_RANGE}")
    # Legacy slope window removed
    # Moving-average parameters removed
    dual_print(f"  YEAR_RANGE            = {YEAR_RANGE}")
    dual_print(f"  ENROLLMENT_DATES      = {ENROLLMENT_DATES}")
    if MONTE_CARLO_MODE:
        dual_print(f"  MC_ENROLLMENT_DATE    = {mc_enrollment_label}")
        dual_print(f"  MC_YOB_RANGE          = {MC_YOB_START}-{MC_YOB_END}")
        dual_print(f"  MC_YOB_BUCKETS        = {mc_yob_buckets}")
        dual_print(f"  MC_INCLUDE_AGGREGATES = {MC_INCLUDE_AGGREGATES}")
    # MR is computed in annualized per 100k units; no additional display scaling applied
    dual_print(f"  DEBUG_VERBOSE         = {DEBUG_VERBOSE}")
    dual_print(f"  OVERRIDE_DOSE_PAIRS   = {OVERRIDE_DOSE_PAIRS}")
    dual_print(f"  OVERRIDE_YOBS         = {OVERRIDE_YOBS}")
    dual_print(f"  KCOR_RISK_HISTORY_POLICY = {history_policy}")
    dual_print(f"  KCOR_AGGREGATE_SCOPE = {total_scope}")
    # Legacy quiet-anchor config removed
    dual_print(f"  Reporting date calculation: 1 year from enrollment date")
    dual_print(f"  NEGATIVE_CONTROL_MODE = {NEGATIVE_CONTROL_MODE}")
    theta_windows_cfg = get_theta_estimation_windows()
    if theta_windows_cfg:
        dual_print(f"  THETA_ESTIMATION_WINDOWS = {_format_theta_windows_label(theta_windows_cfg)}")
    else:
        dual_print("  THETA_ESTIMATION_WINDOWS = (fallback to dataset quietWindow)")
    theta_degen_cfg = get_theta_degenerate_fit_config()
    dual_print(
        f"  THETA_IDENTIFIABILITY = min_quiet_deaths={theta_degen_cfg['min_quiet_deaths']}, "
        f"theta0_max={theta_degen_cfg['theta0_max']}, action={theta_degen_cfg['action']}"
    )
    _gc = get_gompertz_theta_fit_config()
    dual_print(
        f"  GOMPERTZ_THETA_FIT     = gamma={_gc['gamma_per_year']}/yr, "
        f"k_anchor_weeks={_gc['k_anchor_weeks']}, "
        f"convergence_tol={_gc['convergence_tol']:.2g}, "
        f"max_iterations={_gc['max_iterations']}, "
        f"gamma_per_week={_gc['gamma_per_week']:.6g}"
    )
    covid_cfg = get_covid_correction_config()
    if covid_cfg is None:
        dual_print("  NPH_CORRECTION        = disabled")
    else:
        start_iso = covid_cfg["start_dt"].strftime("%G-%V")
        end_iso = covid_cfg["end_dt"].strftime("%G-%V")
        correction_mode = str(covid_cfg.get("mode", "identified_only"))
        neutralization = str(covid_cfg.get("neutralization", "symmetric_all_cohorts"))
        if not bool(covid_cfg.get("apply_correction", False)):
            dual_print(
                f"  NPH_CORRECTION        = {start_iso}..{end_iso}, "
                f"{correction_mode} skipped ({covid_cfg.get('skip_reason', 'no_alpha')}), "
                f"neutralization={neutralization}"
            )
        elif correction_mode == "forced_alpha":
            dual_print(
                f"  NPH_CORRECTION        = {start_iso}..{end_iso}, "
                f"forced_alpha sensitivity={covid_cfg['apply_alpha']:.3f}, "
                f"neutralization={neutralization}"
            )
        else:
            dual_print(
                f"  NPH_CORRECTION        = {start_iso}..{end_iso}, "
                f"{correction_mode} alpha={covid_cfg['apply_alpha']:.3f}, "
                f"source={covid_cfg.get('alpha_source', 'unknown')}, "
                f"neutralization={neutralization}"
            )
    dual_print("  NORMALIZATION_METHOD  = KCOR7 (gamma-frailty inversion)")
    dual_print("="*80)
    dual_print("")
    
    xls = pd.ExcelFile(src_path)
    all_out = []
    pair_deaths_all = []
    available_ages_by_sheet = {}
    available_coverage_by_sheet = {}
    by_dose_nc_all = []
    pooled_raw_inputs = {}
    
    # Auto-derive enrollment dates from sheet names if not explicitly set
    if MONTE_CARLO_MODE:
        # In MC mode, sheets are named after enrollment dates (e.g., "2021_24")
        # All iterations for each enrollment date are combined into a single sheet
        # Filter to enrollment date sheets (exclude summary/MFG sheets)
        enrollment_sheets = [
            name for name in xls.sheet_names 
            if not name.endswith('_summary') and '_MFG_' not in name
        ]
        ENROLLMENT_DATES = sorted(enrollment_sheets)  # Sort for consistent ordering
        dual_print(f"[INFO] Monte Carlo mode: Found {len(ENROLLMENT_DATES)} enrollment date sheet(s): {ENROLLMENT_DATES}")
        # Note: Each sheet contains all iterations combined (with mc_id column)
    elif ENROLLMENT_DATES is None:
        # Filter out summary and MFG sheets (keep only main enrollment date sheets)
        enrollment_sheets = [
            name for name in xls.sheet_names 
            if not name.endswith('_summary') and '_MFG_' not in name
        ]
        ENROLLMENT_DATES = sorted(enrollment_sheets)  # Sort for consistent ordering
        dual_print(f"[INFO] Auto-derived enrollment dates from Excel file: {ENROLLMENT_DATES}")
    
    # Apply processing filters
    sheets_to_process = ENROLLMENT_DATES if ENROLLMENT_DATES else xls.sheet_names
    if YEAR_RANGE:
        start_year, end_year = YEAR_RANGE
        dual_print(f"[DEBUG] Limiting to age range: {start_year}-{end_year}")
    if ENROLLMENT_DATES:
        # In Monte Carlo mode, show the actual enrollment date instead of iteration numbers
        if MONTE_CARLO_MODE:
            enrollment_display = mc_enrollment_label or "2022_06"
            # Note: ENROLLMENT_DATES is the list of sheet names (enrollment dates), not iteration count
            # The actual iteration count will be determined from mc_id values in the data
            dual_print(f"[DEBUG] Limiting to enrollment dates: [{enrollment_display}] (processing {len(ENROLLMENT_DATES)} enrollment date sheet(s))")
        else:
            dual_print(f"[DEBUG] Limiting to enrollment dates: {ENROLLMENT_DATES}")
    
    # Initialize debug data collection (will be populated inside sheet loop)
    debug_data = []
    # Store slope6 normalization parameters per (EnrollmentDate, YoB, Dose) for later summary printing
    slope6_params_map = {}
    # Store KCOR 6.0 gamma-frailty fit parameters per (EnrollmentDate, YoB, Dose)
    # (Introduced in Step 2; not yet applied to outputs until Step 3.)
    kcor6_params_map = {}
    
    # Capture the input roster before filtering, including draws with no output rows.
    mc_rosters = {}
    mc_legacy_horizon = None
    if MONTE_CARLO_MODE and "0" in sheets_to_process:
        mc_legacy_horizon = pd.to_datetime(pd.read_excel(xls, sheet_name="0", usecols=["DateDied"]).DateDied).max()
    
    # Legacy slope baseline window (retained only for backward-compatibility code paths).
    # KCOR6 is the only active normalization method, so this is not used in normal/MC/SA runs.
    baseline_window = ("2022-01", SLOPE_FIT_END_ISO)
    
    # Sensitivity sweeps reuse the actual ordinary workbook calculation.
    if _is_sa_mode():
        from bootstrap_reporting import flagged
        from contextlib import redirect_stdout, redirect_stderr
        from tempfile import TemporaryDirectory
        import io
        global _DATASET_THETA_ESTIMATION_WINDOWS_CACHE
        original_dates = ENROLLMENT_DATES
        original_yobs = OVERRIDE_YOBS
        original_windows = _DATASET_THETA_ESTIMATION_WINDOWS_CACHE
        original_sa = os.environ.get("SENSITIVITY_ANALYSIS")
        original_debug = SLOPE_DEBUG_FILE
        baseline_weeks_values = _parse_int_values_or_range(os.environ.get("SA_BASELINE_WEEKS", "")) or [2,3,4,5,6,7,8]
        baseline_weeks_values = sorted({int(x) for x in baseline_weeks_values if int(x)>0})
        quiet_start_offsets = _parse_int_values_or_range(os.environ.get("SA_QUIET_START_OFFSETS", "")) or [-12,-8,-4,0,4,8,12]
        start = datetime.fromisocalendar(*map(int,KCOR6_QUIET_START_ISO.split("-")),1)
        end_iso = KCOR6_QUIET_END_ISO
        results, details, fit_warnings = {}, [], {}
        try:
            os.environ["SENSITIVITY_ANALYSIS"]="0"
            OVERRIDE_YOBS=[-2]
            for sh in sheets_to_process:
                raw=pd.read_excel(src_path,sheet_name=sh)
                _validate_workbook_source_age("YearOfBirth" in raw and is_source_age_key(raw["YearOfBirth"]).any(), raw)
                raw["DateDied"]=pd.to_datetime(raw["DateDied"])
                # Preserve the entire sheet so the ordinary estimator checks the
                # same calendar and source histories before selecting all ages.
                if not _all_age_source_mask(raw).any():
                    raise ValueError(f"No supported all-ages source in {sh}")
                ENROLLMENT_DATES=[sh]
                report_date=pd.Timestamp(get_reporting_date(sh))
                dual_print(f"[SA] {sh}: reporting date {report_date.date()}, source rows {len(raw)}")
                for off in quiet_start_offsets:
                    iso=(start+timedelta(weeks=int(off))).isocalendar()
                    start_iso=f"{iso.year}-{iso.week:02d}"
                    _DATASET_THETA_ESTIMATION_WINDOWS_CACHE=[dict(start_iso=start_iso,end_iso=end_iso,
                        start_int=iso_label_to_int(start_iso),end_int=iso_label_to_int(end_iso),label="SA shifted quiet window")]
                    with TemporaryDirectory() as temp:
                        with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                            rows=process_workbook(src_path,os.path.join(temp,"ordinary.xlsx"),
                                "ordinary.log",bootstrap_frames={sh:raw},return_rows=True, sensitivity_all_ages_only=True)
                    residual_states = rows.attrs["sensitivity_residual_states"]
                    wave_by_dose = {item["Dose"]: item for item in rows.attrs.get("wave_deficit_diagnostics", ())
                                    if item["EnrollmentDate"] == sh and item["YearOfBirth"] == -2}
                    rows=rows[rows.YearOfBirth.eq(-2)].copy()
                    for num,den in get_dose_pairs(sh):
                        pair=rows[rows.Dose_num.eq(num)&rows.Dose_den.eq(den)]
                        endpoint=pair[pd.to_datetime(pair.Date).eq(report_date)]
                        population_columns = (
                            "population_label", "population_coverage_status",
                            "population_age_groups_num", "population_age_groups_den",
                            "population_zero_enrollment_groups_num", "population_zero_enrollment_groups_den",
                        )
                        population = {column: pair[column].iloc[0] if len(pair) and column in pair else ""
                                      for column in population_columns}
                        wave_counts = {
                            f"{field}_{side}": wave_by_dose.get(dose, {}).get(field, np.nan)
                            for side, dose in (("num", num), ("den", den))
                            for field in ("wave_points", "deficit_weeks")
                        }
                        dual_print(f"[SA] {sh} offset {off} {num} vs {den}: {population}; {wave_counts}")
                        for bw in baseline_weeks_values:
                            # Re-anchor the same ordinary unanchored trajectory.
                            date=_parse_enrollment_date(sh)+timedelta(weeks=int(bw)+DYNAMIC_HVE_SKIP_WEEKS-1)
                            ref=pair[pd.to_datetime(pair.Date).eq(date)]
                            key = (sh, num, den, int(bw), int(off))
                            value=np.nan;status="unavailable"
                            if len(endpoint)==len(ref)==1:
                                a=float(endpoint.KCOR_unanchored.iloc[0]);b=float(ref.KCOR_unanchored.iloc[0])
                                if np.isfinite(_finite_hazard_ratio(a,b)) and endpoint.unanchored_normalization_status.eq("ok").all() and ref.unanchored_normalization_status.eq("ok").all():
                                    value=_finite_hazard_ratio(a,b);status="ok"
                                    compared = pd.concat([endpoint, ref], ignore_index=True)
                                    arm_status = compared[["theta0_status_num", "theta0_status_den"]].fillna("").astype(str)
                                    labels = sorted({s.strip() for s in arm_status.to_numpy().flat
                                                     if s.strip() and s.strip().lower() != "ok"})
                                    if arm_status.apply(lambda col: col.str.strip().eq("")).any().any():
                                        labels.append("fit status unavailable")
                                    if labels or flagged(compared, unanchored=True).any():
                                        status = "fit_flagged (audit-only)"
                                        fit_warnings[key] = ", ".join(labels) or "fit flagged"
                            results[key]=value
                            details.append(dict(enrollment=sh,dose_num=num,dose_den=den,reference_weeks=int(bw),
                                quiet_start_offset=int(off),quiet_start=start_iso,quiet_end=end_iso,
                                report_date=str(report_date.date()),reference_date=str(pd.Timestamp(date).date()),
                                kcor=value,status=status, **population, **wave_counts,
                                fit_warning=fit_warnings.get(key, ""),
                                residual_screen_num=residual_states.get((sh, -2, num), "unavailable"),
                                residual_screen_den=residual_states.get((sh, -2, den), "unavailable"),
                                fit_num=endpoint.theta0_status_num.iloc[0] if len(endpoint)==1 else "",
                                fit_den=endpoint.theta0_status_den.iloc[0] if len(endpoint)==1 else ""))
                    dual_print(f"[SA] {sh} offset {off}: ordinary fit complete")
            cell_details = pd.DataFrame(details)
            create_sa_grid_output(results,out_path,dual_print,baseline_weeks_values,quiet_start_offsets,fit_warnings,cell_details)
            cell_details.to_csv(os.path.join(output_dir,"KCOR_SA_cells.csv"),index=False)
        finally:
            ENROLLMENT_DATES=original_dates
            OVERRIDE_YOBS=original_yobs
            _DATASET_THETA_ESTIMATION_WINDOWS_CACHE=original_windows
            SLOPE_DEBUG_FILE=original_debug
            if original_sa is None: os.environ.pop("SENSITIVITY_ANALYSIS",None)
            else: os.environ["SENSITIVITY_ANALYSIS"]=original_sa
            xls.close()
            log_file_handle.close()
        return pd.DataFrame()

    for sh in sheets_to_process:
        dual_print(f"[Info] Processing sheet: {sh}")
        df = pd.read_excel(src_path, sheet_name=sh) if bootstrap_frames is None else bootstrap_frames[sh].copy()
        # Recorded age groups use opaque numeric keys and never enter birth-year arithmetic.
        source_age_rows = is_source_age_key(df["YearOfBirth"]) if "YearOfBirth" in df else False
        age_mode = bool(np.any(source_age_rows))
        coverage_end = _validate_workbook_source_age(age_mode, df) if bootstrap_frames is None else None
        age_scope = {}
        if age_mode:
            if MONTE_CARLO_MODE:
                raise ValueError("Birth-year Monte Carlo filters cannot be applied to recorded age bands")
            if df["YearOfBirth"].eq(POST_1960_COHORT_YOB).any():
                raise ValueError("Born-1960+ membership is unavailable with recorded age-band inputs")
            if OVERRIDE_YOBS is not None and any(
                (age > 0 and not is_source_age_key(age)) or age == POST_1960_COHORT_YOB
                for age in OVERRIDE_YOBS
            ):
                raise ValueError("Choose recorded age groups. Birth-year filters are unavailable for this input.")
            age_scope = {name: df[name].iloc[0] for name in
                         ("Birth1960Status", "Birth1960AmbiguousRecords", "SourceAgeBandsWithheld")
                         if name in df}
            if coverage_end is not None:
                age_scope["KRFCommonMortalityEndDate"] = coverage_end
            if "Birth1960Status" in age_scope:
                status = age_scope["Birth1960Status"]
                count = age_scope.get("Birth1960AmbiguousRecords", "unknown")
                dual_print(f"[AGE SCOPE] {sh}: born 1960 or later unavailable ({status}; {count} records with unresolved membership)")
        # prep
        df["DateDied"] = pd.to_datetime(df["DateDied"])
        if not MONTE_CARLO_MODE:
            canonical_iso = df.DateDied.dt.strftime("%G-%V")
            if "ISOweekDied" in df:
                supplied = df.ISOweekDied.astype("string").str.strip().str.extract(
                    r"^(\d{4})[-_](\d{1,2})$")
                normalized = supplied[0] + "-" + supplied[1].str.zfill(2)
                discordant = ~normalized.eq(canonical_iso).fillna(False)
                if discordant.any():
                    dual_print(f"[WARN] {sh}: corrected {int(discordant.sum())} ISOweekDied labels using DateDied")
            df["ISOweekDied"] = canonical_iso
        # (Removed temporary diagnostics)
        
        # In MC mode, use the configured enrollment cohort label for EnrollmentDate
        # but keep the iteration number for output sheet naming.
        effective_sheet_name = sh
        if MONTE_CARLO_MODE:
            if re.fullmatch(r"\d{4}[_-]\d{1,2}", sh):
                year, week = map(int, sh.replace("-", "_").split("_"))
                effective_sheet_name = f"{year}_{week:02d}"
                if os.environ.get("MC_ENROLLMENT_DATE", "").strip() and effective_sheet_name != mc_enrollment_label:
                    xls.close()
                    log_file_handle.close()
                    raise ValueError(f"Monte Carlo enrollment {mc_enrollment_label} conflicts with producer sheet {sh}. Regenerate the fixed cohorts for a different enrollment.")
            else:
                effective_sheet_name = mc_enrollment_label
        
        # Capture provenance and roster before any filtering. Producer inputs
        # declare the planned non-original draw count; external inputs without
        # metadata use their explicitly supplied iteration IDs.
        mc_source_metadata = {}
        if MONTE_CARLO_MODE:
            # Legacy workbooks encode the draw in the numeric sheet name.
            # Normalize it before fitting so estimates and diagnostics use the same key.
            if "mc_id" not in df.columns and sh.isdigit():
                df["mc_id"] = int(sh)
            mc_source_metadata = _mc_metadata_by_draw(df, sh)
            roster = mc_rosters.setdefault(effective_sheet_name, [set(), set(), 0])
            if "mc_id" in df:
                roster[2] += int(df.mc_id.isna().sum())
            roster[0].update(mc_source_metadata)
            roster[1].update(m["MCPlannedDraws"] for m in mc_source_metadata.values() if "MCPlannedDraws" in m)
        # Debug: Check input data columns and values
        if MONTE_CARLO_MODE:
            dual_print(f"[DEBUG] Input data for sheet {sh}:")
            dual_print(f"  Columns: {list(df.columns)}")
            dual_print(f"  Rows: {len(df)}")
            if "mc_id" in df.columns:
                mc_id_count = df["mc_id"].notna().sum()
                mc_id_unique = sorted(df["mc_id"].dropna().unique().tolist())
                dual_print(f"  mc_id column: {mc_id_count}/{len(df)} non-NaN, unique values: {mc_id_unique}")
                dual_print(f"  mc_id range: {df['mc_id'].min()} to {df['mc_id'].max()}")
                dual_print(f"[INFO] Processing {len(mc_id_unique)} Monte Carlo iteration(s): {mc_id_unique}")
            else:
                dual_print(f"  WARNING: 'mc_id' column missing! This should be present in MC mode.")
            if "Alive" in df.columns:
                alive_count = df["Alive"].notna().sum()
                alive_nonzero = (df["Alive"] > 0).sum()
                dual_print(f"  Alive column: {alive_count}/{len(df)} non-NaN, {alive_nonzero}/{len(df)} > 0")
                dual_print(f"  Alive range: {df['Alive'].min()} to {df['Alive'].max()}")
            else:
                dual_print(f"  ERROR: 'Alive' column missing!")
            if "Dead" in df.columns:
                dead_count = df["Dead"].notna().sum()
                dual_print(f"  Dead column: {dead_count}/{len(df)} non-NaN, range: {df['Dead'].min()} to {df['Dead'].max()}")
            if "ISOweekDied" in df.columns:
                dual_print(f"  ISOweekDied sample: {df['ISOweekDied'].head(3).tolist()}")
        
        # In MC mode, add YearOfBirth column if missing
        if MONTE_CARLO_MODE and "YearOfBirth" not in df.columns:
            df["YearOfBirth"] = -2
        
        # Filter to start from enrollment date
        if MONTE_CARLO_MODE:
            enrollment_date_str = effective_sheet_name.replace("_", "-")
            enrollment_date = _parse_enrollment_date(effective_sheet_name)
            df = df[df["DateDied"] >= enrollment_date]
            dual_print(f"[DEBUG] Monte Carlo mode: Using enrollment date {enrollment_date.strftime('%m/%d/%Y')} ({enrollment_date_str}) for iteration {sh}")
            dual_print(f"[DEBUG] Filtered to start from enrollment date: {len(df)} rows")
        elif re.fullmatch(r"\d{4}[_-]\d{1,2}", sh):
            enrollment_date = _parse_enrollment_date(sh)
            df = df[df["DateDied"] >= enrollment_date]
            dual_print(f"[DEBUG] Filtered to start from enrollment date {enrollment_date.strftime('%m/%d/%Y')}: {len(df)} rows")
            # SA pre-check: ensure max(start)+max(length) does not exceed available data window
            if _is_sa_mode():
                try:
                    sa_starts_chk = _parse_triplet_range(os.environ.get('SA_SLOPE_START', ''))
                    sa_lengths_chk = _parse_triplet_range(os.environ.get('SA_SLOPE_LENGTH', ''))
                    if sa_starts_chk and sa_lengths_chk:
                        max_start = max(sa_starts_chk)
                        max_len = max(sa_lengths_chk)
                        last_date = pd.to_datetime(df["DateDied"]).max()
                        allowed_weeks = int((last_date - enrollment_date).days // 7)
                        if (max_start + max_len) > allowed_weeks:
                            dual_print(f"\n❌ SA configuration invalid for sheet {sh}: max(start)+max(length)={max_start}+{max_len}={max_start+max_len} > allowed {allowed_weeks} weeks (to {last_date.date()}).")
                            dual_print("   Please reduce SA_SLOPE_START/SA_SLOPE_LENGTH maxima.")
                            raise SystemExit(2)
                except Exception:
                    pass
        
        else:
            enrollment_date = df["DateDied"].min()

        if layout == "disjoint":
            future = (df["YearOfBirth"] > pd.Timestamp(enrollment_date).year) & ~is_source_age_key(df["YearOfBirth"])
            if future.any():
                xls.close()
                log_file_handle.close()
                raise ValueError(f"Birth year after enrollment in {sh}: {sorted(df.loc[future,'YearOfBirth'].unique())}")
        from fixed_cohort_history import weekly_horizon
        source_horizon = weekly_horizon(df, enrollment_date, layout)

        
        # Apply sheet-specific dose filtering
        if MONTE_CARLO_MODE:
            # In MC mode, use the enrollment cohort's dose-pair configuration
            dose_pairs = get_dose_pairs(effective_sheet_name)
            max_dose = max(max(pair) for pair in dose_pairs) if dose_pairs else 0
            # Keep all observed dose histories for each draw's reference weights.
        else:
            dose_pairs = get_dose_pairs(sh)
            max_dose = max(max(pair) for pair in dose_pairs)
            # Keep the observed enrollment doses for the age-reference weights,
            # independently of which dose-pair results were requested.
        
        # Validate source cells before age bucketing or sex/DCCI aggregation.
        # Normal fixed-cohort sheets have one declared calendar horizon.
        source_bad = {}
        aggregate_bad = {}
        component_breaks = {}
        weekly_gaps, history_reasons = {}, {}
        rejected_total_dates = {}
        mc_available, mc_coverage, mc_horizons = {}, {}, {}
        if MONTE_CARLO_MODE:
            df, source_bad, aggregate_bad, mc_available, mc_coverage = _prepare_mc_population(
                df, enrollment_date, layout, total_scope, dual_print, sh, mc_legacy_horizon)
            mc_horizons = df.groupby("mc_id").DateDied.max().to_dict() if "mc_id" in df else {None: df.DateDied.max()}
            # This only limits individual age/ASMR reporting, not the direct
            # aggregate source just prepared from the complete raw history.
            aggregate_mask = df["YearOfBirth"].isin(SPECIAL_AGGREGATE_YOBS) if MC_INCLUDE_AGGREGATES else pd.Series(False, index=df.index)
            df = df[aggregate_mask | df.YearOfBirth.between(MC_YOB_START, MC_YOB_END)]
            dual_print(f"[DEBUG] Monte Carlo mode: Display YOB {MC_YOB_START}-{MC_YOB_END} (aggregates={MC_INCLUDE_AGGREGATES}): {len(df)} rows")
        else:
            from fixed_cohort_history import invalid_components, aggregate_reconciliation, component_calendar_breaks
            source_bad = invalid_components(df, enrollment_date, source_horizon, layout)
            component_breaks = component_calendar_breaks(df, enrollment_date, source_horizon, source_bad, layout, weekly_gaps, history_reasons)
            if layout == "disjoint":
                aggregate_bad, _ = aggregate_reconciliation(df, total_scope, failure_dates=rejected_total_dates)
                source_ages = df.loc[~df.YearOfBirth.isin(SPECIAL_AGGREGATE_YOBS), ["YearOfBirth", "Dose"]]
                supplied = set(df.loc[df.YearOfBirth.isin(SPECIAL_AGGREGATE_YOBS), ["YearOfBirth", "Dose"]].itertuples(index=False, name=None))
                for (age, dose), date in list(component_breaks.items()):
                    if (age, dose) in supplied or not ((source_ages.YearOfBirth == age) & (source_ages.Dose == dose)).any():
                        continue
                    for total_age in (-2, -60):
                        if total_age == -60 and age < 1960:
                            continue
                        total = (total_age, dose)
                        if total_scope == "exhaustive" or total not in supplied:
                            if total not in component_breaks or date < component_breaks[total]:
                                history_reasons[total] = history_reasons.get((age, dose), "missing_week_history")
                            component_breaks[total] = min(date, component_breaks.get(total, date))
                            weekly_gaps.setdefault(total, set()).update(weekly_gaps.get((age, dose), ()))
            for key, date in rejected_total_dates.items():
                component_breaks[key] = min(date, component_breaks.get(key, date))
            if kcor6_enabled_effective and int(AGE_RANGE or 1) > 1:
                bucket_breaks, bucket_gaps, bucket_reasons = {}, {}, {}
                for (age, dose), date in component_breaks.items():
                    if YEAR_RANGE and age not in SPECIAL_AGGREGATE_YOBS and not is_source_age_key(age) and not YEAR_RANGE[0] <= age <= YEAR_RANGE[1]:
                        continue
                    bucket = (age // AGE_RANGE) * AGE_RANGE if age >= 0 and not is_source_age_key(age) else age
                    key = (bucket, dose)
                    if key not in bucket_breaks or date < bucket_breaks[key]:
                        bucket_reasons[key] = history_reasons.get((age, dose), "missing_week_history")
                    bucket_breaks[key] = min(bucket_breaks.get(key, date), date)
                    bucket_gaps.setdefault(key, set()).update(weekly_gaps.get((age, dose), ()))
                component_breaks, weekly_gaps, history_reasons = bucket_breaks, bucket_gaps, bucket_reasons
            if layout=="disjoint":
                if total_scope=="exhaustive":
                    for (age,dose), reasons in list(source_bad.items()):
                        if age in SPECIAL_AGGREGATE_YOBS:
                            continue
                        for total_age in (-2,-60):
                            if (total_age==-60 and age<1960) or not ((df.YearOfBirth==total_age)&(df.Dose==dose)).any():
                                continue
                            aggregate_bad.setdefault((total_age,dose),[]).extend(reasons)
                for key,reasons in aggregate_bad.items():
                    source_bad.setdefault(key,[]).extend(reasons)
            for key, reasons in source_bad.items():
                dual_print(f"[WARN] KCOR_SOURCE_HISTORY,EnrollmentDate={sh},yob={key[0]},dose={key[1]},reason={reasons}")
            if history_policy == "allow_exits":
                exit_totals = {}
                component_keys = ["YearOfBirth", "Dose"] + [c for c in ("Sex", "DCCI") if c in df]
                for key, component in df.groupby(component_keys, sort=False, dropna=False):
                    pair = tuple(key[:2])
                    if pair in source_bad:
                        continue
                    component = component.sort_values("DateDied")
                    alive = component["Alive"].to_numpy(float)
                    dead = component["Dead"].to_numpy(float)
                    exits = float(np.maximum(alive[:-1] - dead[:-1] - alive[1:], 0.).sum())
                    exit_totals[pair] = exit_totals.get(pair, 0.) + exits
                for (age, dose), exits in exit_totals.items():
                    dual_print(f"[KCOR_NONDEATH_EXITS] EnrollmentDate={sh},yob={age},dose={dose},count={exits:g}")

        # Complete extracts may reconstruct a missing total dose by dose.
        # Partial extracts without a supplied inclusive total represent only
        # the available disjoint ages; never mix those with supplied full totals.
        supplied_total = df.YearOfBirth.eq(-2)
        available_only = not MONTE_CARLO_MODE and layout=="disjoint" and total_scope=="partial" and not supplied_total.any()
        available_ages_by_sheet[effective_sheet_name] = available_only or age_mode
        # Coverage describes the raw supplied source groups, before bucketing
        # or display filtering. An explicit zero opening risk is a recorded
        # group, not a missing age/dose cell.
        coverage={}
        if available_only or age_mode:
            components=df[(df.YearOfBirth>0)|(df.YearOfBirth==-1)]
            def group_labels(ages):
                return ",".join(year_of_birth_label(age) if age_mode else str(age)
                                for age in ages) or "none"
            for dose_id,part in components.groupby("Dose"):
                ages=sorted(int(a) for a in part.YearOfBirth.unique())
                opening=part[part.DateDied.eq(pd.Timestamp(enrollment_date))].groupby("YearOfBirth").Alive.sum()
                zeros=sorted(int(a) for a,n in opening.items() if n==0)
                coverage[dose_id] = (group_labels(ages), group_labels(zeros))
        available_coverage_by_sheet[effective_sheet_name]=coverage
        def source_draw(draw):
            # Legacy one-iteration sheets may receive their mc_id only when
            # reporting rows; the validated source was keyed by None.
            return None if None in mc_available else draw
        def is_available(draw=None):
            return mc_available.get(source_draw(draw), False) if MONTE_CARLO_MODE else available_only
        def coverage_for(age,dose,draw=None):
            if MONTE_CARLO_MODE and age > 0:
                return mc_coverage.get(source_draw(draw), {}).get((age, dose), ("none", ""))
            if age != -2 or not (is_available(draw) or age_mode):
                return ("", "")
            return (mc_coverage.get(source_draw(draw),{}) if MONTE_CARLO_MODE else coverage).get(dose,("none","none"))
        def add_pair_coverage(rows):
            draws = rows.mc_id if MONTE_CARLO_MODE and "mc_id" in rows else [None] * len(rows)
            for side in ("num","den"):
                entries=[coverage_for(age,dose,draw) for age,dose,draw in zip(rows.YearOfBirth,rows["Dose_"+side],draws)]
                rows["population_age_groups_"+side]=[x[0] for x in entries]
                rows["population_zero_enrollment_groups_"+side]=[x[1] for x in entries]
            applies=rows.YearOfBirth.eq(-2)&np.asarray([is_available(draw) or age_mode for draw in draws],dtype=bool)
            rows["population_coverage_status"]=np.where(applies,np.where(rows.population_age_groups_num.eq(rows.population_age_groups_den),"same_supplied_age_groups","different_supplied_age_groups"),"")
            return rows
        def population_label(age,draw=None):
            label = year_of_birth_label(age, age_mode or is_available(draw) or (age==-3 and total_scope=="partial"))
            if MONTE_CARLO_MODE:
                label = _mc_population_label(label, age, mc_source_metadata.get(draw, {}))
            return label
        from fixed_cohort_history import invalid_components
        invalid_weight_cells = set()
        weight_dates = pd.date_range(enrollment_date, periods=4, freq="7D")
        if not df.empty:
            donor_rows = df.loc[df.YearOfBirth.gt(0) & df.DateDied.isin(weight_dates)]
            draw_groups = df.groupby("mc_id", sort=False) if MONTE_CARLO_MODE and "mc_id" in df else [(None, df)]
            for draw, full_history in draw_groups:
                donors = donor_rows.loc[donor_rows.index.intersection(full_history.index)]
                horizon = min(full_history.loc[full_history.YearOfBirth.gt(0), "DateDied"].max(), weight_dates[-1])
                bad_weights = set(invalid_components(donors, enrollment_date, horizon, layout))
                columns = ["YearOfBirth", "Dose"] + [c for c in ("Sex", "DCCI") if c in full_history]
                present = pd.MultiIndex.from_frame(donors[columns])
                missing = full_history.YearOfBirth.gt(0) & ~pd.MultiIndex.from_frame(full_history[columns]).isin(present)
                bad_weights.update(full_history.loc[missing, columns[:2]].itertuples(index=False, name=None))
                for age, dose in bad_weights:
                    bucket = age
                    if kcor6_enabled_effective and int(AGE_RANGE or 1) > 1 and not is_source_age_key(age):
                        bucket = (int(age) // int(AGE_RANGE)) * int(AGE_RANGE)
                    invalid_weight_cells.add((draw, bucket, dose))
        if not MONTE_CARLO_MODE and layout == "disjoint" and total_scope == "exhaustive" and not age_mode:
            from fixed_cohort_history import missing_known_younger_totals
            younger = missing_known_younger_totals(df, enrollment_date, source_horizon, source_bad)
            if not younger.empty:
                df = pd.concat([df, younger], ignore_index=True)

        supplied_total = df.YearOfBirth.eq(-2)
        reconstruct_missing = not supplied_total.any() or (layout=="disjoint" and total_scope=="exhaustive")
        if not MONTE_CARLO_MODE and reconstruct_missing:
            if supplied_total.any():
                missing_doses = ~df.Dose.isin(df.loc[supplied_total,"Dose"])
                source = df[missing_doses & ((df.YearOfBirth>0)|(df.YearOfBirth==-1))]
            else:
                source = df[_all_age_source_mask(df)]
            if not source.empty:
                aggregate = source.groupby(["Dose","DateDied"], as_index=False).agg(
                    ISOweekDied=("ISOweekDied","first"), Alive=("Alive","sum"), Dead=("Dead","sum"))
                aggregate["YearOfBirth"] = -2
                for (age,dose), reasons in list(source_bad.items()):
                    if ((source.YearOfBirth==age)&(source.Dose==dose)).any():
                        source_bad.setdefault((-2,dose),[]).extend(reasons)
                df = pd.concat([df,aggregate],ignore_index=True)
        if YEAR_RANGE and not MONTE_CARLO_MODE:
            start_year, end_year = YEAR_RANGE
            df = df[df["YearOfBirth"].isin(SPECIAL_AGGREGATE_YOBS) | df["YearOfBirth"].between(start_year,end_year)
                    | is_source_age_key(df["YearOfBirth"])]
            dual_print(f"[DEBUG] Filtered displayed ages to {start_year}-{end_year}")

        # The sensitivity sweep needs only the all-ages output. Once the full
        # source calendar and every source history have been validated, avoid
        # fitting unrelated ages when an explicit inclusive source is available.
        # For reconstructed all ages retain all source components.
        if sensitivity_all_ages_only and (df["YearOfBirth"].eq(-2).any() or os.environ.get("KCOR_BOOTSTRAP_LAYOUT", "disjoint") == "table8"):
            df = df[_all_age_source_mask(df)].copy()

        # Aggregate across sexes for each dose/date/age combination
        # Optionally bucket YearOfBirth into AGE_RANGE-year bins (e.g., 10 -> 1920, 1930, ...)
        # In MC mode, apply bucketing to individual birth years but preserve YOB=-2 (all ages)
        if kcor6_enabled_effective:
            try:
                if int(AGE_RANGE) and int(AGE_RANGE) > 1:
                    if MONTE_CARLO_MODE:
                        # In MC mode, bucket individual birth years but preserve aggregate/sentinel YOBs.
                        mask_individual = df["YearOfBirth"] >= 0  # Individual birth years (exclude -1, -2)
                        df.loc[mask_individual, "YearOfBirth"] = (df.loc[mask_individual, "YearOfBirth"].astype(int) // int(AGE_RANGE)) * int(AGE_RANGE)
                    else:
                        # Normal mode: bucket individual birth years while preserving aggregate/sentinel YOBs.
                        mask_individual = (df["YearOfBirth"] >= 0) & ~is_source_age_key(df["YearOfBirth"])
                        df.loc[mask_individual, "YearOfBirth"] = (df.loc[mask_individual, "YearOfBirth"].astype(int) // int(AGE_RANGE)) * int(AGE_RANGE)
            except Exception:
                pass
        if MONTE_CARLO_MODE and mc_yob_buckets is not None:
            aggregate_mask = df["YearOfBirth"].isin(SPECIAL_AGGREGATE_YOBS) if MC_INCLUDE_AGGREGATES else pd.Series(False, index=df.index)
            df = df[aggregate_mask | df["YearOfBirth"].isin(mc_yob_buckets)]
            dual_print(f"[DEBUG] Monte Carlo mode: Filtered to YOB buckets {mc_yob_buckets} (aggregates={MC_INCLUDE_AGGREGATES}): {len(df)} rows")
        # Use the validated calendar for aggregation in both modes.
        # MC labels have already been canonicalized and contradictions recorded
        # before any source aggregation; do not merge distinct dates by label.
        groupby_cols_agg2 = ["YearOfBirth", "Dose", "DateDied"]
        if MONTE_CARLO_MODE and "mc_id" in df.columns:
            groupby_cols_agg2 = ["mc_id"] + groupby_cols_agg2
        df = df.groupby(groupby_cols_agg2).agg({
            "ISOweekDied": "first",
            "Alive": "sum",
            "Dead": "sum"
        }).reset_index()
        # Suppress debug message in MC mode (always aggregated, not informative)
        if not MONTE_CARLO_MODE:
            dual_print(f"[DEBUG] Aggregated across sexes: {len(df)} rows")
        
        # A genuinely exhausted cohort may omit its all-zero suffix. Make
        # this support boundary explicit for the reporting calendar, without
        # inventing deaths or treating an incomplete positive-risk suffix as zero.
        if not MONTE_CARLO_MODE:
            exhausted_suffixes = []
            for (age, dose), group in df.groupby(["YearOfBirth", "Dose"], sort=False):
                last = group.sort_values("DateDied").iloc[-1]
                if last.DateDied < source_horizon and last.Alive == last.Dead:
                    dates = pd.date_range(last.DateDied + pd.Timedelta(weeks=1), source_horizon, freq="7D")
                    exhausted_suffixes.append(pd.DataFrame({"YearOfBirth": age, "Dose": dose,
                        "DateDied": dates, "ISOweekDied": dates.strftime("%G-%V"), "Alive": 0, "Dead": 0}))
            if exhausted_suffixes:
                df = pd.concat([df, *exhausted_suffixes], ignore_index=True)
        else:
            # The same verified-exhaustion rule, using each replicate's own
            # raw-source reporting horizon rather than another run's horizon.
            exhausted_suffixes = []
            groups = ["mc_id", "YearOfBirth", "Dose"] if "mc_id" in df else ["YearOfBirth", "Dose"]
            for key, group in df.groupby(groups, sort=False):
                draw = key[0] if len(key) == 3 else None
                age, dose = key[-2:]
                last = group.sort_values("DateDied").iloc[-1]
                horizon = mc_horizons.get(draw)
                if horizon is not None and last.DateDied < horizon and last.Alive == last.Dead:
                    dates = pd.date_range(last.DateDied + pd.Timedelta(weeks=1), horizon, freq="7D")
                    suffix = pd.DataFrame({"YearOfBirth": age, "Dose": dose, "DateDied": dates,
                                           "ISOweekDied": dates.strftime("%G-%V"), "Alive": 0, "Dead": 0})
                    if len(key) == 3:
                        suffix["mc_id"] = draw
                    exhausted_suffixes.append(suffix)
            if exhausted_suffixes:
                df = pd.concat([df, *exhausted_suffixes], ignore_index=True)
        df = df.sort_values(["YearOfBirth","Dose","DateDied"]).reset_index(drop=True)
        # person-time proxy and MR (internal probability per week)
        df["PT"]   = df["Alive"].astype(float).clip(lower=0.0)
        df["Dead"] = df["Dead"].astype(float).clip(lower=0.0)
        df["MR"]   = np.where(df["PT"] > 0, df["Dead"]/df["PT"], np.nan)
        time_group_cols = ["YearOfBirth", "Dose"]
        if MONTE_CARLO_MODE and "mc_id" in df.columns:
            time_group_cols = ["mc_id"] + time_group_cols
        df["t"] = (df["DateDied"] - pd.Timestamp(enrollment_date)).dt.total_seconds() / (7 * 86400.)
        calendar_bad = {key for key, g in df.groupby(time_group_cols, sort=False)
                        if not _complete_week_history(g.sort_values("DateDied")["t"])}
        # Translate invalid source cells into their fitted age group.
        risk_accounting_bad = set()
        iso_calendar_bad = set()
        for key, reasons in source_bad.items():
            age, dose = key[-2:]
            if MONTE_CARLO_MODE and age not in SPECIAL_AGGREGATE_YOBS and not MC_YOB_START <= age <= MC_YOB_END:
                # A hidden component has already invalidated its reconstructed
                # or exhaustive total. It cannot invalidate a displayed bucket
                # merely because the two ages share that bucket's label.
                continue
            if (not MONTE_CARLO_MODE and YEAR_RANGE and age not in SPECIAL_AGGREGATE_YOBS
                    and not is_source_age_key(age) and not YEAR_RANGE[0] <= age <= YEAR_RANGE[1]):
                continue
            bucket = age
            if kcor6_enabled_effective and int(AGE_RANGE or 1) > 1 and age >= 0 and not is_source_age_key(age):
                bucket = (int(age) // int(AGE_RANGE)) * int(AGE_RANGE)
            bucket_key = key[:-2] + (bucket, dose)
            calendar_bad.add(bucket_key)
            if MONTE_CARLO_MODE and any("discordant ISOweekDied and DateDied" in reason for _, reason in reasons):
                iso_calendar_bad.add(bucket_key)
            if any("death-only accounting" in reason or reason in (
                    "invalid component risk/death counts", "unexplained component risk-set increase") for _, reason in reasons):
                risk_accounting_bad.add(bucket_key)
        # If reconstructing an aggregate, an absent component week cannot
        # become an apparently valid aggregate count.
        aggregate_source = df[_all_age_source_mask(df, missing_only=True)]
        for key, g in aggregate_source.groupby(time_group_cols, sort=False):
            if key in calendar_bad:
                aggregate_key = (key[0], -2, key[-1]) if len(key) == 3 else (-2, key[-1])
                calendar_bad.add(aggregate_key)
                if key in risk_accounting_bad:
                    risk_accounting_bad.add(aggregate_key)


        # -------------------------------------------------------------------
        # KCOR 6.0 (gamma-frailty) fits in quiet window
        # -------------------------------------------------------------------
        # Spec: documentation/specs/KCORv6/kcor_6_0_spec.md
        # Fit method: nonlinear least squares in cumulative-hazard space on quiet-window points.
        # Observed hazard increments: hazard_from_mr(MR)  (ΔH = -log(1 - MR))
        # Time axis: t = weeks since enrollment
        # Skip weeks: hazard_eff = 0 for t < DYNAMIC_HVE_SKIP_WEEKS
        #
        # KCOR6 fits run in all modes (including Monte Carlo).
        if kcor6_enabled_effective:
            try:
                # Both per-age fits and presentation use the same calendar.
                iso_parts = df["DateDied"].dt.isocalendar()
                iso_int_series = (iso_parts.year.astype(int) * 100 + iso_parts.week.astype(int))
            except Exception as e:
                if MONTE_CARLO_MODE:
                    dual_print(f"[DEBUG] Exception creating iso_int_series: {e}")
                    import traceback
                    dual_print(f"[DEBUG] Traceback: {traceback.format_exc()}")
                iso_int_series = None

            # Track if header has been printed for this enrollment date
            _header_printed_for_enrollment = False
            
            def _log_kcor6_fit(
                enroll_label,
                yob_val,
                dose_val,
                k_hat,
                theta_hat,
                rmse_h,
                n_obs,
                success,
                note,
                hspan_hobs=np.nan,
                relrmse_hspan=np.nan,
                z_end=np.nan,
                mc_id_val=None,
            ):
                nonlocal _header_printed_for_enrollment
                
                # Print header on first call for this enrollment date
                if not _header_printed_for_enrollment:
                    if MONTE_CARLO_MODE and mc_id_val is not None:
                        dual_print("enroll | iter | YoB | dose | theta | k | relRMSE | bins")
                    else:
                        dual_print("enroll | YoB | dose | theta | k | relRMSE | bins")
                    dual_print("-" * 70)
                    _header_printed_for_enrollment = True
                
                # Format values for tabular output
                # Format theta: use regular number if > 0.01, otherwise scientific notation
                if np.isfinite(theta_hat):
                    theta_val = float(theta_hat)
                    if theta_val > 0.01:
                        th_str = f"{theta_val:.1f}"
                    else:
                        th_str = f"{theta_val:.6e}"
                else:
                    th_str = "nan"
                k_str = f"{float(k_hat):.6e}" if np.isfinite(k_hat) else "nan"
                rel_str = f"{float(relrmse_hspan):.6e}" if np.isfinite(relrmse_hspan) else "nan"
                
                # Print tabular row
                if MONTE_CARLO_MODE and mc_id_val is not None:
                    dual_print(f"{enroll_label} | {int(mc_id_val)} | {int(yob_val)} | {int(dose_val)} | {th_str} | {k_str} | {rel_str} | {int(n_obs)}")
                else:
                    dual_print(f"{enroll_label} | {int(yob_val)} | {int(dose_val)} | {th_str} | {k_str} | {rel_str} | {int(n_obs)}")

                if "near_tied_gap_fit" in note:
                    dual_print(f"[KCOR7_NEAR_TIED_GAP_FIT] enroll={enroll_label}, "
                               f"yob={int(yob_val)}, dose={int(dose_val)} | {note}")

            # Fit per (YearOfBirth, Dose) cohort
            _gcf = get_gompertz_theta_fit_config()
            # CRITICAL FIX: Include mc_id in groupby for Monte Carlo mode so each iteration gets its own fit
            # CRITICAL FIX: Exclude YearOfBirth=-2 (all-ages) from per-age loop - it's computed separately below
            df_per_age = df[df["YearOfBirth"] != -2].copy()
            groupby_fit = ["YearOfBirth", "Dose"]
            if MONTE_CARLO_MODE and "mc_id" in df_per_age.columns:
                groupby_fit = ["mc_id"] + groupby_fit
            for key, g in df_per_age.groupby(groupby_fit, sort=False):
                # Extract yob, dose, and mc_id from key
                if MONTE_CARLO_MODE and "mc_id" in df.columns:
                    mc_id_fit, yob, dose = key[0], key[1], key[2]
                else:
                    yob, dose = key[0], key[1]
                    mc_id_fit = None
                g_sorted = g.sort_values("DateDied")
                t_vals = g_sorted["t"].to_numpy(dtype=float)
                mr_vals = g_sorted["MR"].to_numpy(dtype=float)
                dead_vals = g_sorted["Dead"].to_numpy(dtype=float) if "Dead" in g_sorted.columns else np.zeros_like(t_vals, dtype=float)
                hazard_obs = hazard_from_mr(mr_vals)
                hazard_eff = np.where(t_vals >= float(DYNAMIC_HVE_SKIP_WEEKS), hazard_obs, 0.0)
                H_obs = np.cumsum(hazard_eff)
                
                # Debug: check for NaN in hazard calculation
                if MONTE_CARLO_MODE and np.any(np.isnan(H_obs)):
                    nan_count_hazard_obs = np.sum(np.isnan(hazard_obs))
                    nan_count_hazard_eff = np.sum(np.isnan(hazard_eff))
                    nan_count_H_obs = np.sum(np.isnan(H_obs))
                    nan_count_mr = np.sum(np.isnan(mr_vals))
                    dual_print(f"[DEBUG] NaN in hazard calculation: enroll={effective_sheet_name}, yob={yob}, dose={dose}")
                    dual_print(f"  NaN in mr_vals: {nan_count_mr}/{len(mr_vals)}")
                    dual_print(f"  NaN in hazard_obs: {nan_count_hazard_obs}/{len(hazard_obs)}")
                    dual_print(f"  NaN in hazard_eff: {nan_count_hazard_eff}/{len(hazard_eff)}")
                    dual_print(f"  NaN in H_obs: {nan_count_H_obs}/{len(H_obs)}")
                    if nan_count_mr > 0:
                        dual_print(f"  MR range: {np.nanmin(mr_vals)} to {np.nanmax(mr_vals)}")
                    if nan_count_hazard_obs > 0:
                        dual_print(f"  hazard_obs range: {np.nanmin(hazard_obs)} to {np.nanmax(hazard_obs)}")
                    if 'PT' in g_sorted.columns:
                        pt_vals = g_sorted["PT"].to_numpy(dtype=float)
                        nan_count_pt = np.sum(np.isnan(pt_vals) | (pt_vals <= 0))
                        dual_print(f"  PT <= 0 or NaN: {nan_count_pt}/{len(pt_vals)}")
                    if 'Dead' in g_sorted.columns:
                        dead_vals = g_sorted["Dead"].to_numpy(dtype=float)
                        dual_print(f"  Dead range: {np.nanmin(dead_vals)} to {np.nanmax(dead_vals)}")

                if iso_int_series is not None:
                    iso_int = iso_int_series.loc[g_sorted.index].to_numpy(dtype=float)
                else:
                    iso_int = None

                quiet_mask, theta_source, quiet_window_label = _build_theta_quiet_mask(iso_int, t_vals)
                t_rebased = t_vals - float(DYNAMIC_HVE_SKIP_WEEKS)
                (k_hat, theta_hat), diag = fit_theta0_gompertz(
                    hazard_eff,
                    t_rebased,
                    quiet_mask,
                    _gcf["k_anchor_weeks"],
                    _gcf["gamma_per_week"],
                    deaths_arr=dead_vals,
                    risk_arr=g_sorted["Alive"].to_numpy(float),
                    iso_week=iso_int,
                    history_complete=((int(mc_id_fit), int(yob), int(dose)) if MONTE_CARLO_MODE and mc_id_fit is not None
                                      else (int(yob), int(dose))) not in calendar_bad,
                )
                fit_mask = diag.get("fit_mask_theta") if isinstance(diag, dict) else None
                if fit_mask is None or np.asarray(fit_mask).shape != t_vals.shape:
                    fit_mask = np.zeros_like(t_vals, dtype=bool)
                else:
                    fit_mask = np.asarray(fit_mask, dtype=bool)
                t_fit = t_vals[fit_mask]
                H_fit = H_obs[fit_mask]

                theta0_raw = float(diag.get("theta0_raw", theta_hat)) if isinstance(diag, dict) and np.isfinite(diag.get("theta0_raw", np.nan)) else (float(theta_hat) if np.isfinite(theta_hat) else np.nan)
                rmse_h = diag.get("rmse_hazard", np.nan) if isinstance(diag, dict) else np.nan
                n_obs = int(diag.get("n_fit", diag.get("n_obs", 0))) if isinstance(diag, dict) else 0
                success = bool(diag.get("success", False)) if isinstance(diag, dict) else False
                note = str(diag.get("message", "") or "") if isinstance(diag, dict) else ""
                if isinstance(diag, dict) and diag.get("anchor_only"):
                    dual_print(
                        f"[KCOR7_THETA_ANCHOR_ONLY] enroll={effective_sheet_name}, yob={int(yob)}, dose={int(dose)}, "
                        f"n_fit={diag.get('n_fit', 0)}"
                    )
                if isinstance(diag, dict) and bool(diag.get("identifiability_flag", False)):
                    dual_print(
                        f"[KCOR7_WEAK_IDENTIFIABILITY] enroll={effective_sheet_name}, yob={int(yob)}, dose={int(dose)}, "
                        f"n_fit={diag.get('n_fit', 0)}, status={diag.get('status', '')}"
                    )
                    note = f"{note} | weak_identifiability".strip(" |")
                if isinstance(diag, dict) and bool(diag.get("delta_negative_clamped", False)):
                    dual_print(
                        f"[KCOR7_DELTA_NEGATIVE_CLAMPED] enroll={effective_sheet_name}, yob={int(yob)}, dose={int(dose)}"
                    )
                    note = f"{note} | delta_negative_clamped".strip(" |")
                if isinstance(diag, dict) and bool(diag.get("insufficient_signal", False)):
                    dual_print(
                        f"[KCOR7_INSUFFICIENT_SIGNAL] enroll={effective_sheet_name}, yob={int(yob)}, dose={int(dose)}"
                    )
                    note = f"{note} | insufficient_signal".strip(" |")
                if isinstance(diag, dict) and bool(diag.get("insufficient_deaths", False)):
                    qd = float(diag.get("total_quiet_deaths", np.nan))
                    qd_str = f"{qd:.1f}" if np.isfinite(qd) else "nan"
                    dual_print(
                        f"[KCOR7_INSUFFICIENT_DEATHS] enroll={effective_sheet_name}, yob={int(yob)}, dose={int(dose)}, "
                        f"quiet_deaths={qd_str} -> theta0_applied=0.0"
                    )
                    note = f"{note} | insufficient_deaths".strip(" |")
                if isinstance(diag, dict) and bool(diag.get("bad_fit", False)):
                    rel = float(diag.get("relRMSE_hazard_fit", np.nan))
                    rel_str = f"{rel:.6g}" if np.isfinite(rel) else "nan"
                    dual_print(
                        f"[KCOR7_BAD_FIT] enroll={effective_sheet_name}, yob={int(yob)}, dose={int(dose)}, "
                        f"relRMSE_hazard_fit={rel_str} -> theta0_applied=0.0"
                    )
                    note = f"{note} | bad_fit".strip(" |")

                # Precompute span-relative RMSE for degeneracy guard before inversion
                try:
                    if len(H_fit) >= 2 and np.isfinite(H_fit[-1]) and np.isfinite(H_fit[0]):
                        hspan_hobs = float(H_fit[-1] - H_fit[0])
                    else:
                        hspan_hobs = np.nan
                except Exception:
                    hspan_hobs = np.nan
                relrmse_hspan = diag.get("relRMSE_hazard_fit", np.nan) if isinstance(diag, dict) else np.nan
                try:
                    if not np.isfinite(relrmse_hspan) and np.isfinite(rmse_h) and np.isfinite(hspan_hobs):
                        relrmse_hspan = float(rmse_h / max(hspan_hobs, EPS))
                except Exception:
                    if not np.isfinite(relrmse_hspan):
                        relrmse_hspan = np.nan
                
                # Print debug output only if we got 0 bins (diagnostic for NaN issue)
                if MONTE_CARLO_MODE and n_obs == 0:
                    if iso_int_series is None:
                        dual_print(f"[DEBUG] KCOR6 fit FAILED: enroll={effective_sheet_name}, yob={yob}, dose={dose}")
                        dual_print(f"  ERROR: iso_int_series is None - cannot check quiet window!")
                        dual_print(f"  ISOweekDied column present: {'ISOweekDied' in df.columns}")
                        dual_print(f"  Data shape: {len(g_sorted)} rows")
                    else:
                        iso_int_debug = iso_int_series.loc[g_sorted.index].to_numpy(dtype=float)
                        valid_iso_debug = np.isfinite(iso_int_debug)
                        if np.any(valid_iso_debug):
                            iso_min = int(np.nanmin(iso_int_debug[valid_iso_debug]))
                            iso_max = int(np.nanmax(iso_int_debug[valid_iso_debug]))
                            dual_print(f"[DEBUG] KCOR6 fit FAILED: enroll={effective_sheet_name}, yob={yob}, dose={dose}")
                            dual_print(f"  ISO weeks in data: {iso_min} to {iso_max}")
                            dual_print(f"  Quiet windows source: {theta_source}")
                            dual_print(f"  Quiet windows: {quiet_window_label}")
                            dual_print(f"  Quiet mask matches: {np.sum(quiet_mask)}/{len(quiet_mask)}")
                            dual_print(f"  t_vals >= DYNAMIC_HVE_SKIP_WEEKS ({DYNAMIC_HVE_SKIP_WEEKS}): {np.sum(t_vals >= float(DYNAMIC_HVE_SKIP_WEEKS))}/{len(t_vals)}")
                            dual_print(f"  Fit mask (theta fit): {np.sum(fit_mask)}/{len(fit_mask)} points")
                            dual_print(f"  t_fit range: {t_fit.min() if len(t_fit) > 0 else 'N/A'} to {t_fit.max() if len(t_fit) > 0 else 'N/A'}")
                            dual_print(f"  H_fit range: {H_fit.min() if len(H_fit) > 0 else 'N/A'} to {H_fit.max() if len(H_fit) > 0 else 'N/A'}")
                        else:
                            dual_print(f"[DEBUG] KCOR6 fit FAILED: enroll={effective_sheet_name}, yob={yob}, dose={dose}")
                            dual_print(f"  ERROR: No valid ISO week values found in iso_int_series!")
                            dual_print(f"  ISOweekDied sample: {g_sorted['ISOweekDied'].head(3).tolist() if 'ISOweekDied' in g_sorted.columns else 'N/A'}")

                # Compute normalized cumulative hazard H0 for diagnostics
                theta = 0.0
                if isinstance(diag, dict) and bool(diag.get("success", False)) and np.isfinite(theta_hat) and float(theta_hat) >= 0.0:
                    theta = float(theta_hat)
                total_quiet_deaths = (
                    float(diag.get("total_quiet_deaths", np.nan))
                    if isinstance(diag, dict)
                    else np.nan
                )
                lowdeath_flag = bool(diag.get("insufficient_deaths", False)) if isinstance(diag, dict) else False
                theta, degenerate_flag, degenerate_reason = _apply_theta_degenerate_guard(theta, theta_degen_cfg)
                if degenerate_flag:
                    note = f"{note} | degenerate_fit: {degenerate_reason}".strip(" |")
                    _log_kcor7_degenerate_or_unidentifiable(
                        degenerate_flag,
                        theta0_raw,
                        k_hat,
                        _gcf["gamma_per_week"],
                        float(theta_degen_cfg.get("theta0_max", 500.0)),
                        effective_sheet_name,
                        int(yob),
                        int(dose),
                        relrmse_hspan,
                        theta,
                        dual_print,
                    )
                # Shape diagnostics are computed after the active normalization.
                fit_diagnostics = None

                # Extra diagnostics for auditability:
                # - Hspan_Hobs: observed cumulative hazard span over quiet-window fit points
                # - relRMSE_HobsSpan: RMSE / Hspan_Hobs (unitless)
                # - z_end: theta_applied * H_obs(t_end) proxy for correction strength
                try:
                    if len(t_fit) >= 1 and np.isfinite(k_hat) and np.isfinite(theta):
                        h_end_model = float(H_fit[-1])
                        z_end = float(float(theta) * h_end_model) if np.isfinite(h_end_model) else np.nan
                    else:
                        z_end = np.nan
                except Exception:
                    z_end = np.nan

                # Use effective_sheet_name (enrollment date) instead of sh (iteration number) in MC mode
                enroll_label_for_log = effective_sheet_name if MONTE_CARLO_MODE else sh
                _log_kcor6_fit(
                    enroll_label_for_log,
                    yob,
                    dose,
                    k_hat,
                    theta,
                    rmse_h,
                    n_obs,
                    success,
                    note,
                    hspan_hobs=hspan_hobs,
                    relrmse_hspan=relrmse_hspan,
                    z_end=z_end,
                    mc_id_val=mc_id_fit,
                )

                identifiability_flag = bool(diag.get("identifiability_flag", False)) if isinstance(diag, dict) else False
                diag_status = str(diag.get("status", "")) if isinstance(diag, dict) else ""
                insufficient_signal_flag = bool(diag.get("insufficient_signal", False)) if isinstance(diag, dict) else False
                not_identified_flag = bool(
                    identifiability_flag
                    or (not bool(success))
                    or (diag_status in ("insufficient_data", "error", "weak_identifiability", "incomplete_profile"))
                )
                if not_identified_flag:
                    theta0_status = "NOT_IDENTIFIED"
                elif bool(lowdeath_flag):
                    theta0_status = "INSUFFICIENT_DEATHS"
                elif insufficient_signal_flag:
                    theta0_status = "INSUFFICIENT_SIGNAL"
                elif diag.get("theta_hit_bound", False):
                    theta0_status = "THETA_UPPER_BOUND"
                elif diag.get("k_hit_bound", False):
                    theta0_status = "BASELINE_RATE_BOUND"
                else:
                    theta0_status = "OK"

                params_dict = {
                    "k_hat": float(k_hat) if np.isfinite(k_hat) else np.nan,
                    "theta_hat": float(theta) if np.isfinite(theta) else np.nan,
                    "theta0_hat": float(theta) if np.isfinite(theta) else np.nan,
                    "theta0_init": float(diag.get("theta0_init", np.nan)) if isinstance(diag, dict) else np.nan,
                    "theta0_raw": float(theta0_raw) if np.isfinite(theta0_raw) else np.nan,
                    "theta_applied": float(theta) if np.isfinite(theta) else np.nan,
                    "total_quiet_deaths": float(total_quiet_deaths) if np.isfinite(total_quiet_deaths) else np.nan,
                    "insufficient_deaths": bool(lowdeath_flag),
                    "degenerate_fit": bool(degenerate_flag),
                    "theta_source": str(theta_source),
                    "quiet_window": str(quiet_window_label),
                    "rmse_Hobs": float(rmse_h) if np.isfinite(rmse_h) else np.nan,
                    "fit_residual_rms": float(rmse_h) if np.isfinite(rmse_h) else np.nan,
                    "fit_residual_max": float(diag.get("fit_residual_max", np.nan)) if isinstance(diag, dict) else np.nan,
                    "Hspan_Hobs": float(hspan_hobs) if np.isfinite(hspan_hobs) else np.nan,
                    "relRMSE_HobsSpan": float(relrmse_hspan) if np.isfinite(relrmse_hspan) else np.nan,
                    "relRMSE_hazard_fit": float(diag.get("relRMSE_hazard_fit", np.nan)) if isinstance(diag, dict) else np.nan,
                    "sampling_diagnostic": {key:diag[key] for key in ("sampling_weeks","sampling_flag","sampling_min_tail","sampling_threshold","sampling_n","sampling_pearson_sum","legacy_relative_error_flag") if key in diag},
                    "theta_fit_status": diag_status,
                    "profile_unresolved_candidates": int(diag.get("profile_unresolved_candidates", 0)),
                    "near_tied_theta": diag.get("near_tied_theta"),
                    "near_tied_relative_loss": diag.get("near_tied_relative_loss"),
                    "identifiability_flag": identifiability_flag,
                    "z_end": float(z_end) if np.isfinite(z_end) else np.nan,
                    "n_obs": int(n_obs),
                    "n_quiet_bins": int(diag.get("n_quiet_bins", n_obs)) if isinstance(diag, dict) else int(n_obs),
                    "n_quiet_bins_prewave": int(diag.get("n_quiet_bins_prewave", 0)) if isinstance(diag, dict) else 0,
                    "h_obs_quiet_slope": float(diag.get("h_obs_quiet_slope", np.nan)) if isinstance(diag, dict) else np.nan,
                    "h_obs_first4_mean": float(diag.get("h_obs_first4_mean", np.nan)) if isinstance(diag, dict) else np.nan,
                    "h_obs_last4_mean": float(diag.get("h_obs_last4_mean", np.nan)) if isinstance(diag, dict) else np.nan,
                    "h_obs_first4_vs_last4_ratio": float(diag.get("h_obs_first4_vs_last4_ratio", np.nan)) if isinstance(diag, dict) else np.nan,
                    "quiet_window_duration_weeks": float(diag.get("quiet_window_duration_weeks", np.nan)) if isinstance(diag, dict) else np.nan,
                    "k_hat_first4": float(diag.get("k_hat_first4", np.nan)) if isinstance(diag, dict) else np.nan,
                    "k_hat_last4": float(diag.get("k_hat_last4", np.nan)) if isinstance(diag, dict) else np.nan,
                    "n_iter": int(diag.get("n_iter", diag.get("n_iterations", 0))) if isinstance(diag, dict) else 0,
                    "delta_negative": bool(diag.get("delta_negative", False)) if isinstance(diag, dict) else False,
                    "insufficient_signal": insufficient_signal_flag,
                    "theta_hit_bound": bool(diag.get("theta_hit_bound", False)) if isinstance(diag, dict) else False,
                    "gap_first_pass": diag.get("gap_first_pass"),
                    "gap_seed_status": diag.get("gap_seed_status", "not_assessed"),
                    "seed_theta_hit_bound": diag.get("seed_theta_hit_bound"),
                    "seed_baseline_hit_bound": diag.get("seed_baseline_hit_bound"),
                    "delta_raw_values": list(diag.get("delta_raw_values", [])) if isinstance(diag, dict) else [],
                    "delta_applied_values": list(diag.get("delta_applied_values", [])) if isinstance(diag, dict) else [],
                    "delta_raw_scale": str(diag.get("delta_raw_scale", "baseline_exposure")) if isinstance(diag, dict) else "baseline_exposure",
                    "shape_quiet_weeks": t_vals[np.asarray(quiet_mask, bool)].tolist(),
                    "quiet_window_start": float(diag.get("quiet_window_start", np.nan)) if isinstance(diag, dict) else np.nan,
                    "quiet_window_end": float(diag.get("quiet_window_end", np.nan)) if isinstance(diag, dict) else np.nan,
                    "theta0_status": theta0_status,
                    "success": bool(success),
                    "note": str(note),
                }
                
                # Add fit diagnostics if available
                if fit_diagnostics is not None:
                    params_dict.update({
                        "mean": fit_diagnostics["mean"],
                        "sd": fit_diagnostics["sd"],
                        "max_abs_dev": fit_diagnostics["max_abs_dev"],
                        "drift_per_year": fit_diagnostics["drift_per_year"],
                        "n_bins": fit_diagnostics["n_bins"],
                    })
                else:
                    params_dict.update({
                        "mean": np.nan,
                        "sd": np.nan,
                        "max_abs_dev": np.nan,
                        "drift_per_year": np.nan,
                        "n_bins": int(n_obs),
                    })
                
                # Store params with mc_id in key for Monte Carlo mode
                if MONTE_CARLO_MODE and mc_id_fit is not None:
                    kcor6_params_map[(effective_sheet_name, int(mc_id_fit), int(yob), int(dose))] = params_dict
                else:
                    kcor6_params_map[(sh, int(yob), int(dose))] = params_dict

            # Fit All Ages cohort (YearOfBirth = -2) aggregated across YoB groups, per Dose
            try:
                if MONTE_CARLO_MODE and not MC_INCLUDE_AGGREGATES:
                    raise StopIteration
                # Fit the same supplied or reconstructed cohort used for normalization.
                all_ages_mask = df.YearOfBirth.eq(-2) if MONTE_CARLO_MODE else _all_age_source_mask(df)
                df_for_all_ages = df[all_ages_mask].copy()
                if not df_for_all_ages.empty:
                    # CRITICAL FIX: Include mc_id in groupby for Monte Carlo mode
                    groupby_all_ages_agg = ["Dose", "DateDied"]
                    if MONTE_CARLO_MODE and "mc_id" in df_for_all_ages.columns:
                        groupby_all_ages_agg = ["mc_id"] + groupby_all_ages_agg
                    all_ages = df_for_all_ages.groupby(groupby_all_ages_agg, sort=False).agg({
                        "Alive": "sum",
                        "Dead": "sum",
                    }).reset_index()
                    # CRITICAL FIX: Include mc_id in sort and groupby for cumulative count
                    sort_cols = ["Dose", "DateDied"]
                    groupby_t = ["Dose"]
                    if MONTE_CARLO_MODE and "mc_id" in all_ages.columns:
                        sort_cols = ["mc_id"] + sort_cols
                        groupby_t = ["mc_id"] + groupby_t
                    all_ages = all_ages.sort_values(sort_cols).reset_index(drop=True)
                    all_ages["PT"] = all_ages["Alive"].astype(float).clip(lower=0.0)
                    all_ages["Dead"] = all_ages["Dead"].astype(float).clip(lower=0.0)
                    all_ages["MR"] = np.where(all_ages["PT"] > 0, all_ages["Dead"] / all_ages["PT"], np.nan)
                    all_ages["t"] = (all_ages["DateDied"] - pd.Timestamp(enrollment_date)).dt.total_seconds() / (7 * 86400.)

                    iso_parts_all = all_ages["DateDied"].dt.isocalendar()
                    iso_int_all = (iso_parts_all.year.astype(int) * 100 + iso_parts_all.week.astype(int)).to_numpy(dtype=int)

                    # CRITICAL FIX: Group by Dose first, then mc_id in Monte Carlo mode
                    # This ensures all iterations for each dose are processed together (matching per-age pattern)
                    groupby_all_ages_fit = ["Dose"]
                    if MONTE_CARLO_MODE and "mc_id" in all_ages.columns:
                        groupby_all_ages_fit = groupby_all_ages_fit + ["mc_id"]  # Dose first, then mc_id
                    # Sort the groups to ensure consistent ordering: dose 0 (all iterations), then dose 1, etc.
                    all_ages_sorted = all_ages.sort_values(["Dose"] + (["mc_id"] if MONTE_CARLO_MODE and "mc_id" in all_ages.columns else []))
                    for key, g in all_ages_sorted.groupby(groupby_all_ages_fit, sort=False):
                        # Extract dose and mc_id from key
                        if MONTE_CARLO_MODE and "mc_id" in all_ages.columns:
                            dose, mc_id_all = key[0], key[1]  # Dose is first, mc_id is second
                        else:
                            dose = key[0] if isinstance(key, tuple) else key
                            mc_id_all = None
                        g_sorted = g.sort_values("DateDied")
                        t_vals = g_sorted["t"].to_numpy(dtype=float)
                        mr_vals = g_sorted["MR"].to_numpy(dtype=float)
                        dead_vals = g_sorted["Dead"].to_numpy(dtype=float) if "Dead" in g_sorted.columns else np.zeros_like(t_vals, dtype=float)
                        hazard_obs = hazard_from_mr(mr_vals)
                        hazard_eff = np.where(t_vals >= float(DYNAMIC_HVE_SKIP_WEEKS), hazard_obs, 0.0)
                        H_obs = np.cumsum(hazard_eff)

                        iso_int = iso_int_all[g_sorted.index.to_numpy(dtype=int)]
                        quiet_mask, theta_source, quiet_window_label = _build_theta_quiet_mask(iso_int, t_vals)
                        t_rebased_aa = t_vals - float(DYNAMIC_HVE_SKIP_WEEKS)
                        (k_hat, theta_hat), diag = fit_theta0_gompertz(
                            hazard_eff,
                            t_rebased_aa,
                            quiet_mask,
                            _gcf["k_anchor_weeks"],
                            _gcf["gamma_per_week"],
                            deaths_arr=dead_vals,
                            risk_arr=g_sorted["Alive"].to_numpy(float),
                            iso_week=iso_int,
                            history_complete=((int(mc_id_all), -2, int(dose)) if MONTE_CARLO_MODE and mc_id_all is not None
                                              else (-2, int(dose))) not in calendar_bad and _complete_week_history(t_vals),
                        )
                        fit_mask = diag.get("fit_mask_theta") if isinstance(diag, dict) else None
                        if fit_mask is None or np.asarray(fit_mask).shape != t_vals.shape:
                            fit_mask = np.zeros_like(t_vals, dtype=bool)
                        else:
                            fit_mask = np.asarray(fit_mask, dtype=bool)

                        theta0_raw = float(diag.get("theta0_raw", theta_hat)) if isinstance(diag, dict) and np.isfinite(diag.get("theta0_raw", np.nan)) else (float(theta_hat) if np.isfinite(theta_hat) else np.nan)
                        rmse_h = diag.get("rmse_hazard", np.nan) if isinstance(diag, dict) else np.nan
                        n_obs = int(diag.get("n_fit", diag.get("n_obs", 0))) if isinstance(diag, dict) else 0
                        success = bool(diag.get("success", False)) if isinstance(diag, dict) else False
                        note = str(diag.get("message", "") or "") if isinstance(diag, dict) else ""
                        if isinstance(diag, dict) and diag.get("anchor_only"):
                            dual_print(
                                f"[KCOR7_THETA_ANCHOR_ONLY] enroll={effective_sheet_name}, yob=-2, dose={int(dose)}, "
                                f"n_fit={diag.get('n_fit', 0)}"
                            )
                        if isinstance(diag, dict) and bool(diag.get("identifiability_flag", False)):
                            dual_print(
                                f"[KCOR7_WEAK_IDENTIFIABILITY] enroll={effective_sheet_name}, yob=-2, dose={int(dose)}, "
                                f"n_fit={diag.get('n_fit', 0)}, status={diag.get('status', '')}"
                            )
                            note = f"{note} | weak_identifiability".strip(" |")
                        if isinstance(diag, dict) and bool(diag.get("delta_negative_clamped", False)):
                            dual_print(
                                f"[KCOR7_DELTA_NEGATIVE_CLAMPED] enroll={effective_sheet_name}, yob=-2, dose={int(dose)}"
                            )
                            note = f"{note} | delta_negative_clamped".strip(" |")
                        if isinstance(diag, dict) and bool(diag.get("insufficient_signal", False)):
                            dual_print(
                                f"[KCOR7_INSUFFICIENT_SIGNAL] enroll={effective_sheet_name}, yob=-2, dose={int(dose)}"
                            )
                            note = f"{note} | insufficient_signal".strip(" |")
                        if isinstance(diag, dict) and bool(diag.get("insufficient_deaths", False)):
                            qd = float(diag.get("total_quiet_deaths", np.nan))
                            qd_str = f"{qd:.1f}" if np.isfinite(qd) else "nan"
                            dual_print(
                                f"[KCOR7_INSUFFICIENT_DEATHS] enroll={effective_sheet_name}, yob=-2, dose={int(dose)}, "
                                f"quiet_deaths={qd_str} -> theta0_applied=0.0"
                            )
                            note = f"{note} | insufficient_deaths".strip(" |")
                        if isinstance(diag, dict) and bool(diag.get("bad_fit", False)):
                            rel = float(diag.get("relRMSE_hazard_fit", np.nan))
                            rel_str = f"{rel:.6g}" if np.isfinite(rel) else "nan"
                            dual_print(
                                f"[KCOR7_BAD_FIT] enroll={effective_sheet_name}, yob=-2, dose={int(dose)}, "
                                f"relRMSE_hazard_fit={rel_str} -> theta0_applied=0.0"
                            )
                            note = f"{note} | bad_fit".strip(" |")

                        # Extra diagnostics + degeneracy guard (pre-inversion)
                        try:
                            t_fit = t_vals[fit_mask]
                            H_fit = H_obs[fit_mask]
                            if len(H_fit) >= 2 and np.isfinite(H_fit[-1]) and np.isfinite(H_fit[0]):
                                hspan_hobs = float(H_fit[-1] - H_fit[0])
                            else:
                                hspan_hobs = np.nan
                        except Exception:
                            hspan_hobs = np.nan

                        relrmse_hspan = diag.get("relRMSE_hazard_fit", np.nan) if isinstance(diag, dict) else np.nan
                        try:
                            if not np.isfinite(relrmse_hspan) and np.isfinite(rmse_h) and np.isfinite(hspan_hobs):
                                relrmse_hspan = float(rmse_h / max(hspan_hobs, EPS))
                        except Exception:
                            if not np.isfinite(relrmse_hspan):
                                relrmse_hspan = np.nan

                        # Compute normalized cumulative hazard H0 for diagnostics
                        theta = 0.0
                        if isinstance(diag, dict) and bool(diag.get("success", False)) and np.isfinite(theta_hat) and float(theta_hat) >= 0.0:
                            theta = float(theta_hat)
                        total_quiet_deaths = (
                            float(diag.get("total_quiet_deaths", np.nan))
                            if isinstance(diag, dict)
                            else np.nan
                        )
                        lowdeath_flag = bool(diag.get("insufficient_deaths", False)) if isinstance(diag, dict) else False
                        theta, degenerate_flag, degenerate_reason = _apply_theta_degenerate_guard(theta, theta_degen_cfg)
                        if degenerate_flag:
                            note = f"{note} | degenerate_fit: {degenerate_reason}".strip(" |")
                            _log_kcor7_degenerate_or_unidentifiable(
                                degenerate_flag,
                                theta0_raw,
                                k_hat,
                                _gcf["gamma_per_week"],
                                float(theta_degen_cfg.get("theta0_max", 500.0)),
                                effective_sheet_name,
                                -2,
                                int(dose),
                                relrmse_hspan,
                                theta,
                                dual_print,
                            )

                        # Shape diagnostics are computed after active normalization.
                        
                        # Compute fit diagnostics
                        fit_diagnostics = None

                        try:
                            if len(t_fit) >= 1 and np.isfinite(k_hat) and np.isfinite(theta):
                                h_end_model = float(H_fit[-1])
                                z_end = float(float(theta) * h_end_model) if np.isfinite(h_end_model) else np.nan
                            else:
                                z_end = np.nan
                        except Exception:
                            z_end = np.nan

                        # Use effective_sheet_name (enrollment date) instead of sh (iteration number) in MC mode
                        enroll_label_all_ages = effective_sheet_name if MONTE_CARLO_MODE else sh
                        _log_kcor6_fit(
                            enroll_label_all_ages,
                            -2,
                            int(dose),
                            k_hat,
                            theta,
                            rmse_h,
                            n_obs,
                            success,
                            note,
                            hspan_hobs=hspan_hobs,
                            relrmse_hspan=relrmse_hspan,
                            z_end=z_end,
                            mc_id_val=mc_id_all,
                        )
                        identifiability_flag = bool(diag.get("identifiability_flag", False)) if isinstance(diag, dict) else False
                        diag_status = str(diag.get("status", "")) if isinstance(diag, dict) else ""
                        insufficient_signal_flag = bool(diag.get("insufficient_signal", False)) if isinstance(diag, dict) else False
                        not_identified_flag = bool(
                            identifiability_flag
                            or (not bool(success))
                            or (diag_status in ("insufficient_data", "error", "weak_identifiability", "incomplete_profile"))
                        )
                        if not_identified_flag:
                            theta0_status = "NOT_IDENTIFIED"
                        elif bool(lowdeath_flag):
                            theta0_status = "INSUFFICIENT_DEATHS"
                        elif insufficient_signal_flag:
                            theta0_status = "INSUFFICIENT_SIGNAL"
                        elif diag.get("theta_hit_bound", False):
                            theta0_status = "THETA_UPPER_BOUND"
                        elif diag.get("k_hit_bound", False):
                            theta0_status = "BASELINE_RATE_BOUND"
                        else:
                            theta0_status = "OK"
                        params_dict = {
                            "k_hat": float(k_hat) if np.isfinite(k_hat) else np.nan,
                            "theta_hat": float(theta) if np.isfinite(theta) else np.nan,
                            "theta0_hat": float(theta) if np.isfinite(theta) else np.nan,
                            "theta0_init": float(diag.get("theta0_init", np.nan)) if isinstance(diag, dict) else np.nan,
                            "theta0_raw": float(theta0_raw) if np.isfinite(theta0_raw) else np.nan,
                            "theta_applied": float(theta) if np.isfinite(theta) else np.nan,
                            "total_quiet_deaths": float(total_quiet_deaths) if np.isfinite(total_quiet_deaths) else np.nan,
                            "insufficient_deaths": bool(lowdeath_flag),
                            "degenerate_fit": bool(degenerate_flag),
                            "theta_source": str(theta_source),
                            "quiet_window": str(quiet_window_label),
                            "rmse_Hobs": float(rmse_h) if np.isfinite(rmse_h) else np.nan,
                            "fit_residual_rms": float(rmse_h) if np.isfinite(rmse_h) else np.nan,
                            "fit_residual_max": float(diag.get("fit_residual_max", np.nan)) if isinstance(diag, dict) else np.nan,
                            "Hspan_Hobs": float(hspan_hobs) if np.isfinite(hspan_hobs) else np.nan,
                            "relRMSE_HobsSpan": float(relrmse_hspan) if np.isfinite(relrmse_hspan) else np.nan,
                            "relRMSE_hazard_fit": float(diag.get("relRMSE_hazard_fit", np.nan)) if isinstance(diag, dict) else np.nan,
                    "sampling_diagnostic": {key:diag[key] for key in ("sampling_weeks","sampling_flag","sampling_min_tail","sampling_threshold","sampling_n","sampling_pearson_sum","legacy_relative_error_flag") if key in diag},
                            "theta_fit_status": diag_status,
                            "profile_unresolved_candidates": int(diag.get("profile_unresolved_candidates", 0)),
                            "near_tied_theta": diag.get("near_tied_theta"),
                            "near_tied_relative_loss": diag.get("near_tied_relative_loss"),
                            "identifiability_flag": identifiability_flag,
                            "z_end": float(z_end) if np.isfinite(z_end) else np.nan,
                            "n_obs": int(n_obs),
                            "n_quiet_bins": int(diag.get("n_quiet_bins", n_obs)) if isinstance(diag, dict) else int(n_obs),
                            "n_quiet_bins_prewave": int(diag.get("n_quiet_bins_prewave", 0)) if isinstance(diag, dict) else 0,
                            "h_obs_quiet_slope": float(diag.get("h_obs_quiet_slope", np.nan)) if isinstance(diag, dict) else np.nan,
                            "h_obs_first4_mean": float(diag.get("h_obs_first4_mean", np.nan)) if isinstance(diag, dict) else np.nan,
                            "h_obs_last4_mean": float(diag.get("h_obs_last4_mean", np.nan)) if isinstance(diag, dict) else np.nan,
                            "h_obs_first4_vs_last4_ratio": float(diag.get("h_obs_first4_vs_last4_ratio", np.nan)) if isinstance(diag, dict) else np.nan,
                            "quiet_window_duration_weeks": float(diag.get("quiet_window_duration_weeks", np.nan)) if isinstance(diag, dict) else np.nan,
                            "k_hat_first4": float(diag.get("k_hat_first4", np.nan)) if isinstance(diag, dict) else np.nan,
                            "k_hat_last4": float(diag.get("k_hat_last4", np.nan)) if isinstance(diag, dict) else np.nan,
                            "n_iter": int(diag.get("n_iter", diag.get("n_iterations", 0))) if isinstance(diag, dict) else 0,
                            "delta_negative": bool(diag.get("delta_negative", False)) if isinstance(diag, dict) else False,
                            "insufficient_signal": insufficient_signal_flag,
                            "theta_hit_bound": bool(diag.get("theta_hit_bound", False)) if isinstance(diag, dict) else False,
                            "gap_first_pass": diag.get("gap_first_pass"),
                    "gap_seed_status": diag.get("gap_seed_status", "not_assessed"),
                    "seed_theta_hit_bound": diag.get("seed_theta_hit_bound"),
                    "seed_baseline_hit_bound": diag.get("seed_baseline_hit_bound"),
                    "delta_raw_values": list(diag.get("delta_raw_values", [])) if isinstance(diag, dict) else [],
                            "delta_applied_values": list(diag.get("delta_applied_values", [])) if isinstance(diag, dict) else [],
                            "delta_raw_scale": str(diag.get("delta_raw_scale", "baseline_exposure")) if isinstance(diag, dict) else "baseline_exposure",
                            "shape_quiet_weeks": t_vals[np.asarray(quiet_mask, bool)].tolist(),
                            "quiet_window_start": float(diag.get("quiet_window_start", np.nan)) if isinstance(diag, dict) else np.nan,
                            "quiet_window_end": float(diag.get("quiet_window_end", np.nan)) if isinstance(diag, dict) else np.nan,
                            "theta0_status": theta0_status,
                            "success": bool(success),
                            "note": str(note),
                        }
                        
                        # Add fit diagnostics if available
                        if fit_diagnostics is not None:
                            params_dict.update({
                                "mean": fit_diagnostics["mean"],
                                "sd": fit_diagnostics["sd"],
                                "max_abs_dev": fit_diagnostics["max_abs_dev"],
                                "drift_per_year": fit_diagnostics["drift_per_year"],
                                "n_bins": fit_diagnostics["n_bins"],
                            })
                        else:
                            params_dict.update({
                                "mean": np.nan,
                                "sd": np.nan,
                                "max_abs_dev": np.nan,
                                "drift_per_year": np.nan,
                                "n_bins": int(n_obs),
                            })
                        
                        # Store params with mc_id in key for Monte Carlo mode
                        if MONTE_CARLO_MODE and mc_id_all is not None:
                            kcor6_params_map[(effective_sheet_name, int(mc_id_all), -2, int(dose))] = params_dict
                        else:
                            kcor6_params_map[(sh, -2, int(dose))] = params_dict
            except StopIteration:
                pass
            except Exception as _e_kcor6_all:
                # Do not interrupt the main pipeline for diagnostics-only fits.
                try:
                    dual_print(f"[WARN] KCOR6_FIT all-ages aggregation failed for {sh}: {_e_kcor6_all}")
                except Exception:
                    pass

        # Apply centered moving average smoothing before quantile regression
        df = apply_moving_average(df)
        
        # Debug: Show effect of moving average
        # if DEBUG_VERBOSE:
        #     print(f"\n[DEBUG] Centered moving average smoothing (deprecated):")
        #     for (yob, dose), g in df.groupby(["YearOfBirth","Dose"], sort=False):
        #         if len(g) > 0:
        #             mr_orig = g["MR"].values
        #             mr_smooth = g["MR_smooth"].values
        #             print(f"  Age {yob}, Dose {dose}:")
        #             print(f"    Original MR range: {mr_orig.min():.6f} to {mr_orig.max():.6f}")
        #             print(f"    Smoothed MR range: {mr_smooth.min():.6f} to {mr_smooth.max():.6f}")
        
        # Monte Carlo mode runs through the standard KCOR6 pipeline (no special-case branch).
        
        # SA: iterate slope ranges if provided; else compute once
        sa_mode = _is_sa_mode()
        sa_starts = _parse_triplet_range(os.environ.get('SA_SLOPE_START', '')) if sa_mode else None
        sa_lengths = _parse_triplet_range(os.environ.get('SA_SLOPE_LENGTH', '')) if sa_mode else None
        if sa_mode and sa_starts and sa_lengths:
            produced_outputs = []
            for start_val in sa_starts:
                skip_remaining_lengths = False
                for length_val in sa_lengths:
                    try:
                        # Build slopes using explicit offsets relative to enrollment
                        # Emulate lookup behavior by using two offsets (start, start+length)
                        # Create a transient slope function using the same geometry as dynamic method
                        def slopes_from_offsets(df_local, start_off, len_off):
                            Tloc = int(len_off)
                            off1loc = int(start_off)
                            off2loc = off1loc + Tloc
                            slopes_loc = {}
                            for (yob, dose), g in df_local.groupby(["YearOfBirth","Dose"], sort=False):
                                g_sorted = g.sort_values("t")
                                # Use explicit windows defined by [start, end] inclusive around offsets
                                w1s, w1e = off1loc, off1loc
                                w2s, w2e = off2loc, off2loc
                                p1 = g_sorted[(g_sorted["t"] >= w1s) & (g_sorted["t"] <= w1e)]
                                p2 = g_sorted[(g_sorted["t"] >= w2s) & (g_sorted["t"] <= w2e)]
                                v1 = p1["MR_smooth"][p1["MR_smooth"] > EPS].values
                                v2 = p2["MR_smooth"][p2["MR_smooth"] > EPS].values
                                if len(v1) == 0 or len(v2) == 0 or Tloc <= 0:
                                    slopes_loc[(yob,dose)] = 0.0
                                    continue
                                s = (np.mean(np.log(v2)) - np.mean(np.log(v1))) / Tloc
                                slopes_loc[(yob,dose)] = float(np.clip(s, -10.0, 10.0))
                            return slopes_loc
                        slopes = slopes_from_offsets(df, int(start_val), int(length_val))
                    except ValueError as e:
                        # Safety check for invalid slope combo; skip and mark to stop trying larger combos
                        if DEBUG_VERBOSE:
                            print(f"[SA] Skipping invalid slope combo start={start_val}, length={length_val}: {e}")
                        skip_remaining_lengths = True
                        continue
                    # Build a copy pipeline to avoid cross-contamination
                    df2 = df.copy()
                    df2 = adjust_mr(df2, slopes, t0=KCOR_NORMALIZATION_WEEKS_EFFECTIVE)
                    # Add slope and scale_factor columns (required by downstream build_kcor_rows)
                    df2["slope"] = df2.apply(lambda row: slopes.get((row["YearOfBirth"], row["Dose"]), 0.0), axis=1)
                    df2["slope"] = np.clip(df2["slope"], -10.0, 10.0)
                    df2["scale_factor"] = df2.apply(lambda row: safe_exp(-df2["slope"].iloc[row.name] * (row["t"] - float(KCOR_NORMALIZATION_WEEKS_EFFECTIVE))), axis=1)
                    df2["hazard"] = hazard_from_mr(df2["MR_adj"]) 
                    # Apply DYNAMIC_HVE_SKIP_WEEKS: start accumulation at this week index
                    df2["hazard_eff"] = np.where(df2["t"] >= float(DYNAMIC_HVE_SKIP_WEEKS), df2["hazard"], 0.0)
                    df2["MR_eff"] = np.where(df2["t"] >= float(DYNAMIC_HVE_SKIP_WEEKS), df2["MR"], 0.0)
                    df2["CH"] = df2.groupby(["YearOfBirth","Dose"]) ['hazard_eff'].cumsum()
                    df2["CH_actual"] = df2.groupby(["YearOfBirth","Dose"]) ['MR_eff'].cumsum()
                    df2["cumPT"] = df2.groupby(["YearOfBirth","Dose"]) ['PT'].cumsum()
                    df2["cumD_adj"] = df2["CH"] * df2["cumPT"]
                    df2["cumD_unadj"] = df2.groupby(["YearOfBirth","Dose"]) ['Dead'].cumsum()
                    out_sh_sa = build_kcor_rows(df2, sh, dual_print)
                    # Compute KCOR_ns and merge into SA output
                    kcor_ns_sa = build_kcor_ns_rows(df2, sh)
                    if not kcor_ns_sa.empty and not out_sh_sa.empty:
                        out_sh_sa = pd.merge(
                            out_sh_sa,
                            kcor_ns_sa,
                            on=["EnrollmentDate","Date","YearOfBirth","Dose_num","Dose_den"],
                            how="left"
                        )
                    out_sh_sa["param_slope_start"] = int(start_val)
                    out_sh_sa["param_slope_length"] = int(length_val)
                    produced_outputs.append(out_sh_sa)
                if skip_remaining_lengths:
                    # Stop trying larger lengths for this start
                    pass
            # Append and continue to next sheet
            if produced_outputs:
                all_out.append(pd.concat(produced_outputs, ignore_index=True))
            else:
                all_out.append(build_kcor_rows(df, sh, dual_print))
            continue
        else:
            # Dynamic anchor slope calculation (default).
            # Not used in KCOR6 mode; keep for legacy/slope-based outputs.
            slopes = {} if kcor6_enabled_effective else compute_group_slopes_dynamic(df, sh, dual_print)
        
        # Debug slope lines suppressed

        # Legacy informational logging (not used for KCOR6 normalization)
        if not kcor6_enabled_effective:
            # Total slope by YoB (Alive-weighted at enrollment week t=0 across included doses)
            try:
                first_rows = (
                    df.sort_values(["YearOfBirth","Dose","t"])\
                      .groupby(["YearOfBirth","Dose"], sort=False)
                      .first()
                      .reset_index()
                )
                alive0_map = {
                    (int(r["YearOfBirth"]), int(r["Dose"])): float(r.get("Alive", np.nan))
                    for _, r in first_rows.iterrows()
                }
            except Exception:
                alive0_map = {}

            for yob in sorted(df["YearOfBirth"].unique()):
                numerator = 0.0
                denominator = 0.0
                alive_vax = 0.0
                alive_total = 0.0
                # Collect alive counts per dose present at t=0 for this YoB
                dose_alive = []  # list of (dose, alive_count)
                for dose in range(max_dose + 1):
                    if (yob, dose) in slopes:
                        w = float(alive0_map.get((yob, dose), 0.0))
                        if np.isfinite(w) and w > 0.0:
                            numerator += w * float(slopes.get((yob, dose), 0.0))
                            denominator += w
                            alive_total += w
                            if dose >= 1:
                                alive_vax += w
                            dose_alive.append((dose, w))
                pct_vax = (alive_vax / alive_total * 100.0) if alive_total > EPS else np.nan
                if alive_total > EPS and dose_alive:
                    percents = [f"{(w / alive_total * 100.0):.0f}%" for (dose, w) in dose_alive]
                    alive_str = " ".join(percents)
                else:
                    alive_str = "-"
                total_str = f" total={int(alive_total)}" if alive_total > EPS else ""
                if np.isfinite(pct_vax):
                    dual_print(f"  YoB {yob}, % vaxxed={pct_vax:.0f}  alive_by_dose= {alive_str}{total_str}")
                else:
                    dual_print(f"  YoB {yob}, % vaxxed=-  alive_by_dose= {alive_str}{total_str}")
        

        # Slope normalization: Slope6 applies only at hazard level.
        
        # Debug: Show MR values week by week, especially weeks with no deaths
        # if DEBUG_VERBOSE:
        #     print(f"\n[DEBUG] MR values by week for sheet {sh}:")
        #     for dose in df["Dose"].unique():
        #         dose_data = df[df["Dose"] == dose].sort_values("DateDied")
        #         print(f"  Dose {dose}:")
        #         print(f"    Original MR range: {dose_data['MR'].min():.6f} to {dose_data['MR'].max():.6f}")
        #         print(f"    Adjusted MR range: {dose_data['MR_adj'].min():.6f} to {dose_data['MR_adj'].max():.6f}")
        #     
        #     # Show weeks with extreme MR_adj values
        #     extreme_mr = dose_data[dose_data["MR_adj"] > 100]
        #     if not extreme_mr.empty:
        #         print(f"    WARNING: {len(extreme_mr)} weeks with MR_adj > 100:")
        #         for _, row in extreme_mr.head(5).iterrows():
        #             print(f"      Date: {row['DateDied']}, Original MR: {row['MR']:.6f}, MR_adj: {row['MR_adj']:.6f}, PT: {row['PT']:.6f}, Dead: {row['Dead']:.6f}")
        #     
        #     # Show weeks with no deaths but high MR_adj
        #     no_deaths_high_mr = dose_data[(dose_data["Dead"] == 0) & (dose_data["MR_adj"] > 10)]
        #     if not no_deaths_high_mr.empty:
        #         print(f"    WARNING: {len(no_deaths_high_mr)} weeks with no deaths but MR_adj > 10:")
        #         for _, row in no_deaths_high_mr.head(5).iterrows():
        #             print(f"      Date: {row['DateDied']}, Original MR: {row['MR']:.6f}, MR_adj: {row['MR_adj']:.6f}, PT: {row['PT']:.6f}, Dead: {row['Dead']:.6f}")
        #     
        #     print()

        # Remove legacy slope-adjusted columns and scale factors; keep raw MR only
        df["slope"] = 0.0
        df["scale_factor"] = 1.0
        df["MR_adj"] = df["MR"]
        # Bug diagnostics for specific cohort/date (requested):
        # Log Alive, Dead, MR (raw) and MR_adj for YoB=1950, Dose=2 on 2022-01-10 and 2022-01-17 in 2021_13 sheet
        # removed temporary diagnostics
        
        # Apply discrete cumulative-hazard transform for mathematical exactness
        # Apply Slope8 normalization: Quantile regression depletion-mode normalization for all cohorts
        # Note: baseline_window (fit window) was selected globally before processing sheets
        
        # Slope-based normalization parameters are only computed when KCOR6 is disabled (or in MC mode).
        # In KCOR6 mode we avoid computing slope6/slope8 entirely to prevent confusion and wasted work.
        effective_sheet_name_for_processing = effective_sheet_name
        if not kcor6_enabled_effective:
            df["sheet_name"] = effective_sheet_name_for_processing

            # Compute Slope6 normalization parameters for this sheet
            # In MC mode, force linear mode (skip slope8 attempts)
            slope6_params = compute_slope6_normalization(
                df,
                baseline_window,
                effective_sheet_name_for_processing,
                dual_print,
                force_linear_mode=MONTE_CARLO_MODE,
            )

            # Persist normalization parameters (dict with mode, a, b, c, t_mean, tau) for later summary printing
            for (yob_k, dose_k), params in slope6_params.items():
                try:
                    if isinstance(params, dict):
                        slope6_params_map[(effective_sheet_name_for_processing, int(yob_k), int(dose_k))] = params
                    else:
                        slope6_params_map[(effective_sheet_name_for_processing, int(yob_k), int(dose_k))] = {
                            "mode": "none",
                            "a": 0.0,
                            "b": 0.0,
                            "c": 0.0,
                            "t_mean": 0.0,
                            "tau": None,
                        }
                except Exception:
                    if isinstance(params, dict):
                        slope6_params_map[(effective_sheet_name_for_processing, yob_k, dose_k)] = params
                    else:
                        slope6_params_map[(effective_sheet_name_for_processing, yob_k, dose_k)] = {
                            "mode": "none",
                            "a": 0.0,
                            "b": 0.0,
                            "c": 0.0,
                            "t_mean": 0.0,
                            "tau": None,
                        }
        else:
            slope6_params = {}

        # Note: Do NOT modify raw MR. Normalization is applied later at the hazard level.
        # Czech-specific MR correction removed; use raw MR moving forward
        mr_used = df["MR"]

        # Exact integrated hazard, with exhausted risk sets flagged.
        df["hazard_raw"] = hazard_from_mr(mr_used)
        
        # Optional NPH correction: apply configured wave preprocessing before inversion
        covid_cfg = get_covid_correction_config()
        # Fetch Gompertz config once here so it is always available for the post-inversion
        # NPH correction below, even if the Gompertz fitting block was skipped.
        _gcf_nph = get_gompertz_theta_fit_config()
        apply_covid_correction_in_place(
            df,
            covid_cfg,
            kcor6_params_map=kcor6_params_map,
            sheet_name=effective_sheet_name_for_processing,
        )
        
        # Build all-ages cohort (YearOfBirth = -2) at hazard stage if missing.
        build_all_ages_hazard = not (MONTE_CARLO_MODE and not MC_INCLUDE_AGGREGATES)
        if build_all_ages_hazard and not MONTE_CARLO_MODE:
            df_for_agg = df[_all_age_source_mask(df, missing_only=True)].copy()
            if not df_for_agg.empty:
                groupby_cols = ["Dose", "DateDied"]
                if MONTE_CARLO_MODE and "mc_id" in df_for_agg.columns:
                    groupby_cols = ["mc_id"] + groupby_cols
                all_ages_agg = df_for_agg.groupby(groupby_cols).agg({
                    "ISOweekDied": "first",
                    "Alive": "sum",
                    "Dead": "sum",
                    "PT": "sum"
                }).reset_index()
                all_ages_agg["MR"] = np.where(
                    all_ages_agg["PT"] > 0,
                    all_ages_agg["Dead"] / all_ages_agg["PT"],
                    np.nan
                )
                sort_cols = ["Dose", "DateDied"]
                groupby_for_t = ["Dose"]
                if MONTE_CARLO_MODE and "mc_id" in all_ages_agg.columns:
                    sort_cols = ["mc_id"] + sort_cols
                    groupby_for_t = ["mc_id", "Dose"]
                all_ages_agg = all_ages_agg.sort_values(sort_cols)
                all_ages_agg["t"] = (all_ages_agg["DateDied"] - pd.Timestamp(enrollment_date)).dt.total_seconds() / (7 * 86400.)
                all_ages_agg["YearOfBirth"] = -2
                all_ages_agg["hazard_raw"] = hazard_from_mr(all_ages_agg["MR"].to_numpy(dtype=float))
                all_ages_agg["MR_adj"] = all_ages_agg["MR"]
                all_ages_agg["slope"] = 0.0
                all_ages_agg["scale_factor"] = 1.0
                if "MR_smooth" in df.columns:
                    all_ages_agg["MR_smooth"] = all_ages_agg["MR"]
                apply_covid_correction_in_place(
                    all_ages_agg,
                    covid_cfg,
                    kcor6_params_map=kcor6_params_map,
                    sheet_name=effective_sheet_name_for_processing,
                )
                df = pd.concat([df, all_ages_agg], ignore_index=True)

        # Initialize adjusted hazard equal to raw
        df["hazard_adj"] = df["hazard_raw"]
        
        # Apply Slope6 normalization at hazard level using time-centered approach
        # Linear mode: h_norm = h * exp(-b_lin * t_c) where t_c = t - t_mean
        # Slope8 mode: h_norm = h * exp(-kb*s - (ka - kb)*tau*(1 - exp(-s/tau))) where s = t (no centering, C term excluded)
        # t_mean is computed from application window (enrollment_date to 2024-16) for linear mode
        if isinstance(slope6_params, dict) and len(slope6_params) > 0:
            try:
                # Track normalization application for debugging
                norm_debug_samples = []
                
                def apply_slope6_norm(row):
                    params = slope6_params.get((row["YearOfBirth"], row["Dose"]), {
                        "mode": "none",
                        "a": 0.0,
                        "b": 0.0,
                        "c": 0.0,
                        "t_mean": 0.0,
                        "tau": None  # tau only valid for slope8 mode
                    })
                    
                    if not isinstance(params, dict) or params.get("mode") == "none":
                        if len(norm_debug_samples) < 3:
                            norm_debug_samples.append({
                                "yob": row["YearOfBirth"], "dose": row["Dose"],
                                "reason": "no_params" if params.get("mode") == "none" else "not_dict",
                                "mode": params.get("mode", "unknown") if isinstance(params, dict) else type(params).__name__
                            })
                        return row["hazard_raw"]
                    
                    mode = params.get("mode", "linear")
                    
                    if mode == "linear":
                        b = params.get("b", 0.0)
                        t_mean = params.get("t_mean", 0.0)
                        # Compute centered time
                        t_c = row["t"] - t_mean
                        # Linear mode: h_norm = h * exp(-b * t_c)
                        result = row["hazard_raw"] * np.exp(-b * t_c)
                        if len(norm_debug_samples) < 3 and abs(b) > 1e-10:
                            norm_debug_samples.append({
                                "yob": row["YearOfBirth"], "dose": row["Dose"], "mode": mode,
                                "b": b, "t_c": t_c, "norm_factor": np.exp(-b * t_c),
                                "hazard_raw": row["hazard_raw"], "result": result
                            })
                        return result
                    elif mode == "slope8":
                        # C term excluded so adjustment is 1 at s=0
                        ka = params.get("ka", 0.0)
                        kb = params.get("kb", 0.0)
                        tau = params.get("tau", 1.0)
                        # Use s = t (time since enrollment, NOT centered)
                        s = row["t"]
                        # Ensure tau is positive and finite
                        if not np.isfinite(tau) or tau <= EPS:
                            tau = 1.0
                        # Slope8 mode: h_norm = h * exp(-kb*s - (ka - kb)*tau*(1 - exp(-s/tau)))
                        norm_factor = np.exp(-kb * s - (ka - kb) * tau * (1.0 - np.exp(-s / (tau + EPS))))
                        # Ensure norm_factor is finite
                        if not np.isfinite(norm_factor):
                            norm_factor = 1.0
                        result = row["hazard_raw"] * norm_factor
                        # Collect debug samples for slope8
                        if len(norm_debug_samples) < 3:
                            norm_debug_samples.append({
                                "yob": row["YearOfBirth"], "dose": row["Dose"], "mode": mode,
                                "C": C, "ka": ka, "kb": kb, "tau": tau, "s": s,
                                "norm_factor": norm_factor, "hazard_raw": row["hazard_raw"], "result": result
                            })
                        return result
                    else:
                        # Unknown mode, no normalization
                        if len(norm_debug_samples) < 3:
                            norm_debug_samples.append({
                                "yob": row["YearOfBirth"], "dose": row["Dose"],
                                "reason": "unknown_mode", "mode": mode
                            })
                        return row["hazard_raw"]
                
                # Debug: Check parameters before applying normalization
                if DEBUG_VERBOSE:
                    dual_print(f"[DEBUG] Checking normalization parameters for {sh}:")
                    dual_print(f"  Total cohorts in slope6_params: {len(slope6_params)}")
                    sample_count = 0
                    for (yob, dose), params in list(slope6_params.items())[:5]:  # Show first 5
                        if isinstance(params, dict):
                            mode = params.get("mode", "none")
                            if mode == "slope8":
                                C = params.get("C", 0.0)
                                ka = params.get("ka", 0.0)
                                kb = params.get("kb", 0.0)
                                tau = params.get("tau", 1.0)
                                dual_print(f"  YoB={yob}, Dose={dose}: mode={mode}, C={C:.6e}, ka={ka:.6e}, kb={kb:.6e}, tau={tau:.6e}")
                            else:
                                dual_print(f"  YoB={yob}, Dose={dose}: mode={mode}")
                        sample_count += 1
                    if len(slope6_params) > 5:
                        dual_print(f"  ... and {len(slope6_params) - 5} more cohorts")
                
                df["hazard_adj"] = df.apply(apply_slope6_norm, axis=1)
                # Numerical safety: floor at tiny epsilon
                df["hazard_adj"] = np.clip(df["hazard_adj"], 0.0, None)
                
                # Debug: Report normalization samples
                if DEBUG_VERBOSE and norm_debug_samples:
                    dual_print(f"[DEBUG] Normalization samples for {sh}:")
                    for i, sample in enumerate(norm_debug_samples):
                        if "reason" in sample:
                            dual_print(f"  Sample {i+1}: YoB={sample['yob']}, Dose={sample['dose']}, reason={sample['reason']}, mode={sample.get('mode', 'N/A')}")
                        elif sample.get("mode") == "slope8":
                            dual_print(f"  Sample {i+1}: YoB={sample['yob']}, Dose={sample['dose']}, mode={sample['mode']}, "
                                     f"C={sample['C']:.6e}, ka={sample['ka']:.6e}, kb={sample['kb']:.6e}, tau={sample['tau']:.6e}, "
                                     f"norm_factor={sample['norm_factor']:.6e}, hazard_raw={sample['hazard_raw']:.6e}, result={sample['result']:.6e}")
                        else:
                            dual_print(f"  Sample {i+1}: YoB={sample['yob']}, Dose={sample['dose']}, mode={sample.get('mode', 'N/A')}, "
                                     f"norm_factor={sample.get('norm_factor', 1.0):.6e}")
                
                # Debug: Verify normalization was applied
                if DEBUG_VERBOSE:
                    # Check if hazard_adj differs from hazard_raw
                    diff_mask = np.abs(df["hazard_adj"] - df["hazard_raw"]) > 1e-10
                    n_different = diff_mask.sum()
                    n_total = len(df)
                    dual_print(f"[DEBUG] Normalization check for {sh}: {n_different}/{n_total} rows have different hazard_adj vs hazard_raw")
                    if n_different > 0:
                        sample_diff = df[diff_mask].head(3)
                        for idx, row in sample_diff.iterrows():
                            dual_print(f"  Sample: YoB={row['YearOfBirth']}, Dose={row['Dose']}, t={row['t']:.1f}, "
                                     f"hazard_raw={row['hazard_raw']:.6e}, hazard_adj={row['hazard_adj']:.6e}, "
                                     f"ratio={row['hazard_adj']/row['hazard_raw']:.6f}")
                    else:
                        dual_print(f"[DEBUG] WARNING: No normalization applied! All hazard_adj == hazard_raw")
                        # Check why - sample a few rows
                        for idx, row in df.head(5).iterrows():
                            params_check = slope6_params.get((row["YearOfBirth"], row["Dose"]), None)
                            if params_check is None:
                                dual_print(f"  Row {idx}: YoB={row['YearOfBirth']}, Dose={row['Dose']} - NO PARAMS FOUND")
                            elif isinstance(params_check, dict):
                                mode_check = params_check.get("mode", "none")
                                dual_print(f"  Row {idx}: YoB={row['YearOfBirth']}, Dose={row['Dose']} - mode={mode_check}")
                            else:
                                dual_print(f"  Row {idx}: YoB={row['YearOfBirth']}, Dose={row['Dose']} - params type={type(params_check)}")
                    
                    modes_used = {}
                    for (yob, dose), params in slope6_params.items():
                        if isinstance(params, dict):
                            mode = params.get("mode", "none")
                            modes_used[mode] = modes_used.get(mode, 0) + 1
                    if modes_used:
                        mode_str = ", ".join([f"{mode}: {count}" for mode, count in modes_used.items()])
                        dual_print(f"[DEBUG] Normalization modes applied for {sh}: {mode_str}")
                        # Check if any slope8 normalizations were applied
                        slope8_count = sum(1 for p in slope6_params.values() 
                                          if isinstance(p, dict) and p.get("mode") == "slope8")
                        if slope8_count > 0:
                            dual_print(f"[DEBUG] Slope8 normalization applied to {slope8_count} cohort(s)")
                        # Check for abnormal fits
                        abnormal_count = sum(1 for p in slope6_params.values() 
                                           if isinstance(p, dict) and p.get("abnormal_fit", False))
                        if abnormal_count > 0:
                            dual_print(f"[DEBUG] Found {abnormal_count} cohort(s) with abnormal fits")
                
                # Store slope and scale_factor for backward compatibility with output schema
                # slope represents b (the linear slope parameter)
                # scale_factor represents the normalization factor
                def get_slope(r):
                    params = slope6_params.get((r["YearOfBirth"], r["Dose"]), {
                        "mode": "none",
                        "b": 0.0
                    })
                    if isinstance(params, dict):
                        mode = params.get("mode", "none")
                        if mode == "slope8":
                            # For slope8, return b_original (the original b_lin from linear fit)
                            return float(params.get("b_original", 0.0))
                        else:
                            # For linear mode, return b
                            return float(params.get("b", 0.0))
                    return 0.0
                
                def get_scale_factor(r):
                    params = slope6_params.get((r["YearOfBirth"], r["Dose"]), {
                        "mode": "none",
                        "b": 0.0,
                        "c": 0.0,
                        "t_mean": 0.0
                    })
                    if not isinstance(params, dict):
                        return 1.0
                    
                    mode = params.get("mode", "none")
                    if mode == "none":
                        return 1.0
                    
                    if mode == "linear":
                        b = params.get("b", 0.0)
                        t_mean = params.get("t_mean", 0.0)
                        t_c = r["t"] - t_mean
                        return np.exp(-b * t_c)
                    elif mode == "slope8":
                        # C term excluded so adjustment is 1 at s=0
                        ka = params.get("ka", 0.0)
                        kb = params.get("kb", 0.0)
                        tau = params.get("tau", 1.0)
                        # Use s = t (time since enrollment, NOT centered)
                        s = r["t"]
                        # Slope8 scale factor: exp(-kb*s - (ka - kb)*tau*(1 - exp(-s/tau))) [C term excluded]
                        return np.exp(-kb * s - (ka - kb) * tau * (1.0 - np.exp(-s / (tau + EPS))))
                    else:
                        return 1.0
                
                df["slope"] = df.apply(get_slope, axis=1)
                df["scale_factor"] = df.apply(get_scale_factor, axis=1)
            except Exception as e:
                dual_print(f"SLOPE6_ERROR,EnrollmentDate={sh},error={str(e)}")
                import traceback
                if DEBUG_VERBOSE:
                    dual_print(f"[DEBUG] Full traceback for normalization error:")
                    dual_print(traceback.format_exc())
                # Fallback: no normalization
                df["hazard_adj"] = df["hazard_raw"]  # Ensure hazard_adj is set even on error
                df["slope"] = 0.0
                df["scale_factor"] = 1.0
        else:
            # No normalization parameters available
            df["slope"] = 0.0
            df["scale_factor"] = 1.0
        
        # -------------------------------------------------------------------
        # KCOR 6.0 gamma-frailty normalization (core swap)
        #
        # Replace slope-based hazard_adj with baseline-hazard increments derived from:
        #   H_obs(t) = sum_{s<=t} h_obs^eff(s),   h_obs = hazard_from_mr(MR) == hazard_raw
        #   H0(t)    = (exp(theta * H_obs(t)) - 1) / theta
        #   hazard_adj(t) := H0(t) - H0(t-1)
        #
        # Normalize every cohort present in df, including YoB=-2 and each
        # Monte Carlo draw. The reporting path reuses these trajectories.
        # -------------------------------------------------------------------
        kcor6_norm_ok = False
        if kcor6_enabled_effective:
            try:
                n_rows = int(len(df))
                Hobs_all = np.full(n_rows, np.nan)
                hadj_all = np.full(n_rows, np.nan)
                norm_status = np.full(n_rows, "ok", dtype=object)

                # CRITICAL FIX: Include mc_id in groupby for Monte Carlo mode
                groupby_norm = ["YearOfBirth", "Dose"]
                if MONTE_CARLO_MODE and "mc_id" in df.columns:
                    groupby_norm = ["mc_id"] + groupby_norm
                for key, g in df.groupby(groupby_norm, sort=False):
                    # Extract yob, dose, and mc_id from key
                    if MONTE_CARLO_MODE and "mc_id" in df.columns:
                        mc_id_norm, yob, dose = key[0], key[1], key[2]
                    else:
                        yob, dose = key[0], key[1]
                        mc_id_norm = None
                    g_sorted = g.sort_values("DateDied")
                    idx = g_sorted.index.to_numpy(dtype=int)

                    t_vals = g_sorted["t"].to_numpy(dtype=float)
                    if key in calendar_bad or not _complete_week_history(t_vals):
                        norm_status[idx] = ("invalid_iso_calendar" if key in iso_calendar_bad else "invalid_aggregate_counts" if key in aggregate_bad else "invalid_risk_history" if key in risk_accounting_bad else "missing_week_history")
                        dual_print(f"[WARN] KCOR_{norm_status[idx[0]].upper()},EnrollmentDate={sh},yob={yob},dose={dose}")
                        continue
                    try:
                        t_vals = g_sorted["t"].to_numpy(dtype=float)
                        h_raw = np.nan_to_num(
                            g_sorted["hazard_raw"].to_numpy(dtype=float),
                            nan=0.0,
                            posinf=np.inf,
                            neginf=np.inf,
                        )

                        # Zero opening risk means there is no observed hazard,
                        # not that the cumulative hazard stays flat. Retain the
                        # supported prefix and mark the remainder unavailable.
                        exhausted = np.maximum.accumulate(g_sorted["Alive"].to_numpy(float) <= 0.)
                        h_eff_obs = np.where(t_vals >= float(DYNAMIC_HVE_SKIP_WEEKS), h_raw, 0.0)
                        h_eff_obs[exhausted] = np.nan
                        H_obs = np.cumsum(h_eff_obs)
                        Hobs_all[idx] = H_obs

                        # Theta from quiet-window fit (fallback to 0.0 if missing/failed)
                        theta = 0.0
                        # In Monte Carlo mode, include mc_id in the lookup key
                        if MONTE_CARLO_MODE and mc_id_norm is not None:
                            params = kcor6_params_map.get((effective_sheet_name, int(mc_id_norm), int(yob), int(dose)), None)
                        else:
                            params = kcor6_params_map.get((sh, int(yob), int(dose)), None)
                        if isinstance(params, dict):
                            th = params.get("theta_applied", params.get("theta_hat", params.get("theta0_hat", np.nan)))
                            ok = bool(params.get("success", False))
                            if ok and np.isfinite(th) and float(th) >= 0.0:
                                theta = float(th)

                        # Depletion-neutralized cumulative hazard + increments
                        H0 = invert_gamma_frailty(H_obs, theta)

                        # NPH correction is applied after gamma-frailty inversion in
                        # cumulative-hazard space, relative to the fitted no-wave Gompertz
                        # baseline path.  Only cohorts with a valid k_hat are corrected.
                        invalid_points = np.flatnonzero(~np.isfinite(H0))
                        valid_end = int(invalid_points[0]) if invalid_points.size else len(H0)
                        if covid_cfg is not None and bool(covid_cfg.get("apply_correction", False)) and valid_end:
                            alpha_nph = float(covid_cfg["apply_alpha"])
                            nph_k_hat = float(params.get("k_hat", np.nan)) if isinstance(params, dict) else np.nan
                            nph_gamma = _gcf_nph["gamma_per_week"]
                            t_reb = t_vals - float(DYNAMIC_HVE_SKIP_WEEKS)
                            dates = g_sorted["DateDied"].to_numpy()
                            if (abs(alpha_nph - 1.0) > NPH_IDENTITY_TOL and theta > 0
                                    and np.isfinite(nph_k_hat) and nph_k_hat > 0 and np.isfinite(nph_gamma)):
                                wave = np.flatnonzero((dates >= np.datetime64(covid_cfg["start_dt"]))
                                                      & (dates <= np.datetime64(covid_cfg["end_dt"]))
                                                      & (t_reb >= 0))
                                if wave.size and wave[0] <= valid_end:
                                    unsupported = np.flatnonzero(~np.isfinite(H_obs))
                                    valid_end = int(unsupported[0]) if unsupported.size else len(H_obs)
                            corrected_prefix, _nph_diag = apply_nph_correction_post_inversion(
                                H0[:valid_end],
                                t_vals[:valid_end],
                                dates[:valid_end],
                                theta,
                                alpha_nph,
                                covid_cfg["start_dt"],
                                covid_cfg["end_dt"],
                                nph_k_hat,
                                nph_gamma,
                                t_rebased=t_reb[:valid_end],
                                observed_cumhaz=H_obs[:valid_end],
                            )
                            H0[:valid_end] = corrected_prefix
                            if isinstance(params, dict):
                                params["wave_deficit_report"] = {
                                    "mode": _nph_diag.get("correction_mode", "unavailable"),
                                    "wave_points": _nph_diag.get("wave_points", 0),
                                    "deficit_weeks": _nph_diag.get("deficit_weeks", np.nan),
                                    "zero_excess_weeks": _nph_diag.get("skipped_nonpositive_excess", np.nan),
                                }
                            if _nph_diag.get("correction_mode") not in ("identity", "skipped_missing_params", "no_wave_points"):
                                dual_print(
                                    f"[NPH_POST_INV] enroll={sh} yob={yob} dose={dose} "
                                    f"alpha={alpha_nph:.4f} k_hat={nph_k_hat:.6g} "
                                    f"f_min={_nph_diag.get('f_min', float('nan')):.4f} "
                                    f"f_max={_nph_diag.get('f_max', float('nan')):.4f} "
                                    f"max_abs_H_change={_nph_diag.get('max_abs_change', float('nan')):.6g} "
                                    f"wave_points={_nph_diag.get('wave_points', 0)} "
                                    f"corrected={_nph_diag.get('corrected_points', 0)} "
                                    f"skipped_nonpos={_nph_diag.get('skipped_nonpositive_excess', 0)} "
                                    f"deficit_weeks={_nph_diag.get('deficit_weeks', 'unavailable')}"
                                )

                        h0_inc = np.diff(H0, prepend=0.0)
                        # Enforce skip-week rule and numeric safety
                        h0_inc = np.where(t_vals >= float(DYNAMIC_HVE_SKIP_WEEKS), h0_inc, 0.0)
                        h0_inc[exhausted] = np.nan
                        h0_inc = np.where(np.maximum.accumulate(~np.isfinite(h0_inc)), np.nan, h0_inc)
                        h0_inc = np.clip(h0_inc, 0.0, None)

                        unavailable = ~np.isfinite(h0_inc)
                        norm_status[idx[unavailable]] = "numerical_range_unavailable"
                        norm_status[idx[exhausted]] = "risk_set_exhausted"
                        if exhausted.any():
                            dual_print(f"[WARN] KCOR_RISK_SET_EXHAUSTED,EnrollmentDate={sh},yob={yob},dose={dose},first_week={t_vals[np.flatnonzero(exhausted)[0]]}")
                        if unavailable.any():
                            dual_print(f"[WARN] KCOR_NUMERICAL_RANGE,EnrollmentDate={sh},yob={yob},dose={dose},first_week={t_vals[np.flatnonzero(unavailable)[0]]}")
                        Hobs_all[idx] = H_obs
                        hadj_all[idx] = h0_inc
                    except Exception as exc:
                        norm_status[idx] = "normalization_failed"
                        hadj_all[idx] = np.nan
                        dual_print(f"[WARN] KCOR_NORMALIZATION_FAILED,EnrollmentDate={sh},yob={yob},dose={dose},error={exc}")

                # Overwrite hazard_adj with KCOR6 baseline-hazard increments
                df["hazard_adj"] = hadj_all
                df["numerical_range_unavailable"] = ~np.isfinite(hadj_all)
                df["normalization_status"] = norm_status

                # For outputs: CH_actual becomes observed cumulative hazard H_obs
                df["CH_actual"] = Hobs_all

                # For output transparency: slope is not used in KCOR6; scale_factor is per-week ratio
                df["slope"] = 0.0
                hraw_safe = df["hazard_raw"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                df["scale_factor"] = np.where(hraw_safe > EPS, df["hazard_adj"] / (hraw_safe + EPS), 0.0)

                kcor6_norm_ok = True
            except Exception as _e_kcor6_norm:
                # Fail closed even if the sheet-wide normalization setup fails.
                df["hazard_adj"] = np.nan
                df["CH_actual"] = np.nan
                df["normalization_status"] = "normalization_failed"
                df["numerical_range_unavailable"] = True
                kcor6_norm_ok = True
                dual_print(f"[WARN] KCOR6_NORMALIZATION_FAILED,EnrollmentDate={sh},error={_e_kcor6_norm}")

        # Backward compatibility: keep 'hazard' as the adjusted hazard used in KCOR
        df["hazard"] = df["hazard_adj"]
        # Extra bug diagnostics for the 1950/Dose2 cohort on two dates — include hazard and CH
        # removed temporary diagnostics
        
        # Apply DYNAMIC_HVE_SKIP_WEEKS to accumulation start
        df["hazard_eff"] = np.where(df["t"] >= float(DYNAMIC_HVE_SKIP_WEEKS), df["hazard"], 0.0)
        df["MR_eff"] = np.where(df["t"] >= float(DYNAMIC_HVE_SKIP_WEEKS), df["MR"], 0.0)
        
        # Calculate cumulative hazard (mathematically exact, not approximation)
        # CRITICAL FIX: Include mc_id in groupby for Monte Carlo mode
        groupby_ch = ["YearOfBirth","Dose"]
        if MONTE_CARLO_MODE and "mc_id" in df.columns:
            groupby_ch = ["mc_id"] + groupby_ch
        df["CH"] = df.groupby(groupby_ch) ["hazard_eff"].cumsum()
        if kcor6_norm_ok:
            _update_normalized_shape_diagnostics(df, kcor6_params_map, effective_sheet_name,
                                                 _gcf_nph["gamma_per_week"])

        # Debug: print CH_raw vs CH_adj for specific cohort on request
        try:
            if sh in ("2021_24", "2021-24"):
                dbg_mask = (df["YearOfBirth"] == 1940) & (df["Dose"] == 1)
                target = df[dbg_mask].sort_values("t")
                if not target.empty:
                    target_win = target.copy()
                    hraw_eff = target_win["hazard_raw"].to_numpy()
                    hadj_eff = target_win["hazard_adj"].to_numpy()
                    ch_raw_dbg = np.cumsum(hraw_eff)
                    ch_adj_dbg = np.cumsum(hadj_eff)
                    # Get Slope6 slope parameter for debugging
                    if isinstance(slope6_params, dict):
                        params_dbg = slope6_params.get((1940, 1), {"b": np.nan})
                        b_c_dbg = params_dbg.get("b", np.nan) if isinstance(params_dbg, dict) else np.nan
                    else:
                        b_c_dbg = np.nan
                    pass
                    # CSV header
                    # dual_print("SLOPE2_DEBUG,EnrollmentDate,YearOfBirth,Dose,Date,t,CH_raw,CH_adj,beta")
                    dates_iso = pd.to_datetime(target_win["DateDied"]).dt.date.astype(str).tolist()
                    for d_i, t_i, cr, ca in zip(dates_iso, target_win["t"].tolist(), ch_raw_dbg.tolist(), ch_adj_dbg.tolist()):
                        # dual_print(f"SLOPE2_DEBUG,{sh},1940,1,{d_i},{int(t_i)},{cr:.6f},{ca:.6f},{beta_dbg}")
                        pass
        except Exception:
            pass
        
        # Keep unadjusted data for comparison
        if not kcor6_norm_ok:
            # Legacy behavior: cumulative "actual" measured in MR space
            # CRITICAL FIX: Include mc_id in groupby for Monte Carlo mode
            groupby_ch_actual = ["YearOfBirth","Dose"]
            if MONTE_CARLO_MODE and "mc_id" in df.columns:
                groupby_ch_actual = ["mc_id"] + groupby_ch_actual
            df["CH_actual"] = df.groupby(groupby_ch_actual) ["MR_eff"].cumsum()
        
        # Keep cumD_adj for backward compatibility (now represents adjusted cumulative deaths)
        # CRITICAL FIX: Include mc_id in groupby for Monte Carlo mode
        groupby_cumpt = ["YearOfBirth","Dose"]
        if MONTE_CARLO_MODE and "mc_id" in df.columns:
            groupby_cumpt = ["mc_id"] + groupby_cumpt
        df["cumPT"] = df.groupby(groupby_cumpt) ["PT"].cumsum()
        df["cumD_adj"] = df["CH"] * df["cumPT"]
        
        # Keep unadjusted data for comparison
        # CRITICAL FIX: Include mc_id in groupby for Monte Carlo mode
        groupby_cumd = ["YearOfBirth","Dose"]
        if MONTE_CARLO_MODE and "mc_id" in df.columns:
            groupby_cumd = ["mc_id"] + groupby_cumd
        df["cumD_unadj"] = df.groupby(groupby_cumd)["Dead"].cumsum()
        for (age, dose), first_break in component_breaks.items():
            df.loc[df.YearOfBirth.eq(age) & df.Dose.eq(dose) & df.DateDied.ge(first_break), "cumD_unadj"] = np.nan
        
        # Collect debug data for this sheet (after all columns are created)
        # Build per-dose per-age aggregates (needed for negative-control direct age comparisons)
        dose_pairs = get_dose_pairs(sh)
        max_dose = max(max(pair) for pair in dose_pairs)
        for dose in range(max_dose + 1):
            dose_df = df[df["Dose"] == dose]
            dose_data = (
                dose_df.groupby(["DateDied", "YearOfBirth"]).agg({
                    "ISOweekDied": "first",
                    "Dead": "sum",
                    "Alive": "sum",
                    "PT": "sum",
                    "MR": "mean",
                    "CH": "mean",
                    "CH_actual": "mean",
                    "hazard_raw": "mean",
                    "cumD_unadj": "mean",
                    "t": "first",
                }).reset_index().sort_values(["DateDied", "YearOfBirth"]) 
            )
            dose_data["cumPT"] = dose_data.groupby("YearOfBirth")["PT"].cumsum()
            for (age, affected_dose), first_break in component_breaks.items():
                if affected_dose != dose:
                    continue
                affected = dose_data.YearOfBirth.eq(age)
                suffix = affected & dose_data.DateDied.ge(first_break)
                dose_data.loc[suffix, ["cumPT", "CH_actual"]] = np.nan
                unsupported = suffix if (age, dose) in rejected_total_dates else affected & dose_data.DateDied.isin(weekly_gaps.get((age, dose), ()))
                dose_data.loc[unsupported, ["Dead", "Alive", "PT", "MR", "hazard_raw"]] = np.nan
            # Collect minimal columns for NC
            if not dose_data.empty:
                tmp = dose_data[["DateDied","YearOfBirth","CH","t"]].copy()
                tmp["EnrollmentDate"] = effective_sheet_name
                tmp["Dose"] = dose
                by_dose_nc_all.append(tmp)
            # Populate debug_data (by_dose) for all doses
            for _, row in dose_data.iterrows():
                # Get slope from Slope6 parameters (stored in df["slope"] column)
                slope_val = row.get("slope", 0.0) if "slope" in row else 0.0
                debug_data.append({
                    "EnrollmentDate": effective_sheet_name,
                    "Date": row["DateDied"].date(),
                    "YearOfBirth": row["YearOfBirth"],
                    "population_label": population_label(row["YearOfBirth"]),
                    "population_age_groups": coverage_for(row["YearOfBirth"],dose)[0],
                    "population_zero_enrollment_groups": coverage_for(row["YearOfBirth"],dose)[1],
                    "Dose": dose,
                    "ISOweek": row["ISOweekDied"],
                    "Dead": row["Dead"],
                    "Alive": row["Alive"],
                    "MR": row["MR"],
                    # Output hazard and cumulative hazard columns with mathematical notation
                    "hazard": row["hazard_raw"],
                    "cum_hazard": row["CH_actual"],
                    "adj_cum_hazard": row["CH"],
                    "Slope": slope_val,
                    "Cum_deaths": row["cumD_unadj"],
                    "Cumu_Person_Time": row["cumPT"],
                    "Time_Index": row["t"]
                })
        
        # (Removed temporary diagnostics)
        
        # Debug: Print detailed CH calculation info
        # if DEBUG_VERBOSE:
        #     print(f"\n[DEBUG] CH calculation details for sheet {sh}:")
        #     for dose in df["Dose"].unique():
        #         dose_data = df[df["Dose"] == dose]
        #         if not dose_data.empty:
        #             print(f"  Dose {dose}:")
        #             print(f"    PT range: {dose_data['PT'].min():.6f} to {dose_data['PT'].max():.6f}")
        #             print(f"    MR_adj range: {dose_data['MR_adj'].min():.6f} to {dose_data['MR_adj'].max():.6f}")
        #             print(f"    D_adj range: {dose_data['D_adj'].min():.6f} to {dose_data['D_adj'].max():.6f}")
        #             print(f"    cumD_adj range: {dose_data['cumD_adj'].min():.6f} to {dose_data['cumD_adj'].max():.6f}")
        #             print(f"    cumPT range: {dose_data['cumPT'].min():.6f} to {dose_data['cumPT'].max():.6f}")
        #             print(f"    CH range: {dose_data['CH'].min():.6f} to {dose_data['CH'].max():.6f}")
        #             print()
        
        # Debug: Check for extreme CH values
        # extreme_ch = df[df["CH"] > 1000]
        # if not extreme_ch.empty:
        #     print(f"\n[DEBUG] Extreme CH values detected in sheet {sh}:")
        #     for _, row in extreme_ch.head(3).iterrows():
        #         print(f"  Age: {row['YearOfBirth']}, Dose: {row['Dose']}, CH: {row['CH']:.6f}")
        #         print(f"    cumD_adj: {row['cumD_adj']:.6f}, cumPT: {row['cumPT']:.6f}")
        #         print(f"    MR_adj: {row['MR_adj']:.6f}, PT: {row['PT']:.6f}")
        #     print()

        kcor6_params_map_for_build = kcor6_params_map
        # In MC mode, mc_id should already be in the dataframe from KCOR_CMR.py
        # Only pass iteration_number if mc_id is missing (for backward compatibility)
        iteration_num_for_mc_id = None
        if MONTE_CARLO_MODE and "mc_id" not in df.columns:
            # mc_id missing - try to derive from sheet name (backward compatibility)
            iteration_num_for_mc_id = sh if sh.isdigit() else None
        out_sh = build_kcor_rows(
            df,
            effective_sheet_name,
            dual_print,
            slope6_params_map,
            kcor6_params_map_for_build,
            iteration_number=iteration_num_for_mc_id,
            invalid_weight_cells=invalid_weight_cells,
        )
        out_sh = _flag_unavailable_normalization(out_sh, df, effective_sheet_name)
        # Check if mc_id is preserved in output
        if MONTE_CARLO_MODE:
            if not out_sh.empty:
                if "mc_id" not in out_sh.columns:
                    dual_print(f"[WARNING] mc_id column missing from build_kcor_rows output!")
            else:
                dual_print(f"[WARNING] build_kcor_rows returned empty DataFrame!")
        # Compute KCOR_ns and merge into output
        kcor_ns = build_kcor_ns_rows(df, effective_sheet_name)
        if not return_rows and not MONTE_CARLO_MODE and not NEGATIVE_CONTROL_MODE:
            pooled_raw_inputs[effective_sheet_name] = kcor_ns.loc[kcor_ns.YearOfBirth.gt(0)].set_index(
                ["Date", "Dose_num", "Dose_den", "YearOfBirth"])["KCOR_ns"].to_dict()
        if not kcor_ns.empty and not out_sh.empty:
            # Include mc_id in merge keys if present (Monte Carlo mode)
            merge_keys = ["EnrollmentDate","Date","YearOfBirth","Dose_num","Dose_den"]
            if MONTE_CARLO_MODE and "mc_id" in out_sh.columns and "mc_id" in kcor_ns.columns:
                merge_keys = ["mc_id"] + merge_keys
            out_sh = pd.merge(
                out_sh,
                kcor_ns,
                on=merge_keys,
                how="left"
            )
        if "normalization_status" in out_sh and "KCOR_ns" in out_sh:
            out_sh.loc[out_sh.normalization_status.isin(["missing_week_history", "invalid_risk_history", "invalid_aggregate_counts", "invalid_iso_calendar", "risk_set_exhausted"]), "KCOR_ns"] = np.nan
        out_sh["risk_history_policy"] = history_policy
        out_sh["aggregate_scope"] = total_scope
        if MONTE_CARLO_MODE and "mc_id" not in df and sh.isdigit():
            out_sh["mc_id"] = int(sh)
        if MONTE_CARLO_MODE and "mc_id" in out_sh:
            out_sh["population_label"] = [population_label(age, draw) for age, draw in zip(out_sh.YearOfBirth, out_sh.mc_id)]
        else:
            out_sh["population_label"] = out_sh.YearOfBirth.map(population_label)
        out_sh = add_pair_coverage(out_sh)
        for name, value in age_scope.items():
            out_sh[name] = value
        if MONTE_CARLO_MODE:
            # Preserve numeric labels for pairing while exposing the category
            # semantics and source provenance in the weekly output.
            draws = out_sh["mc_id"].map(lambda d: mc_source_metadata.get(d, {}))
            for col in MC_METADATA_COLUMNS:
                if col in {c for m in mc_source_metadata.values() for c in m}:
                    out_sh[col] = draws.map(lambda m: m.get(col, np.nan))
            if "MCDoseCap" in out_sh:
                for side in ("num", "den"):
                    out_sh[f"Dose_{side}_label"] = [
                        _mc_dose_label(dose, metadata.get("MCDoseCap"))
                        for dose, metadata in zip(out_sh[f"Dose_{side}"], draws)]
        if MONTE_CARLO_MODE:
            from bootstrap_reporting import annotate_residual_screen
            annotate_residual_screen(out_sh, kcor6_params_map,
                                     mc_batched="mc_id" in df.columns)
        all_out.append(out_sh)
        
        if not MONTE_CARLO_MODE and not NEGATIVE_CONTROL_MODE:
            pair_details = build_kcor_o_deaths_details(df, effective_sheet_name, component_breaks, rejected_total_dates, weekly_gaps, history_reasons)
            if not pair_details.empty:
                pair_details["population_label"] = pair_details.YearOfBirth.map(population_label)
                pair_deaths_all.append(add_pair_coverage(pair_details))

    # Combine all results
    combined = pd.concat(all_out, ignore_index=True)
    
    # Ensure Date column exists and is datetime type (for filtering at reporting date)
    # Some rows (pooled_rows, all_ages_rows) may have Date as date objects, convert to datetime
    # CRITICAL: Do this BEFORE sorting to avoid type mismatch errors
    if "Date" in combined.columns:
        combined["Date"] = pd.to_datetime(combined["Date"], errors='coerce')
    elif "DateDied" in combined.columns:
        # Fallback: if Date doesn't exist but DateDied does, use DateDied
        combined["Date"] = pd.to_datetime(combined["DateDied"], errors='coerce')
    
    # Now sort after ensuring Date is datetime type
    combined = combined.sort_values(["EnrollmentDate","YearOfBirth","Dose_num","Dose_den","Date"])
    residual_states = {}
    if not MONTE_CARLO_MODE:
        combined.attrs["gap_first_pass"] = {key: params.get("gap_first_pass")
            for key, params in kcor6_params_map.items() if len(key) == 3}
        combined.attrs["gap_seed_status"] = {key: params.get("gap_seed_status") for key,params in kcor6_params_map.items() if len(key)==3}
        from bootstrap_reporting import annotate_residual_screen
        residual_states = annotate_residual_screen(combined, kcor6_params_map)
        if sensitivity_all_ages_only:
            combined.attrs["sensitivity_residual_states"] = residual_states
    combined.attrs["wave_deficit_diagnostics"] = [
        {
            "EnrollmentDate": key[0],
            **({"mc_id": key[1]} if len(key) == 4 else {}),
            "YearOfBirth": key[-2],
            "Dose": key[-1],
            **params["wave_deficit_report"],
        }
        for key, params in kcor6_params_map.items() if "wave_deficit_report" in params
    ]
    if return_rows:
        xls.close()
        log_file_handle.close()
        return combined
    if not MONTE_CARLO_MODE:
        import bootstrap_reporting
        from types import SimpleNamespace
        combined = bootstrap_reporting.attach(SimpleNamespace(**globals()), combined,
                                               src_path, sheets_to_process, dual_print)


    manufacturer_results = {} if MONTE_CARLO_MODE or NEGATIVE_CONTROL_MODE else _manufacturer_results(src_path,sheets_to_process,dual_print)

    # Negative control mode: output summarized KCOR by (EnrollmentDate, YoB1, YoB2=YoB1+10, Dose)
    if int(NEGATIVE_CONTROL_MODE) == 1:
        try:
            neg_rows = []
            combined["Date"] = pd.to_datetime(combined["Date"])
            # Prepare per-dose, per-age cumulative hazard time series from earlier aggregation
            by_dose_nc = pd.concat(by_dose_nc_all, ignore_index=True) if by_dose_nc_all else pd.DataFrame()
            for sheet_name in sorted(by_dose_nc["EnrollmentDate"].unique()) if not by_dose_nc.empty else ():
                target_str = get_reporting_date(sheet_name)
                target_dt = pd.to_datetime(target_str) if target_str else None
                data_sheet = by_dose_nc[by_dose_nc["EnrollmentDate"] == sheet_name]
                report_date = target_dt if target_dt is not None else data_sheet["DateDied"].max()
                # doses present in by_dose_nc for this sheet
                doses = sorted(by_dose_nc[by_dose_nc["EnrollmentDate"] == sheet_name]["Dose"].unique()) if not by_dose_nc.empty else []
                # age pairs YoB1 in 1920..1980, YoB2=YoB1+10
                yob_all = sorted([y for y in by_dose_nc.loc[by_dose_nc["EnrollmentDate"] == sheet_name,"YearOfBirth"].unique() if y > 0])
                for yob1 in range(1920, 1990, 10):
                    yob2 = yob1 + 10
                    if yob1 not in yob_all or yob2 not in yob_all:
                        continue
                    for dose in doses:
                        # Direct KCOR: CH(dose,yob1)/CH(dose,yob2), baseline-normalized at effective normalization week
                        ts = by_dose_nc[(by_dose_nc["EnrollmentDate"] == sheet_name) & (by_dose_nc["Dose"] == dose) & (by_dose_nc["YearOfBirth"].isin([yob1, yob2]))]
                        if ts["YearOfBirth"].nunique() != 2 or ts.empty:
                            continue
                        # Align by date and compute ratio
                        pivot = ts.pivot_table(index="DateDied", columns="YearOfBirth", values="CH", dropna=False)
                        if pivot.empty or yob1 not in pivot.columns or yob2 not in pivot.columns:
                            continue
                        pivot = pivot.sort_index()
                        ref = ts.loc[ts["t"] == KCOR_NORMALIZATION_WEEKS_EFFECTIVE]
                        dates_ref = ref.groupby("DateDied")["YearOfBirth"].nunique()
                        dates_ref = dates_ref[dates_ref == 2].index
                        k_raw = pd.Series(_finite_hazard_ratio(pivot[yob1], pivot[yob2]), index=pivot.index)
                        baseline = k_raw.get(dates_ref[0], np.nan) if len(dates_ref) == 1 else np.nan
                        anchor_valid = bool(np.isfinite(baseline) and baseline > 0)
                        raw_val = float(k_raw.get(pd.Timestamp(report_date), np.nan))
                        k_val = _finite_hazard_ratio(raw_val, baseline)
                        keys = [(sheet_name, yob, int(dose)) for yob in (yob1, yob2)]
                        fit_statuses = [kcor6_params_map.get(key, {}).get("theta0_status") or "NOT_IDENTIFIED"
                                        for key in keys]
                        residuals = [residual_states.get(key, "unavailable") for key in keys]
                        gaps = [combined.attrs.get("gap_assumption_by_fit", {}).get(key, "not_assessed")
                                for key in keys]
                        fit_flagged = any(status != "OK" for status in fit_statuses)
                        neg_rows.append({
                            "EnrollmentDate": sheet_name,
                            "YoB1": yob1,
                            "YoB2": yob2,
                            "Dose": int(dose),
                            "KCOR": k_val,
                            "KCOR_anchored": k_val,
                            "KCOR_unanchored": raw_val,
                            "ReportDate": report_date,
                            "endpoint_status": ("unavailable" if not np.isfinite(k_val) else
                                                "fit_flagged (audit-only)" if fit_flagged else
                                                "gap_flagged (audit-only)" if "violation" in gaps else "ok"),
                            "anchor_status": "ok" if anchor_valid else ("missing_reference_week" if len(dates_ref) != 1 else "undefined_reference_ratio"),
                            "theta0_status_num": fit_statuses[0],
                            "theta0_status_den": fit_statuses[1],
                            "residual_screen_flag_num": residuals[0] == "flag",
                            "residual_screen_flag_den": residuals[1] == "flag",
                            "residual_screen_flag": "flag" in residuals,
                            "residual_screen_unavailable": "unavailable" in residuals,
                            "gap_assumption_status_num": gaps[0],
                            "gap_assumption_status_den": gaps[1],
                            "gap_assumption_status": ("violation" if "violation" in gaps else
                                                      "not_assessed" if "not_assessed" in gaps else
                                                      "no_deficit_detected" if "no_deficit_detected" in gaps else "no_gaps"),
                        })
            neg_df = pd.DataFrame(neg_rows)
            czech_dir = os.path.dirname(out_path) or "."
            os.makedirs(czech_dir, exist_ok=True)
            out_file = out_path
            with pd.ExcelWriter(out_file, engine='openpyxl') as writer:
                neg_df.to_excel(writer, index=False, sheet_name="negative_control")
            dual_print(f"[NegativeControl] Wrote {len(neg_df)} rows to {out_file}")
            dual_print("[NegativeControl] Skipping normal workbook/summary outputs.")
            return combined
        except Exception as e:
            dual_print(f"[NegativeControl] Error creating summary: {e}")
            raise
        finally:
            xls.close()
            log_file_handle.close()
    
    # Create debug DataFrame from collected data
    if DEBUG_VERBOSE:
        debug_df = pd.DataFrame(debug_data)
        # print(f"\n[DEBUG] Created debug sheet with {len(debug_df)} rows")
        # print(f"  Date range: {debug_df['Date'].min()} to {debug_df['Date'].max()}")
        # print(f"  Date column dtype: {debug_df['Date'].dtype}")
        # print(f"  Sample Date values: {debug_df['Date'].head(3).tolist()}")
        # print(f"  Doses included: {debug_df['ISOweek'].nunique()} unique ISO weeks")

    # Debug: Show Date column info for main sheets
    # print(f"\n[DEBUG] Main sheets Date column info:")
    # print(f"  Date column dtype: {combined['Date'].dtype}")
    # print(f"  Sample Date values: {combined['Date'].head(3).tolist()}")
    # print(f"  Date range: {combined['Date'].min()} to {combined['Date'].max()}")
    


    # Report KCOR values at reporting dates for each dose combo and age for ALL sheets
    # Skip console output in MC mode (MC summary handles that with per-iteration tables)
    if not MONTE_CARLO_MODE:
        dual_print("\n" + "="*80)
        dual_print("KCOR VALUES AT REPORTING DATES - ALL SHEETS")
        dual_print("="*80)
        
        # Ensure Date is datetime
        combined["Date"] = pd.to_datetime(combined["Date"]) 
        
        # Iterate through each sheet and report at its reporting date (1 year from enrollment)
        for sheet_name in sorted(combined["EnrollmentDate"].unique()):
            target_str = get_reporting_date(sheet_name)
            if target_str:
                try:
                    target_dt = pd.to_datetime(target_str)
                except Exception:
                    target_dt = None
            else:
                target_dt = None
            sheet_data_all = combined[combined["EnrollmentDate"] == sheet_name]
            if sheet_data_all.empty:
                continue
            # Choose the closest available date to the configured reporting date; fallback to latest
            # Use dates from regular rows (not ASMR) to determine report_date, so ASMR rows match
            # Get all unique dates from regular rows (these are the valid weekly dates)
            regular_rows = sheet_data_all[sheet_data_all["YearOfBirth"] > 0]  # Exclude ASMR (0) and special ages
            if regular_rows.empty:
                regular_rows = sheet_data_all  # Fallback to all rows if no regular rows
            
            available_dates = regular_rows["Date"].unique()
            
            if target_dt is not None and "KRFCommonMortalityEndDate" in sheet_data_all:
                report_date = target_dt
                if target_dt + pd.Timedelta(days=6) > pd.Timestamp(sheet_data_all.KRFCommonMortalityEndDate.iloc[0]):
                    dual_print(f"[Coverage] {sheet_name} endpoint {target_dt.date()} unavailable beyond documented mortality coverage")
            elif target_dt is not None and len(available_dates) > 0:
                # Find the closest available date to the target reporting date
                diffs = np.abs([(pd.to_datetime(d) - target_dt).total_seconds() for d in available_dates])
                closest_idx = np.argmin(diffs)
                report_date = pd.to_datetime(available_dates[closest_idx])
            else:
                report_date = pd.to_datetime(available_dates.max()) if len(available_dates) > 0 else sheet_data_all["Date"].max()
            dual_print(f"\nSheet: {sheet_name} — Reporting date: {report_date.strftime('%Y-%m-%d')}")
            dual_print("=" * 60)
            
            # Filter to reporting date - now report_date is guaranteed to be a valid date in the data
            end_data = sheet_data_all[sheet_data_all["Date"] == report_date]
            
            # Never substitute a pooled estimate from a different reporting date.

            # Get dose pairs for this specific sheet
            dose_pairs = get_dose_pairs(sheet_name)
            
            for (dose_num, dose_den) in dose_pairs:
                dual_print(f"\nDose combination: {dose_num} vs {dose_den} [{sheet_name}]")
                weights_display = _asmr_weights_for(sheet_name,None,dose_num,dose_den)
                if weights_display:
                    dual_print("Age-pooled expected-deaths weights:")
                    for yob in sorted(weights_display):
                        dual_print(f"  Age {yob}: weight = {weights_display[yob]:.6f}")
                dual_print("-" * 50)
                if kcor6_enabled_effective:
                    dual_print(f"{'YoB':>15} | KCOR [95% CI] | {'KCOR_ns':>19}")
                else:
                    dual_print(f"{'YoB':>15} | KCOR [95% CI] | {'KCOR_ns':>19} | {'*':>1} | {'ka_num':>9} {'kb_num':>9} {'t_n':>3} {'ka_den':>9} {'kb_den':>9} {'t_d':>3}")
                dual_print("-" * 50)
                
                # Get data for this dose combination and sheet at reporting date
                dose_data = end_data[
                    (end_data["Dose_num"] == dose_num) & 
                    (end_data["Dose_den"] == dose_den)
                ]
                
                if dose_data.empty:
                    dual_print("  No data available for this dose combination")
                    continue
                
                # Show results by age (including ASMR = 0, aggregated all ages = -2)
                # Sort ages: All Ages first, then ASMR, then positive ages
                # Note: -3 (All Ages ASMR) is computed but not displayed
                def age_sort_key(age):
                    if age == -2:
                        return (0, 0)  # Aggregated All Ages first
                    elif age == POST_1960_COHORT_YOB:
                        return (0, 1)  # Born 1960+ aggregate second
                    elif age == 0:
                        return (0, 2)  # ASMR third
                    elif age == -1:
                        return (0, 3)  # Unknown fourth
                    elif age == -3:
                        return (2, 0)  # All Ages ASMR - exclude from display (sort to end)
                    else:
                        return (1, age)  # Regular ages after
                
                ages_sorted = sorted(dose_data["YearOfBirth"].unique(), key=age_sort_key)
                
                for age in ages_sorted:
                    # Skip -3 (All Ages ASMR) from display
                    if age == -3:
                        continue
                    age_data = dose_data[dose_data["YearOfBirth"] == age]
                    if not age_data.empty:
                        kcor_val = age_data["KCOR"].iloc[0]
                        ci_lower = age_data["CI_lower"].iloc[0]
                        ci_upper = age_data["CI_upper"].iloc[0]
                        # Check if abnormal fit flag is present
                        if "abnormal_fit" in age_data.columns:
                            abnormal_fit_flag = bool(age_data["abnormal_fit"].iloc[0])
                        else:
                            abnormal_fit_flag = False
                        abnormal_marker = "*" if abnormal_fit_flag else ""
                        # KCOR_ns: For ASMR (age == 0) and computed All Ages (age == -3), compute from age-group KCOR_ns values
                        # For other ages, get from the data directly
                        if age == 0:
                            contributors = [int(yob) for yob in str(age_data["pool_contributors"].iloc[0]).split(",")
                                            if yob.strip().isdigit()]
                            raw_inputs = pooled_raw_inputs.get(sheet_name, {})
                            raw_values = np.array([raw_inputs.get((report_date.date(), dose_num, dose_den, yob), np.nan)
                                                   for yob in contributors])
                            weights_ns = _asmr_weights_for(sheet_name, None, dose_num, dose_den)
                            weights = [weights_ns.get(yob, 0.) for yob in contributors]
                            if contributors and np.all(np.isfinite(raw_values) & (raw_values >= 0)) and sum(weights) > 0:
                                kcor_ns_val = 0.0 if np.any(raw_values == 0) else float(np.exp(np.average(np.log(raw_values), weights=weights)))
                            else:
                                kcor_ns_val = np.nan
                            kcor_ns_str = f"{kcor_ns_val:.4f}" if np.isfinite(kcor_ns_val) else "-"
                        elif age == -3:
                            # Compute All Ages ASMR KCOR_ns by pooling age-group KCOR_ns values using ASMR weights
                            try:
                                # Get stored weights for this sheet (same as ASMR)
                                weights_ns_asmr = _asmr_weights_for(sheet_name,None,dose_num,dose_den)
                                
                                # Get all age groups for this dose combination at reporting date
                                age_groups_data_asmr = end_data[
                                    (end_data["Dose_num"] == dose_num) & 
                                    (end_data["Dose_den"] == dose_den) &
                                    (end_data["YearOfBirth"] > 0)  # Exclude ASMR and special ages
                                ]
                                if not age_groups_data_asmr.empty and "KCOR_ns" in age_groups_data_asmr.columns:
                                    # If weights are available, use them; otherwise fall back to equal weights
                                    if not weights_ns_asmr:
                                        # Fallback to equal weights if weights not available
                                        age_list_asmr = list(age_groups_data_asmr["YearOfBirth"].unique())
                                        weights_ns_asmr = {yob: 1.0 / len(age_list_asmr) for yob in age_list_asmr}
                                    
                                    # Pool KCOR_ns values using log-space weighted average (same as ASMR)
                                    logs_ns_asmr = []
                                    wts_ns_asmr = []
                                    for yob_check_asmr, group_data_asmr in age_groups_data_asmr.groupby("YearOfBirth"):
                                        kcor_ns_age_asmr = group_data_asmr["KCOR_ns"].iloc[0] if "KCOR_ns" in group_data_asmr.columns else np.nan
                                        if np.isfinite(kcor_ns_age_asmr) and kcor_ns_age_asmr > EPS:
                                            logs_ns_asmr.append(safe_log(kcor_ns_age_asmr))
                                            wts_ns_asmr.append(weights_ns_asmr.get(yob_check_asmr, 0.0))
                                    
                                    if len(logs_ns_asmr) > 0 and sum(wts_ns_asmr) > 0:
                                        logs_arr_ns_asmr = np.array(logs_ns_asmr)
                                        wts_arr_ns_asmr = np.array(wts_ns_asmr)
                                        logK_ns_asmr = np.average(logs_arr_ns_asmr, weights=wts_arr_ns_asmr)
                                        kcor_ns_val = float(safe_exp(logK_ns_asmr))
                                    else:
                                        kcor_ns_val = np.nan
                                else:
                                    kcor_ns_val = np.nan
                            except Exception:
                                kcor_ns_val = np.nan
                            kcor_ns_str = "-" if not (isinstance(kcor_ns_val, (int, float)) and np.isfinite(kcor_ns_val)) else f"{kcor_ns_val:.4f}"
                        else:
                            # For non-ASMR ages, get KCOR_ns from data
                            try:
                                kcor_ns_val = age_data.get("KCOR_ns", pd.Series([np.nan])).iloc[0]
                            except Exception:
                                kcor_ns_val = np.nan
                            kcor_ns_str = "-" if not (isinstance(kcor_ns_val, (int, float)) and np.isfinite(kcor_ns_val)) else f"{kcor_ns_val:.4f}"

                        # Age label for output
                        age_label = year_of_birth_label(age, available_ages_by_sheet.get(sheet_name,False))
                        if age==-2 and available_ages_by_sheet.get(sheet_name,False):
                            row=age_data.iloc[0]
                            dual_print(f"    [Population coverage] dose {dose_num}: {row.population_age_groups_num} (recorded zero: {row.population_zero_enrollment_groups_num}); dose {dose_den}: {row.population_age_groups_den} (recorded zero: {row.population_zero_enrollment_groups_den}); {row.population_coverage_status}")

                        # KCOR6 mode: suppress slope parameter extraction/printing (no slope6/slope8).
                        if kcor6_enabled_effective:
                            dual_print(f"  {age_label:15} | {kcor_val:8.4f} [{ci_lower:.3f}, {ci_upper:.3f}] | {kcor_ns_str:>7}")
                            row = age_data.iloc[0]
                            dual_print(
                                f"    [Diagnostics] fit={row.get('theta0_status_num', 'unavailable')}/"
                                f"{row.get('theta0_status_den', 'unavailable')}; "
                                f"CI_method={row.get('CI_method', 'unavailable')}; "
                                f"CI_point_flagged={row.get('CI_point_flagged', 'unavailable')}; "
                                f"CI_flagged_draws={row.get('CI_flagged_draws', 'unavailable')}/"
                                f"{row.get('CI_valid_draws', 'unavailable')}; "
                                f"residual_flag={row.get('residual_screen_flag', 'unavailable')}; "
                                f"residual_unavailable={row.get('residual_screen_unavailable', 'unavailable')}; "
                                f"residual_draws_flagged={row.get('CI_residual_flagged_draws', 'unavailable')}; "
                                f"residual_draws_unavailable={row.get('CI_residual_unavailable_draws', 'unavailable')}; "
                                f"gap={row.get('gap_assumption_status', 'not_assessed')}")
                            continue
                    
                    # Fetch Slope6 normalization parameters (dict with mode, a, b, c, t_mean, tau) for numerator and denominator cohorts
                    key_age = int(age) if pd.notna(age) and not isinstance(age, (int, np.integer)) else age
                    # Try multiple key formats to handle different storage formats
                    lookup_key_num = (sheet_name, key_age, int(dose_num))
                    params_num = slope6_params_map.get(lookup_key_num, None)
                    if params_num is None:
                        # Try alternative key formats
                        params_num = slope6_params_map.get((sheet_name, key_age, dose_num), None)
                    if params_num is None:
                        key_age_int = int(key_age) if isinstance(key_age, (int, float, np.number)) else key_age
                        params_num = slope6_params_map.get((sheet_name, key_age_int, int(dose_num)), None)
                    if params_num is None:
                        # Parameters not found - this shouldn't happen if slope8 was computed
                        params_num = {"mode": "none", "b": np.nan}
                    
                    lookup_key_den = (sheet_name, key_age, int(dose_den))
                    params_den = slope6_params_map.get(lookup_key_den, None)
                    if params_den is None:
                        params_den = slope6_params_map.get((sheet_name, key_age, dose_den), None)
                    if params_den is None:
                        key_age_int = int(key_age) if isinstance(key_age, (int, float, np.number)) else key_age
                        params_den = slope6_params_map.get((sheet_name, key_age_int, int(dose_den)), None)
                    if params_den is None:
                        params_den = {"mode": "none", "b": np.nan}
                    
                    # Extract parameters from dict for logging
                    # For ASMR (age == 0), force ka/kb/tau to None since it's aggregated
                    if age == 0:
                        ka_num = None
                        kb_num = None
                        tau_num = None
                        ka_den = None
                        kb_den = None
                        tau_den = None
                        mode_num = "none"
                        mode_den = "none"
                    elif isinstance(params_num, dict):
                        mode_num = params_num.get("mode", "none")
                        if mode_num == "slope8":
                            beta_num = params_num.get("b_original", np.nan)
                            C_num = params_num.get("C", np.nan)
                            # Extract ka, kb, tau for slope8 mode; handle None and invalid values
                            ka_raw = params_num.get("ka", None)
                            ka_num = ka_raw if (ka_raw is not None and np.isfinite(ka_raw)) else None
                            kb_raw = params_num.get("kb", None)
                            kb_num = kb_raw if (kb_raw is not None and np.isfinite(kb_raw)) else None
                            tau_raw = params_num.get("tau", None)
                            # Debug: Check if tau_raw is suspiciously 0.5 (SLOPE6_QUANTILE_TAU)
                            if tau_raw is not None and abs(tau_raw - 0.5) < 1e-10:
                                # This is suspicious - tau should never be exactly 0.5 (that's the quantile level, not the depletion timescale)
                                # Use None to force display as "---" instead of showing incorrect 0.5
                                tau_num = None
                            else:
                                tau_num = tau_raw if (tau_raw is not None and np.isfinite(tau_raw) and tau_raw > EPS) else None
                            c_num = 0.0  # Not used in slope8
                        else:
                            # For non-slope8 modes, don't extract ka/kb/tau (they're not valid)
                            beta_num = params_num.get("b_original", params_num.get("b", np.nan))
                            c_num = params_num.get("c", 0.0)
                            C_num = np.nan
                            ka_num = None  # Not valid for non-slope8
                            kb_num = None  # Not valid for non-slope8
                            tau_num = None  # Not valid for non-slope8 (don't use SLOPE6_QUANTILE_TAU)
                    elif params_num is not None and not isinstance(params_num, dict):
                        # Legacy format: params_num is a scalar (shouldn't happen with slope8, but handle gracefully)
                        try:
                            beta_num = float(params_num)
                            c_num = 0.0
                            mode_num = "linear"
                            C_num = np.nan
                            ka_num = np.nan
                            kb_num = np.nan
                            tau_num = np.nan
                        except (ValueError, TypeError):
                            beta_num = np.nan
                            c_num = 0.0
                            mode_num = "none"
                            C_num = np.nan
                            ka_num = np.nan
                            kb_num = np.nan
                            tau_num = np.nan
                    else:
                        # params_num is None or invalid
                        beta_num = np.nan
                        c_num = 0.0
                        mode_num = "none"
                        C_num = np.nan
                        ka_num = np.nan
                        kb_num = np.nan
                        tau_num = np.nan
                    
                    if age != 0 and isinstance(params_den, dict):
                        mode_den = params_den.get("mode", "none")
                        if mode_den == "slope8":
                            beta_den = params_den.get("b_original", np.nan)
                            C_den = params_den.get("C", np.nan)
                            # Extract ka, kb, tau for slope8 mode; handle None and invalid values
                            ka_raw = params_den.get("ka", None)
                            ka_den = ka_raw if (ka_raw is not None and np.isfinite(ka_raw)) else None
                            kb_raw = params_den.get("kb", None)
                            kb_den = kb_raw if (kb_raw is not None and np.isfinite(kb_raw)) else None
                            tau_raw = params_den.get("tau", None)
                            # Debug: Check if tau_raw is suspiciously 0.5 (SLOPE6_QUANTILE_TAU)
                            if tau_raw is not None and abs(tau_raw - 0.5) < 1e-10:
                                # This is suspicious - tau should never be exactly 0.5 (that's the quantile level, not the depletion timescale)
                                # Use None to force display as "---" instead of showing incorrect 0.5
                                tau_den = None
                            else:
                                tau_den = tau_raw if (tau_raw is not None and np.isfinite(tau_raw) and tau_raw > EPS) else None
                            c_den = 0.0  # Not used in slope8
                        else:
                            # For non-slope8 modes, don't extract ka/kb/tau (they're not valid)
                            beta_den = params_den.get("b_original", params_den.get("b", np.nan))
                            c_den = params_den.get("c", 0.0)
                            C_den = np.nan
                            ka_den = None  # Not valid for non-slope8
                            kb_den = None  # Not valid for non-slope8
                            tau_den = None  # Not valid for non-slope8 (don't use SLOPE6_QUANTILE_TAU)
                    elif params_den is not None and not isinstance(params_den, dict):
                        # Legacy format: params_den is a scalar (shouldn't happen with slope8, but handle gracefully)
                        try:
                            beta_den = float(params_den)
                            c_den = 0.0
                            mode_den = "linear"
                            C_den = np.nan
                            ka_den = np.nan
                            kb_den = np.nan
                            tau_den = np.nan
                        except (ValueError, TypeError):
                            beta_den = np.nan
                            c_den = 0.0
                            mode_den = "none"
                            C_den = np.nan
                            ka_den = np.nan
                            kb_den = np.nan
                            tau_den = np.nan
                    else:
                        # params_den is None or invalid
                        beta_den = np.nan
                        c_den = 0.0
                        mode_den = "none"
                        C_den = np.nan
                        ka_den = np.nan
                        kb_den = np.nan
                        tau_den = np.nan
                    
                    age_label = year_of_birth_label(age, available_ages_by_sheet.get(sheet_name,False))
                    
                    # Format ka, kb values for numerator and denominator (3 significant digits)
                    def format_param(val):
                        """Format parameter value with 3 significant digits, right-aligned in 9 characters."""
                        if val is None or not np.isfinite(val):
                            return "      ---"
                        # Use 3 significant digits with appropriate format
                        abs_val = abs(val)
                        if abs_val == 0.0:
                            return "      0.0"
                        elif abs_val < 0.001:
                            # Scientific notation for very small numbers
                            return f"{val:.2e}".rjust(9)
                        elif abs_val < 1.0:
                            # 3 decimal places for numbers < 1
                            return f"{val:.3f}".rjust(9)
                        elif abs_val < 10.0:
                            # 2 decimal places for numbers 1-10
                            return f"{val:.2f}".rjust(9)
                        elif abs_val < 100.0:
                            # 1 decimal place for numbers 10-100
                            return f"{val:.1f}".rjust(9)
                        else:
                            # Integer for numbers >= 100
                            return f"{val:.0f}".rjust(9)
                    
                    # Format tau values as integers (right-aligned in 3 characters)
                    def format_tau(val):
                        """Format tau value as integer, right-aligned in 3 characters."""
                        if val is None or not np.isfinite(val):
                            return "---"
                        # Format as integer
                        return f"{int(round(val)):>3}"
                    
                    # Show ka/kb/tau if they exist and are finite, only for slope8 mode
                    # For non-slope8 modes, ka/kb/tau should be None
                    ka_num_str = format_param(ka_num if (ka_num is not None and np.isfinite(ka_num)) else None)
                    kb_num_str = format_param(kb_num if (kb_num is not None and np.isfinite(kb_num)) else None)
                    tau_num_str = format_tau(tau_num if (tau_num is not None and np.isfinite(tau_num)) else None)
                    ka_den_str = format_param(ka_den if (ka_den is not None and np.isfinite(ka_den)) else None)
                    kb_den_str = format_param(kb_den if (kb_den is not None and np.isfinite(kb_den)) else None)
                    tau_den_str = format_tau(tau_den if (tau_den is not None and np.isfinite(tau_den)) else None)
                    
                    if age == 0:
                        dual_print(f"  {age_label:15} | {kcor_val:8.4f} [{ci_lower:.3f}, {ci_upper:.3f}] | {kcor_ns_str:>7} | {abnormal_marker:>1} | {ka_num_str} {kb_num_str} {tau_num_str} {ka_den_str} {kb_den_str} {tau_den_str}")
                    else:
                        # Just show the ka/kb/tau values, no parameter details in parentheses
                        dual_print(f"  {age_label:15} | {kcor_val:8.4f} [{ci_lower:.3f}, {ci_upper:.3f}] | {kcor_ns_str:>7} | {abnormal_marker:>1} | {ka_num_str} {kb_num_str} {tau_num_str} {ka_den_str} {kb_den_str} {tau_den_str}")

            # Log the exact same fitted manufacturer result as the workbook.
            for name, rows in manufacturer_results.items():
                if rows.empty or rows.EnrollmentDate.iloc[0] != sheet_name:
                    continue
                dual_print(f"\n{name}: manufacturer KCOR")
                if "Date" not in rows:
                    dual_print(f"  unavailable: {rows.reason.iloc[0]}")
                    continue
                target = pd.Timestamp(get_reporting_date(sheet_name))
                for age, group in rows.groupby("YearOfBirth"):
                    endpoint = group[pd.to_datetime(group.Date).eq(target)]
                    if len(endpoint) != 1 or not np.isfinite(endpoint.KCOR_MP.iloc[0]):
                        dual_print(f"  {age}: unavailable at {target.date()}")
                        continue
                    row = endpoint.iloc[0]
                    dual_print(f"  {age}: M/P KCOR = {row.KCOR_MP:.4f} [{row.CI_lower:.4f}, {row.CI_upper:.4f}] ({row.CI_method})")

        dual_print("="*80)
    # End of console output section (suppressed in MC mode)

    # write (standard mode handled later with retry block)

    # Write main analysis file with retry logic
    max_retries = 3
    retry_count = 0
    
    if not _is_sa_mode():
        if MONTE_CARLO_MODE:
            # MC mode: write one sheet per iteration
            while retry_count < max_retries:
                try:
                    tmp_path = _detail_workbook_temp_path(out_path)
                    with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
                        # Write each iteration as a separate sheet
                        for i, iteration_sheet in enumerate(sheets_to_process):
                            iteration_data = all_out[i] if i < len(all_out) else pd.DataFrame()
                            if not iteration_data.empty:
                                # Drop deprecated columns
                                drop_cols = [
                                    "MR_adj_num","MR_adj_den",
                                    "CH_actual_num","CH_actual_den",
                                    "slope_num","slope_den",
                                    "scale_factor_num","scale_factor_den",
                                    "MR_smooth_num","MR_smooth_den"
                                ]
                                iteration_data_clean = iteration_data.copy()
                                for c in drop_cols:
                                    if c in iteration_data_clean.columns:
                                        iteration_data_clean.drop(columns=[c], inplace=True)
                                iteration_data_clean["Date"] = iteration_data_clean["Date"].apply(lambda x: x.date() if hasattr(x, 'date') else x)
                                # Use iteration number as sheet name
                                sheet_name = str(iteration_sheet)
                                iteration_data_clean.to_excel(writer, index=False, sheet_name=sheet_name)
                                dual_print(f"[MC] Wrote iteration {sheet_name} to sheet '{sheet_name}' ({len(iteration_data_clean)} rows)")
                            else:
                                # An empty comparison output still needs a worksheet
                                # so the input roster can be reported with failures.
                                iteration_data.to_excel(writer, index=False, sheet_name=str(iteration_sheet))
                        wave_reports = combined.attrs.get("wave_deficit_diagnostics", [])
                        if wave_reports:
                            wave_frame = pd.DataFrame(wave_reports)
                            wave_frame["deficit_fraction"] = wave_frame["deficit_weeks"].div(
                                wave_frame["wave_points"].where(wave_frame["wave_points"].gt(0))
                            )
                            wave_frame.to_excel(writer, index=False, sheet_name="wave_deficits")
                    # shutil.move otherwise treats an existing directory as a container.
                    if Path(out_path).is_dir():
                        raise IsADirectoryError(out_path)
                    shutil.move(tmp_path, out_path)
                    dual_print(f"[MC] Wrote Monte Carlo output to {out_path}")
                    break
                except Exception as e:
                    retry_count += 1
                    if retry_count >= max_retries:
                        dual_print(f"❌ Failed to write MC output after {max_retries} retries: {e}")
                        raise
                    import time
                    time.sleep(0.5)
            
            # Summarize the complete trajectories using a reporting week
            # selected from the original, never from a replicate.
            for label, (draws, planned_counts, unidentified) in mc_rosters.items():
                create_mc_summary(combined[combined.EnrollmentDate.eq(label)], dual_print, label,
                                  input_draws=draws, planned_draw_counts=planned_counts,
                                  unidentified_rows=unidentified)
        else:
            # Normal mode: write combined output
            while retry_count < max_retries:
                try:
                    # Write to /tmp (when available) to avoid slow/locked Windows target paths, then move atomically
                    tmp_path = _detail_workbook_temp_path(out_path)
                    with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
                        # Add About sheet first
                        about_data = {
                            "Field": [
                        "KCOR Version",
                        "Analysis Date", 
                        "Input File",
                        "Output File",
                        "",
                        "Configuration Parameters (effective):",
                        # FINAL_KCOR fields removed
                        "  KCOR_NORMALIZATION_WEEKS",
                        "  SLOPE_ANCHOR_T",
                        # "  SLOPE_WINDOW_SIZE",  # obsolete
                        # removed MA params
                        "  YEAR_RANGE",
                        "  ENROLLMENT_DATES",
                        "  DEBUG_VERBOSE",
                        "  OVERRIDE_DOSE_PAIRS",
                        "  OVERRIDE_YOBS",
                        "",
                        "Methodology Information:",
                        "",
                        "1. Data Preprocessing:",
                        "   - Enrollment Date Filtering: Data processing starts from enrollment date",
                        "   - Sex Aggregation: Mortality data aggregated across sexes",
                        "   - Smoothing: 8-week centered moving average applied to raw mortality rates",
                        "",
                        "2. Slope Calculation:",
                        "   - Uses predefined anchor points (e.g., weeks 53 and 114)",
                        "   - Geometric mean of smoothed MR values within ±2 week windows",
                        "   - Formula: r = (1/Δt) × ln(B̃/Ã)",
                        "",
                        "3. Mortality Rate Adjustment:",
                        "   - MR_adj = MR × exp(-slope × (t - t0))",
                        f"   - t0 = baseline week (effective normalization week = {KCOR_NORMALIZATION_WEEKS + DYNAMIC_HVE_SKIP_WEEKS})",
                        "",
                        "4. KCOR Computation (v4.1):",
                        "   - Step 1: MR_adj = MR × exp(-slope × (t - t0))",
                        "   - Step 2: hazard = -ln(1 - MR_adj); exhausted risk sets flagged",
                        "   - Step 3: CH = cumsum(hazard)",
                        "   - KCOR = CH_v / CH_u",
                        "",
                        "5. Uncertainty Quantification:",
                        "   - 95% Confidence intervals using proper uncertainty propagation",
                        "   - Binomial variance approximation for death counts",
                        "",
                        "Output Sheets:",
                        "- dose_pairs: KCOR values for all dose comparisons",
                        "  Columns (dose_pairs):",
                        "    - EnrollmentDate: Enrollment period identifier (e.g., 2021_24)",
                        "    - ISOweekDied: ISO week number of death",
                        "    - Date: Calendar date",
                        "    - YearOfBirth: Birth year or recorded-age cohort key. See population_label for the reporting group (0 indicates age pooling).",
                        "    - Dose_num: Numerator dose group",
                        "    - Dose_den: Denominator dose group",
                        "    - KCOR: Hazard ratio (CH_num/CH_den) normalized to baseline (unitless)",
                        "    - CI_lower: person-bootstrap percentile lower bound (ordinary mode; blank if unavailable)",
                        "    - CI_upper: person-bootstrap percentile upper bound (ordinary mode; blank if unavailable)",
                        "    - MR_num: Weekly mortality rate (annualized per 100,000 for display)",
                        "    - MR_num: Weekly mortality rate for numerator (annualized per 100,000)",
                        "    - CH_num: Cumulative hazard for numerator (unitless)",
                        "    - CH_actual_num: Cumulative sum of unadjusted weekly MR for numerator (unitless)",
                        "    - hazard_num: Discrete hazard for numerator (unitless)",
                        "    - slope_num: Estimated slope used for numerator",
                        "    - scale_factor_num: exp(-slope*(t - t0)) used for numerator",
                        "    - MR_smooth_num: Smoothed MR for numerator (annualized per 100,000)",
                        "    - t_num: Week index from enrollment for numerator",
                        "    - MR_den: Weekly mortality rate for denominator (annualized per 100,000)",
                        "    - MR_den: Weekly mortality rate for denominator (annualized per 100,000)",
                        "    - CH_den: Cumulative hazard for denominator (unitless)",
                        "    - CH_actual_den: Cumulative sum of unadjusted weekly MR for denominator (unitless)",
                        "    - hazard_den: Discrete hazard for denominator (unitless)",
                        "    - slope_den: Estimated slope used for denominator",
                        "    - scale_factor_den: exp(-slope*(t - t0)) used for denominator",
                        "    - MR_smooth_den: Smoothed MR for denominator (annualized per 100,000)",
                        "    - t_den: Week index from enrollment for denominator",
                        "- by_dose: Individual dose curves with complete methodology transparency", 
                        "- About: This metadata sheet",
                        "",
                        "For more information, see: https://github.com/skirsch/KCOR"
                    ],
                    "Value": [
                        VERSION,
                        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        src_path,
                        out_path,
                        "",
                        f"",
                        "",
                        "",
                        f"{KCOR_NORMALIZATION_WEEKS}",
                        f"{SLOPE_ANCHOR_T}",
                        f"",
                        # removed MA params
                        f"{YEAR_RANGE}",
                        f"{ENROLLMENT_DATES}",
                        f"{DEBUG_VERBOSE}",
                        f"{OVERRIDE_DOSE_PAIRS}",
                        f"{OVERRIDE_YOBS}",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        ""
                            ]
                        }
                        # Write main data first to ensure at least one visible sheet exists
                        # Drop deprecated/unused columns from dose_pairs before writing
                        drop_cols = [
                            "MR_adj_num","MR_adj_den",
                            "CH_actual_num","CH_actual_den",
                            "slope_num","slope_den",
                            "scale_factor_num","scale_factor_den",
                            "MR_smooth_num","MR_smooth_den"
                        ]
                        all_data = combined.copy()
                        for c in drop_cols:
                            if c in all_data.columns:
                                all_data.drop(columns=[c], inplace=True)
                        
                        # Ensure Date column exists and is in correct format
                        if "Date" not in all_data.columns and "DateDied" in all_data.columns:
                            all_data["Date"] = all_data["DateDied"]
                        if "Date" in all_data.columns:
                            all_data["Date"] = all_data["Date"].apply(lambda x: x.date() if hasattr(x, 'date') else x)
                        
                        # Enforce standard column order (Czech format) for consistency across all datasets
                        standard_col_order = [
                            "Date", "ISOweekDied", "KCOR", "CI_lower", "CI_upper",
            "KCOR_unanchored", "KCOR_anchored", "anchor_status", "anchor_date", "anchor_ratio",
                            "CI_method", "CI_valid_draws", "CI_flagged_draws", "CI_point_flagged",
                            "residual_screen_flag", "residual_screen_unavailable", "CI_residual_flagged_draws", "CI_residual_unavailable_draws",
                            "CI_undefined_anchor_draws", "CI_missing_draws", "CI_pool_composition_changed_draws", "CI_population_scope_changed_draws", "CI_unanchored_lower", "CI_unanchored_upper", "CI_unanchored_valid_draws", "CI_unanchored_method", "CI_unanchored_flagged_draws", "CI_unanchored_point_flagged",
                            "pool_contributors", "pool_expected_ages", "pool_retained_weight_fraction", "pool_composition_status",
                            "normalization_status", "unanchored_normalization_status", "unanchored_abnormal_fit", "risk_history_policy", "aggregate_scope", "gap_assumption_status",
                            "EnrollmentDate", "YearOfBirth", "population_label", "Dose_num", "Dose_den",
                            "population_age_groups_num", "population_age_groups_den", "population_zero_enrollment_groups_num", "population_zero_enrollment_groups_den", "population_coverage_status",
                            "Birth1960Status", "Birth1960AmbiguousRecords", "SourceAgeBandsWithheld", "KRFCommonMortalityEndDate",
                            "theta_num", "theta_den", "theta0_status_num", "theta0_status_den",
                            "hazard_num", "cum_hazard_num", "adj_cum_hazard_num", "t",
                            "hazard_den", "cum_hazard_den", "adj_cum_hazard_den",
                            "abnormal_fit", "mc_id"
                        ]
                        # Only include columns that exist, in the standard order
                        existing_cols_ordered = [c for c in standard_col_order if c in all_data.columns]
                        all_data = all_data[existing_cols_ordered].copy()
                        
                        all_data.to_excel(writer, index=False, sheet_name="dose_pairs")

                        # Then write About and optional debug sheet
                        # Ensure About 'Field' and 'Value' arrays are the same length
                        # by constructing them explicitly and padding Values as needed
                        about_df = pd.DataFrame([
                            ("VERSION", VERSION), ("Generated", datetime.now().isoformat(timespec="seconds")),
                            ("Input", src_path), ("Output", out_path),
                            ("Risk history policy", history_policy),
                            *([("Exit ordering", exit_ordering)] if history_policy == "allow_exits" else []),
                            ("Method", "Opening-calibrated Gompertz/gamma frailty fit; optional wave correction; anchored cumulative hazard ratio"),
                            ("Uncertainty", "Person-bootstrap percentile intervals for ordinary fixed-cohort histories; unavailable when unsupported"),
                            ("KCOR_NORMALIZATION_WEEKS", KCOR_NORMALIZATION_WEEKS),
                            ("KCOR_NORMALIZATION_WEEKS_EFFECTIVE", KCOR_NORMALIZATION_WEEKS_EFFECTIVE),
                            ("DYNAMIC_HVE_SKIP_WEEKS", DYNAMIC_HVE_SKIP_WEEKS),
                            ("SLOPE_ANCHOR_T", SLOPE_ANCHOR_T),
                            ("YEAR_RANGE", str(YEAR_RANGE)), ("AGE_RANGE", AGE_RANGE),
                            ("ENROLLMENT_DATES", str(ENROLLMENT_DATES)),
                            ("DEBUG_VERBOSE", DEBUG_VERBOSE),
                            ("OVERRIDE_DOSE_PAIRS", str(OVERRIDE_DOSE_PAIRS)), ("OVERRIDE_YOBS", str(OVERRIDE_YOBS)),
                            ("Dose pairs by enrollment", str({sh:get_dose_pairs(sh) for sh in sheets_to_process})),
                            ("Gompertz fit", str(get_gompertz_theta_fit_config())),
                            ("Frailty fit bounds", str(get_theta_degenerate_fit_config())),
                            ("Quiet windows", str(get_theta_estimation_windows())),
                            ("NPH", str(get_covid_correction_config())),
                            ("Bootstrap layout", os.environ.get("KCOR_BOOTSTRAP_LAYOUT","disjoint")),
                            ("Aggregate scope", total_scope),
                            ("Bootstrap draws", os.environ.get("KCOR_BOOTSTRAP_DRAWS","999")),
                            ("Bootstrap seed", os.environ.get("KCOR_BOOTSTRAP_SEED","33080")),
                            ("Bootstrap workers", os.environ.get("KCOR_BOOTSTRAP_WORKERS","5"))
                        ], columns=["Field","Value"])
                        about_df.to_excel(writer, index=False, sheet_name="About")
                        # Always write by_dose sheet (trim to used columns)
                        by_dose_cols = [
                            "EnrollmentDate","Date","YearOfBirth","population_label","Dose","ISOweek","population_age_groups","population_zero_enrollment_groups",
                            "Dead","Alive","MR","hazard","cum_hazard","adj_cum_hazard","Cum_deaths","Cumu_Person_Time","Time_Index"
                        ]
                        debug_trim = debug_df[[c for c in by_dose_cols if c in debug_df.columns]].copy()
                        debug_trim.to_excel(writer, index=False, sheet_name="by_dose")

                        # Add dose_pair_deaths details sheet
                        if pair_deaths_all:
                            pair_deaths_df = pd.concat(pair_deaths_all, ignore_index=True)
                        else:
                            pair_deaths_df = pd.DataFrame(columns=[
                                "EnrollmentDate","ISOweekDied","Date","YearOfBirth","Dose_num","Dose_den",
                                "Dead_num","Dead_adj_num","cumD_num","Dead_den","Dead_adj_den","cumD_den",
                                "K_raw_o","KCOR_o","CMRR","history_status_num","history_status_den","death_ratio_anchor_status"
                            ])
                        pair_deaths_df.to_excel(writer, index=False, sheet_name="dose_pair_deaths")

                        # Cohort-level theta0 diagnostics (one row per EnrollmentDate/YoB/Dose[/mc_id]).
                        theta0_diag_df = build_theta0_diagnostics_rows(kcor6_params_map)
                        if not theta0_diag_df.empty:
                            theta0_diag_df["population_label"] = [year_of_birth_label(age,available_ages_by_sheet.get(sh,False)) for sh,age in zip(theta0_diag_df.EnrollmentDate,theta0_diag_df.YearOfBirth)]
                            entries=[available_coverage_by_sheet.get(sh,{}).get(dose,("","")) if age==-2 else ("","") for sh,age,dose in zip(theta0_diag_df.EnrollmentDate,theta0_diag_df.YearOfBirth,theta0_diag_df.Dose)]
                            theta0_diag_df["population_age_groups"]=[x[0] for x in entries]
                            theta0_diag_df["population_zero_enrollment_groups"]=[x[1] for x in entries]
                            # Validation: ratio must be NaN for dose=0 rows.
                            dose0_bad_ratio = theta0_diag_df[
                                (theta0_diag_df.get("Dose", np.nan) == 0)
                                & (theta0_diag_df.get("k_hat_vs_dose0_ratio", np.nan).notna())
                            ]
                            if len(dose0_bad_ratio) > 0:
                                dual_print(
                                    f"[THETA0_DIAG_WARNING] k_hat_vs_dose0_ratio non-NaN for {len(dose0_bad_ratio)} dose=0 rows."
                                )

                            ratios = theta0_diag_df.loc[theta0_diag_df.Dose.gt(0), "h_obs_first4_vs_last4_ratio"]
                            assessed = ratios[np.isfinite(ratios)]
                            if len(ratios) and not len(assessed):
                                dual_print("[THETA0_DIAG_INFO] Within-window hazard decline unassessed for vaccinated cohorts.")
                            elif len(assessed):
                                dual_print(f"[THETA0_DIAG_INFO] {int(assessed.gt(1).sum())}/{len(assessed)} assessed "
                                           "vaccinated cohorts had a first-to-last four-week hazard ratio above one.")

                            # Validation: these diagnostic scalars should be populated for INSUFFICIENT_SIGNAL rows.
                            required_diag_cols = [
                                "h_obs_quiet_slope", "h_obs_first4_mean", "h_obs_last4_mean",
                                "h_obs_first4_vs_last4_ratio", "quiet_window_duration_weeks",
                                "k_hat_first4", "k_hat_last4",
                            ]
                            insufficient_signal_rows = theta0_diag_df[
                                theta0_diag_df.get("status", "").astype(str) == "INSUFFICIENT_SIGNAL"
                            ]
                            if len(insufficient_signal_rows) > 0:
                                missing_mask = insufficient_signal_rows[required_diag_cols].isna().any(axis=1)
                                missing_count = int(np.count_nonzero(missing_mask.to_numpy()))
                                if missing_count > 0:
                                    dual_print(
                                        f"[THETA0_DIAG_WARNING] {missing_count} INSUFFICIENT_SIGNAL rows have missing contamination diagnostics."
                                    )

                            # Run-log summary: mean k_hat_vs_dose0_ratio by dose.
                            ratio_by_dose = (
                                theta0_diag_df[
                                    (theta0_diag_df.get("Dose", np.nan) > 0)
                                    & (theta0_diag_df.get("k_hat_vs_dose0_ratio", np.nan).notna())
                                ]
                                .groupby("Dose", as_index=False)["k_hat_vs_dose0_ratio"]
                                .mean()
                            )
                            if not ratio_by_dose.empty:
                                ratio_parts = []
                                for _, _r in ratio_by_dose.sort_values("Dose").iterrows():
                                    ratio_parts.append(f"dose={int(_r['Dose'])}:mean_ratio={float(_r['k_hat_vs_dose0_ratio']):.4f}")
                                dual_print(f"[THETA0_DIAG] mean k_hat_vs_dose0_ratio by dose | {'; '.join(ratio_parts)}")
                            else:
                                dual_print("[THETA0_DIAG] mean k_hat_vs_dose0_ratio by dose | no eligible dose>0 rows")
                        theta0_diag_df.to_excel(writer, index=False, sheet_name="theta0_diagnostics")
                        def label_diagnostic_population(rows):
                            detail=pd.DataFrame(rows)
                            if {"EnrollmentDate","YearOfBirth"}<=set(detail.columns):
                                detail["population_label"]=[year_of_birth_label(age,available_ages_by_sheet.get(sh,False)) for sh,age in zip(detail.EnrollmentDate,detail.YearOfBirth)]
                                if "Dose" in detail:
                                    entries=[available_coverage_by_sheet.get(sh,{}).get(dose,("","")) if age==-2 else ("","") for sh,age,dose in zip(detail.EnrollmentDate,detail.YearOfBirth,detail.Dose)]
                                    detail["population_age_groups"]=[x[0] for x in entries]
                                    detail["population_zero_enrollment_groups"]=[x[1] for x in entries]
                            return detail
                        if combined.attrs.get("wave_deficit_diagnostics"):
                            label_diagnostic_population(combined.attrs["wave_deficit_diagnostics"]).to_excel(writer,index=False,sheet_name="wave_deficits")
                        if "gap_diagnostics" in combined.attrs:
                            label_diagnostic_population(combined.attrs["gap_diagnostics"]).to_excel(writer, index=False, sheet_name="gap_diagnostics")
                        sampling_rows=[]
                        for key,params in kcor6_params_map.items():
                            if not isinstance(params,dict):continue
                            for row in params.get("sampling_diagnostic",{}).get("sampling_weeks",[]):
                                sampling_rows.append(dict(EnrollmentDate=key[0],YearOfBirth=key[-2],Dose=key[-1],mc_id=key[1] if len(key)==4 else None,**row))
                        if sampling_rows:
                            label_diagnostic_population(sampling_rows).to_excel(writer,index=False,sheet_name="sampling_diagnostics")

                        # Manufacturer histories use the same validated point and interval path.
                        for name, rows in manufacturer_results.items():
                            rows.to_excel(writer, index=False, sheet_name=name)

                    
                    # Move temp file into place (atomic on POSIX; best-effort on Windows)
                    try:
                        os.replace(tmp_path, out_path)
                    except OSError as e:
                        # Handle cross-device move (EXDEV) by copy + replace
                        if getattr(e, 'errno', None) == 18 or 'cross-device' in str(e).lower():
                            shutil.copyfile(tmp_path, out_path)
                            os.remove(tmp_path)
                        else:
                            # If target is open in Excel, replacement will fail with PermissionError on Windows
                            raise
                    dual_print(f"[Done] Wrote {len(combined)} rows to {out_path} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                    break
                    
                except PermissionError as e:
                    retry_count += 1
                    if retry_count < max_retries:
                        print(f"\n❌ Error: Cannot access output file '{out_path}'")
                        print("   This usually means the file is open in Excel or another program.")
                        print(f"   Attempt {retry_count}/{max_retries}")
                        
                        response = input("   Please close the file and press Enter to retry (or 'q' to quit): ").strip().lower()
                        if response == 'q':
                            raise OSError(f"Cancelled writing workbook {out_path!r}") from e
                        print("   Retrying...")
                    else:
                        print(f"\n❌ Error: Failed to access '{out_path}' after {max_retries} attempts.")
                        print("   Please ensure the file is not open in Excel or another program.")
                        raise
                except Exception as e:
                    print(f"\n❌ Unexpected error writing main analysis file: {e}")
                    raise
    
    # Standard summary (SA mode is handled earlier via early-return grid sweep)
    try:
        if not create_summary_file(combined, out_path, dual_print, kcor6_params_map=kcor6_params_map, src_path=None):
            raise OSError(f"Failed to write required summary workbook next to {out_path!r}")
    finally:
        log_file_handle.close()
    
    return combined

def _compute_fit_diagnostics(H0, t_weeks, quiet_mask, k, gamma, skip):
    """Within-window residuals of the actual normalized cumulative trajectory.

    Subtract the value at quiet-window entry, so the offset carried into
    that window is retained rather than imposing one line across gaps.
    Compare to the integrated Gompertz baseline at week ends.
    This is descriptive, not an additional fit or acceptance rule.
    """
    H=np.asarray(H0,float);t=np.asarray(t_weeks,float);quiet=np.asarray(quiet_mask,bool)
    if len(H)!=len(t) or quiet.shape!=t.shape or not np.isfinite(k) or k<=0 or not np.isfinite(gamma) or gamma<=0:
        return None
    ix=np.flatnonzero(quiet & np.isfinite(H) & np.isfinite(t) & (t>=skip))
    if not ix.size:return None
    segments=np.split(ix,np.flatnonzero((np.diff(ix)!=1)|(np.diff(t[ix])!=1))+1)
    residuals=[];windows=[]
    for seg in segments:
        first=int(seg[0]);start=t[first]-skip
        if first and (not np.isfinite(H[first-1]) or t[first]-t[first-1]!=1):continue
        if not first and start!=0:continue
        entry=H[first-1] if first else 0.
        elapsed=t[seg]-t[first]+1.
        expected=k*np.exp(gamma*start)*np.expm1(gamma*elapsed)/gamma
        e=H[seg]-entry-expected
        drift=float(np.polyfit(elapsed/52.,e,1)[0]) if len(seg)>=2 else np.nan
        residuals.extend(e.tolist())
        windows.append(dict(start_week=float(t[first]),end_week=float(t[seg[-1]]),n_bins=len(seg),
                            mean_residual=float(np.mean(e)),max_abs_dev=float(np.max(np.abs(e))),
                            drift_per_year=drift))
    if not residuals:return None
    e=np.asarray(residuals);drifts=[w["drift_per_year"] for w in windows if np.isfinite(w["drift_per_year"])]
    return dict(mean=float(np.mean(e)),sd=float(np.std(e,ddof=1)) if len(e)>1 else np.nan,
                max_abs_dev=float(np.max(np.abs(e))),
                drift_per_year=max(drifts,key=abs) if drifts else np.nan,n_bins=len(e),
                shape_windows=windows)


def _update_normalized_shape_diagnostics(df, params_map, sheet_name, gamma):
    """Compare the normalized curve across the full designated quiet windows."""
    wave_cfg = get_covid_correction_config()
    wave_bounds = None
    if wave_cfg and wave_cfg.get("apply_correction"):
        start = wave_cfg["start_dt"].isocalendar()
        end = wave_cfg["end_dt"].isocalendar()
        wave_bounds = (start.year * 100 + start.week, end.year * 100 + end.week)
    groups=["YearOfBirth","Dose"]
    if MONTE_CARLO_MODE and "mc_id" in df:groups=["mc_id"]+groups
    for key,g in df.groupby(groups,sort=False):
        key=key if isinstance(key,tuple) else (key,)
        params=params_map.get((sheet_name,*map(int,key)))
        if not isinstance(params,dict):continue
        g=g.sort_values("t")
        t=g["t"].to_numpy(float)
        # The opening weeks can be quiet even when used only to calibrate k.
        quiet = np.isin(t, params.get("shape_quiet_weeks", []))
        risk = g["Alive"].to_numpy(float)
        quiet &= np.logical_and.accumulate(np.isfinite(risk) & (risk > 0))
        if wave_bounds is not None:
            iso = g["DateDied"].dt.isocalendar()
            week = (iso.year * 100 + iso.week).to_numpy(float, na_value=np.nan)
            quiet &= (week < wave_bounds[0]) | (week > wave_bounds[1])
        result=_compute_fit_diagnostics(g["CH"].to_numpy(float),t,quiet,
                                        params.get("k_hat",np.nan),gamma,DYNAMIC_HVE_SKIP_WEEKS)
        if result is not None:params.update(result)


def create_summary_file(combined_data, out_path, dual_print, kcor6_params_map=None, src_path=None):
    import json
    # Note: src_path parameter kept for compatibility but not used - we extract H0 from combined_data instead
    """Create KCOR_summary.xlsx with one sheet per enrollment date, formatted like console output."""
    import os
    
    # Determine summary file path
    out_dir = os.path.dirname(out_path)
    summary_name = _summary_workbook_name()
    summary_path = os.path.join(out_dir, summary_name)
    
    dual_print(f"[Summary] Creating summary file: {summary_path}")
    
    # Group data by EnrollmentDate (enrollment date)
    sheets = combined_data["EnrollmentDate"].unique()
    
    # Build gamma-frailty fit diagnostics rows
    mc_caps = {}
    if MONTE_CARLO_MODE and {"EnrollmentDate", "mc_id", "MCDoseCap"}.issubset(combined_data):
        caps = combined_data[["EnrollmentDate", "mc_id", "MCDoseCap"]].dropna().drop_duplicates()
        mc_caps = caps.set_index(["EnrollmentDate", "mc_id"])["MCDoseCap"].to_dict()

    gamma_frailty_rows = []
    if kcor6_params_map is not None:
        # Format quiet window label (e.g., "2023W01–2023W52")
        # Convert ISO format "YYYY-WW" to "YYYYWww" format
        def iso_to_w_format(iso_str):
            y, w = iso_str.split("-")
            return f"{y}W{int(w):02d}"
        quiet_window_label = f"{iso_to_w_format(KCOR6_QUIET_START_ISO)}–{iso_to_w_format(KCOR6_QUIET_END_ISO)}"
        
        # Get all unique enrollment dates
        enrollment_dates = combined_data["EnrollmentDate"].unique()
        
        for enrollment_date in enrollment_dates:
            # Get reporting date for this enrollment (1 year from enrollment)
            reporting_date_str = get_reporting_date(enrollment_date) or ""
            if not reporting_date_str:
                # Fallback: use max date from combined_data for this enrollment
                sheet_data = combined_data[combined_data["EnrollmentDate"] == enrollment_date]
                if not sheet_data.empty:
                    reporting_date_str = sheet_data["Date"].max().strftime("%Y-%m-%d")
                else:
                    reporting_date_str = ""
            
            # Get unique YearOfBirth values for this enrollment
            enrollment_data = combined_data[combined_data["EnrollmentDate"] == enrollment_date].copy()
            unique_yobs = enrollment_data["YearOfBirth"].unique()
            
            # For each YearOfBirth, get unique doses from Dose_num and Dose_den
            for year_of_birth in unique_yobs:
                yob_data = enrollment_data[enrollment_data["YearOfBirth"] == year_of_birth]
                unique_doses = set()
                if "Dose_num" in yob_data.columns:
                    unique_doses.update(yob_data["Dose_num"].unique())
                if "Dose_den" in yob_data.columns:
                    unique_doses.update(yob_data["Dose_den"].unique())
                
                mc_ids = [None]
                if MONTE_CARLO_MODE and "mc_id" in yob_data.columns:
                    mc_ids = sorted(yob_data["mc_id"].dropna().unique().tolist())
                for mc_id, dose in ((i, d) for i in mc_ids for d in unique_doses):
                    # Determine age_group label
                    if year_of_birth == 0:
                        age_group = "Age-pooled anchored KCOR"
                        yob_label = "All"
                    elif year_of_birth == -2:
                        label_rows = yob_data[yob_data.mc_id.eq(mc_id)] if mc_id is not None else yob_data
                        age_group = label_rows["population_label"].iloc[0] if "population_label" in label_rows and not label_rows.empty else "All Ages"
                        yob_label = -2
                    elif year_of_birth == POST_1960_COHORT_YOB:
                        age_group = "-60 (born 1960+)"
                        yob_label = POST_1960_COHORT_YOB
                    elif year_of_birth == -1:
                        age_group = "(unknown)"
                        yob_label = "Unknown"
                    else:
                        age_group = year_of_birth_label(year_of_birth)
                        yob_label = str(int(year_of_birth))
                    
                    # Get diagnostics from kcor6_params_map (computed during fit)
                    params_key = (enrollment_date, int(year_of_birth), int(dose))
                    if mc_id is not None:
                        params_key = (enrollment_date, int(mc_id), int(year_of_birth), int(dose))
                    params = kcor6_params_map.get(params_key)
                    
                    if params is not None:
                        # Extract diagnostics that were computed during the fit
                        theta_hat = params.get("theta_hat", np.nan)
                        theta0_hat = params.get("theta0_hat", theta_hat)
                        theta0_raw = params.get("theta0_raw", np.nan)
                        theta_applied = params.get("theta_applied", theta_hat)
                        theta_source = params.get("theta_source", "legacy_quiet_window")
                        quiet_window = params.get("quiet_window", quiet_window_label)
                        total_quiet_deaths = params.get("total_quiet_deaths", np.nan)
                        insufficient_deaths = bool(params.get("insufficient_deaths", False))
                        degenerate_fit = bool(params.get("degenerate_fit", False))
                        k_hat = params.get("k_hat", np.nan)
                        theta_fit_status = params.get("theta_fit_status", "")
                        relRMSE_hazard_fit = params.get("relRMSE_hazard_fit", np.nan)
                        mean = params.get("mean", np.nan)
                        sd = params.get("sd", np.nan)
                        max_abs_dev = params.get("max_abs_dev", np.nan)
                        drift_per_year = params.get("drift_per_year", np.nan)
                        n_bins = params.get("n_bins", params.get("n_obs", 0))
                        
                        # Preserve failed Monte Carlo fits as diagnostic evidence.
                        if mc_id is not None or np.isfinite(theta0_hat) or np.isfinite(k_hat):
                            gamma_frailty_rows.append({
                                **({"mc_id": int(mc_id), "theta0_status": params.get("theta0_status", "")} if mc_id is not None else {}),
                                "reporting_date": reporting_date_str,
                                "enrollment_date": enrollment_date,
                                "age_group": age_group,
                                "year_of_birth": yob_label,
                                "dose": int(dose),
                                **({"MCDoseCap": mc_caps.get((enrollment_date, mc_id), np.nan),
                                    "dose_label": _mc_dose_label(dose, mc_caps.get((enrollment_date, mc_id)))}
                                   if mc_id is not None else {}),
                                "quiet_window": quiet_window,
                                "theta_source": theta_source,
                                "total_quiet_deaths": total_quiet_deaths,
                                "insufficient_deaths": insufficient_deaths,
                                "degenerate_fit": degenerate_fit,
                                "theta0_raw": theta0_raw,
                                "theta_applied": theta_applied,
                                "theta0_hat": theta0_hat,
                                "theta_hat": theta_hat,
                                "k_hat": k_hat,
                                "theta_fit_status": theta_fit_status,
                                "relRMSE_hazard_fit": relRMSE_hazard_fit,
                                "mean": mean,
                                "sd": sd,
                                "max_abs_dev": max_abs_dev,
                                "drift_per_year": drift_per_year,
                                "shape_metric": "within_window_Gompertz_residual" if params.get("shape_windows") else "unavailable",
                                "shape_windows": json.dumps(params.get("shape_windows", []), default=float),
                                "n_bins": n_bins,
                            })
    
    # Sort gamma_frailty_rows by: reporting_date, enrollment_date, age_group, year_of_birth, dose
    if gamma_frailty_rows:
        gamma_frailty_rows.sort(key=lambda x: (
            x["reporting_date"],
            x["enrollment_date"],
            x["age_group"],
            x["year_of_birth"],
            x["dose"],
            x.get("mc_id", -1)
        ))

    theta0_status_summary_rows = []

    def _theta0_status_from_params(params):
        if not isinstance(params, dict):
            return "NOT_IDENTIFIED"
        status = str(params.get("theta0_status", "") or "").strip()
        if status:
            return status
        if bool(params.get("identifiability_flag", False)):
            return "NOT_IDENTIFIED"
        if bool(params.get("insufficient_deaths", False)):
            return "INSUFFICIENT_DEATHS"
        if bool(params.get("insufficient_signal", False)):
            return "INSUFFICIENT_SIGNAL"
        if bool(params.get("theta_hit_bound", False)):
            return "THETA_UPPER_BOUND"
        return "OK"

    def _theta0_params_lookup(enrollment_date, yob, dose, mc_id=None):
        if not isinstance(kcor6_params_map, dict):
            return None
        key = (enrollment_date, int(yob), int(dose))
        if MONTE_CARLO_MODE and mc_id is not None and pd.notna(mc_id):
            key = (enrollment_date, int(mc_id), int(yob), int(dose))
        params = kcor6_params_map.get(key)
        return params if isinstance(params, dict) else None

    theta_degen_cfg_local = get_theta_degenerate_fit_config()
    min_quiet_deaths_for_quality = int(theta_degen_cfg_local.get("min_quiet_deaths", 30))
    
    # Write summary file with retry logic
    max_retries = 3
    retry_count = 0
    
    while retry_count < max_retries:
        try:
            with pd.ExcelWriter(summary_path, engine='openpyxl') as writer:
                for sheet_name in sorted(sheets):
                    sheet_data = combined_data[combined_data["EnrollmentDate"] == sheet_name].copy()
                    
                    # Use reporting date per cohort (sheet) - 1 year from enrollment
                    sheet_data["Date"] = pd.to_datetime(sheet_data["Date"])
                    target_str = get_reporting_date(sheet_name)
                    if target_str:
                        try:
                            target_dt = pd.to_datetime(target_str)
                        except Exception:
                            target_dt = None
                    else:
                        target_dt = None
                    coverage_limited = False
                    if target_dt is not None and "KRFCommonMortalityEndDate" in sheet_data:
                        report_date = target_dt
                        coverage_limited = target_dt + pd.Timedelta(days=6) > pd.Timestamp(
                            sheet_data.KRFCommonMortalityEndDate.iloc[0])
                    elif target_dt is not None and not sheet_data.empty:
                        diffs = (sheet_data["Date"] - target_dt).abs()
                        idxmin = diffs.idxmin()
                        report_date = sheet_data.loc[idxmin, "Date"]
                    else:
                        report_date = sheet_data["Date"].max()
                    latest_data = sheet_data[sheet_data["Date"] == report_date]
                    
                    # Compact counts of theta0 status for this enrollment date.
                    theta_counts = {"OK": 0, "INSUFFICIENT_SIGNAL": 0, "INSUFFICIENT_DEATHS": 0, "NOT_IDENTIFIED": 0, "THETA_UPPER_BOUND": 0}
                    quality_hits = set()
                    if isinstance(kcor6_params_map, dict):
                        for key, params in kcor6_params_map.items():
                            if not isinstance(key, tuple) or len(key) not in (3, 4):
                                continue
                            if str(key[0]) != str(sheet_name):
                                continue
                            mc_id = key[1] if len(key) == 4 else None
                            st = _theta0_status_from_params(params)
                            if st not in theta_counts:
                                st = "NOT_IDENTIFIED"
                            theta_counts[st] += 1
                            if st != "OK":
                                try:
                                    yob_val = int(key[-2])
                                    dose_val = int(key[-1])
                                except Exception:
                                    continue
                                total_qd = params.get("total_quiet_deaths", np.nan)
                                try:
                                    total_qd = float(total_qd)
                                except Exception:
                                    total_qd = np.nan
                                if (
                                    yob_val > 0
                                    and yob_val <= 1960
                                    and dose_val == 0
                                    and np.isfinite(total_qd)
                                    and total_qd >= float(min_quiet_deaths_for_quality)
                                ):
                                    quality_hits.add((mc_id, yob_val, dose_val, st))
                    any_non_ok_theta = bool(
                        theta_counts["INSUFFICIENT_SIGNAL"] > 0
                        or theta_counts["INSUFFICIENT_DEATHS"] > 0
                        or theta_counts["NOT_IDENTIFIED"] > 0
                        or theta_counts["THETA_UPPER_BOUND"] > 0
                    )
                    quality_hits_sorted = sorted(quality_hits, key=lambda item: (-1 if item[0] is None else item[0], *item[1:]))
                    quality_flag = bool(quality_hits_sorted)
                    quality_flag_detail = ", ".join(
                        (f"(mc_id={int(mc_id)},{int(yob_val)},{int(dose_val)},{str(status_val)})"
                         if mc_id is not None else f"({int(yob_val)},{int(dose_val)},{str(status_val)})")
                        for mc_id, yob_val, dose_val, status_val in quality_hits_sorted
                    )
                    theta0_status_summary_rows.append({
                        "enrollment_date": sheet_name,
                        "reporting_date": report_date.strftime("%Y-%m-%d"),
                        "OK": int(theta_counts["OK"]),
                        "INSUFFICIENT_SIGNAL": int(theta_counts["INSUFFICIENT_SIGNAL"]),
                        "INSUFFICIENT_DEATHS": int(theta_counts["INSUFFICIENT_DEATHS"]),
                        "NOT_IDENTIFIED": int(theta_counts["NOT_IDENTIFIED"]),
                        "THETA_UPPER_BOUND": int(theta_counts["THETA_UPPER_BOUND"]),
                        "any_non_ok_status": any_non_ok_theta,
                        "quality_flag": quality_flag,
                        "quality_flag_detail": quality_flag_detail,
                    })

                    # Create summary format similar to console output
                    summary_rows = []
                    # Insert a header noting reporting date for this sheet
                    summary_rows.append({
                        "Dose_Combination": f"Reporting date: {report_date.strftime('%Y-%m-%d')}",
                        "YearOfBirth": "",
                        "KCOR": "",
                        "CI_Lower": "",
                        "CI_Upper": "",
                        "Any_NonOK_Status": any_non_ok_theta,
                        "theta0_hat_num": "",
                        "theta0_hat_den": "",
                        "n_quiet_bins_prewave_num": "",
                        "n_quiet_bins_prewave_den": "",
                    })
                    
                    if coverage_limited:
                        summary_rows.append({"Dose_Combination":
                            "Reporting endpoint unavailable beyond documented common mortality coverage"})

                    # Get unique dose pairs for this sheet
                    pair_columns = ["Dose_num", "Dose_den"]
                    has_cap = MONTE_CARLO_MODE and "MCDoseCap" in latest_data
                    if has_cap:
                        pair_columns.append("MCDoseCap")
                    dose_pairs = latest_data[pair_columns].drop_duplicates().sort_values(pair_columns)

                    for _, dose_pair in dose_pairs.iterrows():
                        dose_num, dose_den = dose_pair["Dose_num"], dose_pair["Dose_den"]
                        cap = dose_pair.get("MCDoseCap")
                        dose_label_num = _mc_dose_label(dose_num, cap) if has_cap else str(dose_num)
                        dose_label_den = _mc_dose_label(dose_den, cap) if has_cap else str(dose_den)
                        
                        # Get data for this dose combination
                        dose_data = latest_data[
                            (latest_data["Dose_num"] == dose_num) & 
                            (latest_data["Dose_den"] == dose_den)
                        ]
                        if has_cap:
                            dose_data = dose_data[dose_data.MCDoseCap.eq(cap) if pd.notna(cap) else dose_data.MCDoseCap.isna()]

                        # Sort ages: negative ages first (0, -2, -1), then positive ages
                        def age_sort_key(age):
                            if age == 0:
                                return (0, 0)  # ASMR first
                            elif age == -2:
                                return (0, 1)  # All ages second
                            elif age == POST_1960_COHORT_YOB:
                                return (0, 2)  # Born 1960+ aggregate third
                            elif age == -1:
                                return (0, 3)  # Unknown fourth
                            else:
                                return (1, age)  # Regular ages after
                        
                        dose_data = dose_data.copy()
                        dose_data["_sort_key"] = dose_data["YearOfBirth"].apply(age_sort_key)
                        dose_data = dose_data.sort_values("_sort_key").drop(columns=["_sort_key"])
                        
                        # Add header row for this dose combination
                        summary_rows.append({
                            "Dose_Combination": f"{dose_label_num} vs {dose_label_den}",
                            "YearOfBirth": "",
                            "KCOR": "",
                            "CI_Lower": "",
                            "CI_Upper": "",
                            "Any_NonOK_Status": any_non_ok_theta,
                            "theta0_hat_num": "",
                            "theta0_hat_den": "",
                            "n_quiet_bins_prewave_num": "",
                            "n_quiet_bins_prewave_den": "",
                        })
                        
                        # Add data rows for each age group
                        for _, row in dose_data.iterrows():
                            age = row["YearOfBirth"]
                            age_label = row.get("population_label",year_of_birth_label(age))
                            
                            # Check if abnormal fit flag is present
                            abnormal_fit_flag = row.get("abnormal_fit", False) if "abnormal_fit" in row.index else False
                            abnormal_marker = "*" if abnormal_fit_flag else ""
                            theta0_hat_num = np.nan
                            theta0_hat_den = np.nan
                            n_qb_pre_num = np.nan
                            n_qb_pre_den = np.nan
                            row_theta_non_ok = False
                            mc_id = row.get("mc_id") if MONTE_CARLO_MODE else None
                            params_num = _theta0_params_lookup(sheet_name, age, dose_num, mc_id)
                            params_den = _theta0_params_lookup(sheet_name, age, dose_den, mc_id)
                            if isinstance(params_num, dict):
                                theta0_hat_num = params_num.get("theta0_hat", params_num.get("theta_hat", np.nan))
                                n_qb_pre_num = params_num.get("n_quiet_bins_prewave", np.nan)
                                row_theta_non_ok = row_theta_non_ok or (_theta0_status_from_params(params_num) != "OK")
                            if isinstance(params_den, dict):
                                theta0_hat_den = params_den.get("theta0_hat", params_den.get("theta_hat", np.nan))
                                n_qb_pre_den = params_den.get("n_quiet_bins_prewave", np.nan)
                                row_theta_non_ok = row_theta_non_ok or (_theta0_status_from_params(params_den) != "OK")
                            
                            if age == 0:
                                contributors = str(row.get("pool_contributors", "") or "").split(",")
                                row_theta_non_ok = any(
                                    _theta0_status_from_params(_theta0_params_lookup(sheet_name, int(yob), dose, mc_id)) != "OK"
                                    for yob in contributors if yob.strip().isdigit() for dose in (dose_num, dose_den)
                                ) if any(yob.strip().isdigit() for yob in contributors) else np.nan

                            summary_rows.append({
                                "Dose_Combination": "",
                                "YearOfBirth": age_label,
                                **({"MCDoseCap": cap, "dose_label_num": dose_label_num,
                                    "dose_label_den": dose_label_den} if has_cap else {}),
                                "population_age_groups_num": row.get("population_age_groups_num",""),
                                "population_age_groups_den": row.get("population_age_groups_den",""),
                                "population_zero_enrollment_groups_num": row.get("population_zero_enrollment_groups_num",""),
                                "population_zero_enrollment_groups_den": row.get("population_zero_enrollment_groups_den",""),
                                "population_coverage_status": row.get("population_coverage_status",""),
                                "KCOR": f"{row['KCOR']:.4f}{abnormal_marker}",
                                "CI_Lower": f"{row['CI_lower']:.3f}",
                                "CI_Upper": f"{row['CI_upper']:.3f}",
                                "CI_method": row.get("CI_method") if pd.notna(row.get("CI_method")) and row.get("CI_method") else "unavailable",
                                "CI_valid_draws": row.get("CI_valid_draws", np.nan),
                                "CI_flagged_draws": row.get("CI_flagged_draws", np.nan),
                                "CI_point_flagged": row.get("CI_point_flagged", np.nan),
                                "theta0_status_num": row.get("theta0_status_num", ""),
                                "theta0_status_den": row.get("theta0_status_den", ""),
                                "residual_screen_flag": row.get("residual_screen_flag", np.nan),
                                "residual_screen_unavailable": row.get("residual_screen_unavailable", np.nan),
                                "CI_residual_flagged_draws": row.get("CI_residual_flagged_draws", np.nan),
                                "CI_residual_unavailable_draws": row.get("CI_residual_unavailable_draws", np.nan),
                                "gap_assumption_status": row.get("gap_assumption_status", "not_assessed"),
                                "KCOR_unanchored": row.get("KCOR_unanchored", np.nan),
                                "KCOR_anchored": row.get("KCOR_anchored", np.nan),
                                "anchor_status": row.get("anchor_status", ""),
                                "normalization_status": row.get("normalization_status", ""),
                                "anchor_date": row.get("anchor_date", pd.NaT),
                                "anchor_ratio": row.get("anchor_ratio", np.nan),
                                "CI_undefined_anchor_draws": row.get("CI_undefined_anchor_draws", np.nan),
                                "CI_missing_draws": row.get("CI_missing_draws", np.nan),
                                "CI_pool_composition_changed_draws": row.get("CI_pool_composition_changed_draws", np.nan),
                                "CI_population_scope_changed_draws": row.get("CI_population_scope_changed_draws", np.nan),
                                "pool_contributors": row.get("pool_contributors", ""),
                                "pool_expected_ages": row.get("pool_expected_ages", ""),
                                "pool_retained_weight_fraction": row.get("pool_retained_weight_fraction", np.nan),
                                "pool_composition_status": row.get("pool_composition_status", ""),
                                "CI_unanchored_lower": row.get("CI_unanchored_lower", np.nan),
                                "CI_unanchored_upper": row.get("CI_unanchored_upper", np.nan),
                                "CI_unanchored_valid_draws": row.get("CI_unanchored_valid_draws", np.nan),
                                "CI_unanchored_method": row.get("CI_unanchored_method", ""),

                                "Any_NonOK_Status": any_non_ok_theta,
                                "theta0_hat_num": theta0_hat_num,
                                "theta0_hat_den": theta0_hat_den,
                                "n_quiet_bins_prewave_num": n_qb_pre_num,
                                "n_quiet_bins_prewave_den": n_qb_pre_den,
                                "Row_Theta0_NonOK": row_theta_non_ok,
                                **({"mc_id": int(mc_id)} if mc_id is not None and pd.notna(mc_id) else {}),
                            })
                        
                        # Add empty row for separation
                        summary_rows.append({
                            "Dose_Combination": "",
                            "YearOfBirth": "",
                            "KCOR": "",
                            "CI_Lower": "",
                            "CI_Upper": "",
                            "Any_NonOK_Status": any_non_ok_theta,
                            "theta0_hat_num": "",
                            "theta0_hat_den": "",
                            "n_quiet_bins_prewave_num": "",
                            "n_quiet_bins_prewave_den": "",
                        })
                    
                    # Create DataFrame and write to Excel
                    summary_df = pd.DataFrame(summary_rows)
                    summary_df.to_excel(writer, index=False, sheet_name=sheet_name)
                    
                    dual_print(f"  - {sheet_name}: {len(dose_pairs)} dose combinations, {len(summary_rows)} summary rows")

                # Write compact status counts per enrollment date for quick triage.
                if theta0_status_summary_rows:
                    theta0_status_df = pd.DataFrame(theta0_status_summary_rows)
                    status_col_order = [
                        "enrollment_date", "reporting_date", "OK", "INSUFFICIENT_SIGNAL",
                        "INSUFFICIENT_DEATHS", "NOT_IDENTIFIED", "THETA_UPPER_BOUND", "any_non_ok_status",
                        "quality_flag", "quality_flag_detail"
                    ]
                    theta0_status_df = theta0_status_df[[c for c in status_col_order if c in theta0_status_df.columns]]
                    theta0_status_df.to_excel(writer, index=False, sheet_name="theta0_status_summary")
                    dual_print(
                        f"  - theta0_status_summary: {len(theta0_status_df)} enrollment rows "
                        f"(file={summary_path}, sheet=theta0_status_summary)"
                    )
                    for _, row in theta0_status_df.iterrows():
                        dual_print(
                            "    "
                            f"{row.get('enrollment_date', '')}: any_non_ok_status={bool(row.get('any_non_ok_status', False))}, "
                            f"quality_flag={bool(row.get('quality_flag', False))}, "
                            f"quality_flag_detail={str(row.get('quality_flag_detail', '') or '')}"
                        )

                # Write gamma-frailty fit diagnostics worksheet
                if gamma_frailty_rows:
                    gamma_frailty_df = pd.DataFrame(gamma_frailty_rows)
                    # Ensure columns are in the correct order
                    column_order = [
                        "reporting_date", "enrollment_date", "age_group", "year_of_birth", "dose", "dose_label",
                        "MCDoseCap", "mc_id", "theta0_status",
                        "quiet_window", "theta_source", "total_quiet_deaths", "insufficient_deaths", "degenerate_fit",
                        "theta_fit_status", "theta0_raw", "theta_applied", "theta0_hat", "theta_hat", "k_hat",
                        "relRMSE_hazard_fit", "mean", "sd", "max_abs_dev",
                        "drift_per_year", "n_bins", "shape_metric", "shape_windows"
                    ]
                    gamma_frailty_df = gamma_frailty_df[[col for col in column_order if col in gamma_frailty_df.columns]]
                    gamma_frailty_df.to_excel(writer, index=False, sheet_name="gamma_frailty_fit")
                    dual_print(
                        f"  - gamma_frailty_fit: {len(gamma_frailty_df)} diagnostic rows "
                        f"(file={summary_path}, sheet=gamma_frailty_fit)"
                    )
            
            # If we get here, the file was written successfully
            dual_print(f"[Summary] Created summary with {len(sheets)} enrollment periods")
            return summary_path
            
        except PermissionError as e:
            retry_count += 1
            if retry_count < max_retries:
                print(f"\n❌ Error: Cannot access summary file '{summary_path}'")
                print("   This usually means the file is open in Excel or another program.")
                print(f"   Attempt {retry_count}/{max_retries}")
                
                response = input("   Please close the file and press Enter to retry (or 'q' to quit): ").strip().lower()
                if response == 'q':
                    print("   Exiting...")
                    return None
                print("   Retrying...")
            else:
                print(f"\n❌ Error: Failed to access '{summary_path}' after {max_retries} attempts.")
                print("   Please ensure the file is not open in Excel or another program.")
                return None
        except Exception as e:
            print(f"\n❌ Unexpected error creating summary file: {e}")
            return None
    
    return None

MC_METADATA_COLUMNS = ("MCSourceYOBStart", "MCSourceYOBEnd", "MCSourceBirthBandYears", "MCDoseCap", "MCPlannedDraws")


def _mc_metadata_by_draw(df, sheet):
    """Read optional record-level producer metadata without imposing it on legacy input."""
    groups = df.groupby("mc_id", dropna=False) if "mc_id" in df else [(int(sheet) if sheet.isdigit() else sheet, df)]
    result = {}
    for draw, rows in groups:
        if pd.isna(draw):
            continue
        metadata = {}
        for col in MC_METADATA_COLUMNS:
            if col not in rows or rows[col].isna().all():
                continue
            values = pd.to_numeric(rows[col], errors="coerce").unique()
            if len(values) != 1 or not np.isfinite(values[0]) or values[0] != int(values[0]):
                raise ValueError(f"Inconsistent {col} in MC iteration {draw}")
            metadata[col] = int(values[0])
            if col == "MCSourceBirthBandYears" and metadata[col] < 1:
                raise ValueError(f"Invalid {col} in MC iteration {draw}")
        result[draw] = metadata
    return result


def _mc_population_label(label, age, metadata):
    lo, hi = metadata.get("MCSourceYOBStart"), metadata.get("MCSourceYOBEnd")
    width = metadata.get("MCSourceBirthBandYears")
    if lo is not None and hi is not None:
        if age == POST_1960_COHORT_YOB:
            lo = max(lo, 1960)
        elif age > 0:
            lo = max(lo, age, int(MC_YOB_START))
            hi = min(hi, age + int(AGE_RANGE or 1) - 1, int(MC_YOB_END))
            if lo > hi:
                return label
            if pd.notna(width) and width > 1:
                first = ((int(lo) + int(width) - 1) // int(width)) * int(width)
                last = (int(hi) // int(width)) * int(width)
                if first <= last:
                    lo, hi = first, last + int(width) - 1
            return f"Year {lo}" if lo == hi else f"{lo}-{hi}"
        elif age not in (-2, -3, 0):
            return label
        if int(lo) > 0 and pd.notna(width) and width > 1:
            width = int(width)
            first = ((int(lo) + width - 1) // width) * width
            last = (int(hi) // width) * width
            if first <= last:
                bounds = f"{first}-{first+width-1}"
                if last > first:
                    bounds += f" through {last}-{last+width-1}"
                return f"{label} (source birth bands {bounds})"
        bounds = str(lo) if lo == hi else f"{lo}-{hi}"
        unit = "birth years" if width == 1 else "birth-year labels"
        return f"{label} (source {unit} {bounds})"
    return label


def _mc_dose_label(dose, cap=None):
    return f"{dose:g}+" if cap is not None and dose == cap else f"{dose:g}"


def create_mc_summary(rows, dual_print, enrollment_label="2022_06", *, input_draws=(), planned_draw_counts=(), unidentified_rows=0):
    """Use one original reporting week and the complete required draw roster.

    External legacy workbooks have no declared planned count. The roster of
    supplied input IDs is retained; missing IDs cannot be inferred from those
    inputs. Record-level producer workbooks declare the planned count (IDs
    1..N), including draws not represented in the weekly output.
    """
    label = str(enrollment_label or "2022_06")
    target = pd.Timestamp(get_reporting_date(label))
    observed = set(input_draws)
    required = observed | {0}
    planned_counts = set(planned_draw_counts)
    if planned_counts:
        if min(planned_counts) < 0:
            raise ValueError("Negative MCPlannedDraws")
        required |= set(range(max(planned_counts) + 1))
    roster = sorted(required, key=lambda x: (0, x) if isinstance(x, (int, float, np.number)) else (1, str(x)))
    draws = [draw for draw in roster if draw != 0]
    plan_consistent = not planned_counts or (
        len(planned_counts) == 1 and observed <= set(range(max(planned_counts) + 1)))
    dual_print("\n" + "="*80)
    dual_print(f"MONTE CARLO SUMMARY - KCOR VALUES AT REPORTING DATE ({label})")
    dual_print("="*80)
    dual_print(f"Requested reporting date: {target.date()}")
    dual_print(f"Required draw IDs ({'declared plan' if planned_counts else 'supplied input roster; external plan not declared'}): {draws}")
    if not plan_consistent:
        dual_print("Inconsistent declared Monte Carlo roster; intervals unavailable.")
    if unidentified_rows:
        dual_print(f"Input rows with unknown iteration ID: {unidentified_rows}; intervals unavailable.")
        plan_consistent = False
    if 0 < len(draws) <= 3:
        dual_print("Note: intervals from this small number of resamples are illustrative, not calibrated coverage.")
    from bootstrap_reporting import flagged
    df_mc = rows.rename(columns={"mc_id": "Iteration"}).copy()
    df_mc["Date"] = pd.to_datetime(df_mc["Date"])
    signature_cols = [c for c in (
        "population_label", "population_age_groups_num", "population_age_groups_den",
        "MCSourceYOBStart", "MCSourceYOBEnd", "MCSourceBirthBandYears", "MCDoseCap") if c in df_mc]
    counts = ("population_age_groups_num", "population_age_groups_den")
    # Include draw-only signatures for diagnostics, but they cannot form an
    # interval without an original estimate for that same population.
    def age_sort_key(age):
        order = {0: 0, -2: 1, POST_1960_COHORT_YOB: 2, -1: 3}
        return (0, order[age]) if age in order else (1, age)
    for num, den in get_dose_pairs(label):
        pair = df_mc[df_mc.Dose_num.eq(num) & df_mc.Dose_den.eq(den)]
        ages = [a for a in sorted(pair.YearOfBirth.unique(), key=age_sort_key) if a != 0]
        if MONTE_CARLO_MODE and not MC_INCLUDE_AGGREGATES:
            ages = [a for a in ages if not is_special_aggregate_yob(a) and a != -3]
        if not ages:
            dual_print(f"\nDose combination: {num} vs {den}")
            dual_print("  Interval unavailable: no comparison rows")
        for age in ages:
            age_rows = pair[pair.YearOfBirth.eq(age)]
            for signature, group in age_rows.groupby(signature_cols, dropna=False, sort=False):
                signature = signature if isinstance(signature, tuple) else (signature,)
                meta = dict(zip(signature_cols, signature))
                age_label = meta.get("population_label", year_of_birth_label(age))
                if age == -2 and any(meta.get(c, "") for c in counts):
                    age_label += f" (dose {num}: {meta.get(counts[0], '')}; dose {den}: {meta.get(counts[1], '')})"
                cap = meta.get("MCDoseCap")
                dual_print(f"\nDose combination: {_mc_dose_label(num, cap)} vs {_mc_dose_label(den, cap)} - {age_label}")
                dual_print("-" * 60)
                if all(pd.notna(meta.get(c)) for c in ("MCSourceYOBStart", "MCSourceYOBEnd")):
                    dual_print(f"  {_mc_population_label('Selected population', -2, meta)}")
                if pd.notna(cap):
                    dual_print(f"  Dose {int(cap)}+ includes all doses at or above {int(cap)}")
                original = group[group.Iteration.eq(0)]
                # Preserve the original closest-week convention, including a
                # one-year cap and deterministic earlier-date tie break.
                dates = original.loc[original.Date.dt.year <= target.year + 1, "Date"].dropna().sort_values()
                actual = dates.loc[(dates-target).abs().idxmin()] if len(dates) else pd.NaT
                dual_print(f"  Actual reporting date: {actual.date() if pd.notna(actual) else 'unavailable (no original week)'}")
                vals = {}
                reasons = {}
                fit_flags = {}
                residual_flags = {}
                residual_unavailable = {}
                for draw in roster:
                    iteration = group[group.Iteration.eq(draw)]
                    at_date = iteration[iteration.Date.eq(actual)] if pd.notna(actual) else iteration.iloc[:0]
                    if len(at_date) == 1:
                        fit_flags[draw] = bool(flagged(at_date)[0])
                        residual_flags[draw] = bool(at_date.iloc[0].get("residual_screen_flag", False))
                        residual_unavailable[draw] = bool(at_date.iloc[0].get("residual_screen_unavailable", True))
                    if draw not in observed:
                        reason = "missing_input_iteration"
                    elif iteration.empty:
                        reason = "different_population" if age_rows.Iteration.eq(draw).any() else "missing_comparison"
                    elif pd.isna(actual):
                        reason = "no_original_reporting_week"
                    elif at_date.empty:
                        reason = "missing_reporting_week"
                    elif len(at_date) != 1:
                        reason = "duplicate_reporting_week"
                    elif not np.isfinite(at_date.KCOR.iloc[0]):
                        status = at_date.iloc[0].get("normalization_status", "")
                        anchor = at_date.iloc[0].get("anchor_status", "")
                        reason = status if status and status != "ok" else anchor if anchor and anchor != "ok" else "undefined_KCOR"
                    else:
                        vals[draw] = float(at_date.KCOR.iloc[0])
                        reason = None
                    if reason is not None:
                        reasons[draw] = reason
                dual_print(f"  {'Iteration':>12} {'KCOR':>12}  Status")
                for draw in roster:
                    val = f"{vals[draw]:.4f}" if draw in vals else "unavailable"
                    status = reasons.get(draw, "fit_flagged (audit-only)" if fit_flags.get(draw) else "ok")
                    if draw in reasons and fit_flags.get(draw):
                        status += "; fit_flagged"
                    dual_print(f"  {str(draw):>12} {val:>12}  {status}")
                if 0 in vals:
                    point = vals[0]
                    qualification = " (fit-flagged; audit-only)" if fit_flags.get(0) else ""
                    dual_print(f"  Point estimate (iteration 0): {point:.4f}{qualification}")
                valid_draws = [vals[draw] for draw in draws if draw in vals]
                flagged_draws = [draw for draw in draws if draw in vals and fit_flags.get(draw)]
                dual_print(f"  Bootstrap draws: {len(valid_draws)} valid / {len(draws)} required (numerically complete, including flagged fits)")
                dual_print(f"  Numerically complete draws with fit flags: {len(flagged_draws)}; IDs {flagged_draws}")
                endpoint_flags = [draw for draw in draws if fit_flags.get(draw)]
                endpoint_missing = [draw for draw in draws if draw not in fit_flags]
                point_fit = "unavailable" if 0 not in fit_flags else "flagged" if fit_flags[0] else "clear"
                dual_print(f"  Original fit status: {point_fit}")
                dual_print(f"  Endpoint draws with fit flags (including unavailable numbers): {len(endpoint_flags)}; IDs {endpoint_flags}")
                dual_print(f"  Fit flags not assessed (no unique endpoint row): {len(endpoint_missing)}; IDs {endpoint_missing}")
                residual_flagged = [draw for draw in draws if residual_flags.get(draw, False)]
                residual_missing = [draw for draw in draws if residual_unavailable.get(draw, True)]
                point_residual = ("not assessed" if 0 not in residual_flags else
                    "flag" if residual_flags[0] else "unavailable" if residual_unavailable[0] else "clear")
                dual_print(f"  Original residual screen: {point_residual}" +
                           (" (also unavailable for some contributors)" if residual_flags.get(0) and residual_unavailable.get(0) else ""))
                dual_print(f"  Residual-screen flagged draws: {len(residual_flagged)}; IDs {residual_flagged}")
                dual_print(f"  Residual-screen unavailable draws: {len(residual_missing)}; IDs {residual_missing}")
                dual_print("  Gap-assumption interval screen: not assessed in batched MC summary")
                for reason in sorted({reasons[d] for d in draws if d in reasons}):
                    affected = [d for d in draws if reasons.get(d) == reason]
                    dual_print(f"  Unavailable draws ({reason}): {len(affected)}; IDs {affected}")
                if not plan_consistent or not draws or 0 not in vals or len(valid_draws) != len(draws):
                    dual_print("  Interval unavailable: original or required draws not fully supported at a common reporting date and population")
                    continue
                kcor_series = pd.Series(valid_draws)
                p2_5, p97_5 = kcor_series.quantile([0.025, 0.975])
                dual_print(f"  Bootstrap mean KCOR:   {kcor_series.mean():.4f}")
                dual_print(f"  Bootstrap median KCOR: {kcor_series.median():.4f}")
                dual_print(f"  Bootstrap Std Dev:     {kcor_series.std():.4f}")
                dual_print(f"  Min:         {kcor_series.min():.4f}")
                dual_print(f"  Max:         {kcor_series.max():.4f}")
                dual_print(f"  2.5th %ile:  {p2_5:.4f}")
                dual_print(f"  25th %ile:   {kcor_series.quantile(.25):.4f}")
                dual_print(f"  75th %ile:   {kcor_series.quantile(.75):.4f}")
                dual_print(f"  97.5th %ile: {p97_5:.4f}")
                qualification = " (fit flags; audit-only, not evidence of identification)" if fit_flags.get(0) or flagged_draws else ""
                dual_print(f"  Percentile 95% CI: [{p2_5:.4f}, {p97_5:.4f}]{qualification}")
                dual_print(f"  Basic bootstrap 95% CI: [{2*point-p97_5:.4f}, {2*point-p2_5:.4f}]{qualification}")
                dual_print(f"  Point percentile in bootstrap draws: {(kcor_series <= point).mean():.4f}")
    dual_print("\n" + "="*80)


def _configure_cli_mode(title):
    """Resolve named analyses while retaining ordinary custom report titles."""
    global NEGATIVE_CONTROL_MODE
    named = {
        "primary analysis": "primary",
        "sensitivity analysis": "sensitivity",
        "negative control test": "negative",
    }
    requested = named.get(title.strip().casefold())

    def explicit_flag(name):
        value = os.environ.get(name, "").strip().lower()
        if not value:
            return None
        if value in ("1", "true", "yes"):
            return True
        if value in ("0", "false", "no"):
            return False
        raise SystemExit(f"{name} must be 0 or 1")

    sensitivity = explicit_flag("SENSITIVITY_ANALYSIS")
    negative = explicit_flag("NEGATIVE_CONTROL_MODE")
    if requested is not None:
        for name, configured, enabled in (
            ("SENSITIVITY_ANALYSIS", sensitivity, requested == "sensitivity"),
            ("NEGATIVE_CONTROL_MODE", negative, requested == "negative"),
        ):
            if configured is not None and configured != enabled:
                raise SystemExit(f"{title} conflicts with {name}={os.environ[name]}")
        sensitivity = requested == "sensitivity"
        negative = requested == "negative"
    if (sensitivity and negative) or (MONTE_CARLO_MODE and (sensitivity or negative)):
        raise SystemExit("Sensitivity, negative control and dedicated Monte Carlo are separate analysis modes")
    os.environ["SENSITIVITY_ANALYSIS"] = "1" if sensitivity else "0"
    NEGATIVE_CONTROL_MODE = int(bool(negative))
    return "Sensitivity Analysis" if sensitivity else "Negative Control Test" if negative else title


def main():
    if len(sys.argv) < 4 or len(sys.argv) > 5:
        print("Usage: python KCOR.py <input_file> <output_file> <mode> [log_filename]")
        print("  mode examples: Primary Analysis | Sensitivity Analysis | Negative Control Test")
        sys.exit(2)
    src = sys.argv[1]
    dst = sys.argv[2]
    mode = sys.argv[3]
    log_filename = sys.argv[4] if len(sys.argv) == 5 else "KCOR_summary.log"
    # Propagate mode to header via env for consistent printing
    os.environ["KCOR_MODE"] = _configure_cli_mode(mode)
    start_ts = time.perf_counter()
    process_workbook(src, dst, log_filename)
    elapsed_sec = max(0.0, float(time.perf_counter() - start_ts))
    elapsed_td = timedelta(seconds=elapsed_sec)
    completed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[KCOR] Completed at: {completed_at}")
    print(f"[KCOR] Elapsed time: {str(elapsed_td).split('.')[0]}")



# Opening-rate calibration and nonlinear survivor model.
def _survivor_module():
    import sys
    from pathlib import Path
    parent = str(Path(__file__).resolve().parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    import kcor_survivor
    return kcor_survivor


def _sampling_diagnostics(deaths, risk, times, diag):
    """Plug-in binomial residuals; screening only, not a calibrated fit test."""
    from scipy.stats import binom
    if deaths is None or risk is None or "fitted_weekly_hazard" not in diag:return
    mask=np.asarray(diag["fit_mask_theta"],bool)
    D=np.asarray(deaths,float);N=np.asarray(risk,float);t=np.asarray(times,float)
    if D.shape!=mask.shape or N.shape!=mask.shape:return
    D,N,t=D[mask],N[mask],t[mask]
    q=np.asarray(diag["fitted_weekly_hazard"],float)
    if q.shape!=D.shape:return
    valid=np.isfinite(D)&np.isfinite(N)&np.isfinite(q)&(N>0)&(D>=0)&(D<=N)&(D==np.floor(D))&(N==np.floor(N))&(q>=0)
    D,N,t,q=D[valid],N[valid],t[valid],q[valid]
    if not len(D):return
    p=-np.expm1(-q);mu=N*p;var=mu*(1-p)
    residual=np.divide(D-mu,np.sqrt(var),out=np.full(len(D),np.nan),where=var>0)
    prob=np.minimum(1.,2*np.minimum(binom.cdf(D,N,p),binom.sf(D-1,N,p)))
    cutoff=.05/len(D)
    rows=[dict(week=float(w),deaths=int(d),risk=int(n),expected=float(m),sd=float(np.sqrt(v)),pearson=float(z) if np.isfinite(z) else None,tail_probability=float(a),flag=bool(a<cutoff)) for w,d,n,m,v,z,a in zip(t,D,N,mu,var,residual,prob)]
    diag.update(sampling_weeks=rows,sampling_flag=bool(np.any(prob<cutoff)),sampling_min_tail=float(prob.min()),sampling_threshold=float(cutoff),sampling_n=len(rows),sampling_pearson_sum=float(np.nansum(residual**2)))

def _fit_early_calibrated_gamma(h_arr, t_rebased, quiet_mask, k_anchor_weeks,
                                gamma_per_week, theta0_init=1.0, deaths_arr=None, *,
                                marked_wave_mask=None):
    parent = str(Path(__file__).resolve().parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from kcor_early_fit import fit_proportional

    h = np.asarray(h_arr, dtype=float)
    t = np.asarray(t_rebased, dtype=float)
    quiet = np.asarray(quiet_mask, dtype=bool)
    deaths = np.asarray(deaths_arr, dtype=float) if deaths_arr is not None else None
    if deaths is not None:
        deaths = np.maximum(deaths, 0.) if deaths.shape == h.shape else None
    if not np.isfinite(gamma_per_week) or gamma_per_week <= 0.:
        return (np.nan, np.nan), dict(success=False, status="insufficient_data", message="bad_gamma",
            n_fit=0, n_obs=0, fit_mask_theta=np.zeros(t.shape, dtype=bool), theta0_raw=np.nan)
    config = get_theta_degenerate_fit_config()
    return fit_proportional(h, t, quiet, k_anchor_weeks, gamma_per_week, deaths,
                            int(config.get("min_quiet_deaths", 30)),
                            float(config.get("theta0_max", 500.)), marked_wave_mask)


def fit_theta0_gompertz(h_arr, t_rebased, quiet_mask, k_anchor_weeks,
                       gamma_per_week, theta0_init=1.0, deaths_arr=None, *,
                       joint_seed=False, iso_week=None, wave=None, alpha=None, risk_arr=None, history_complete=True):
    """Fit frailty with the baseline rate calibrated to opening survival."""
    from types import SimpleNamespace
    t = np.asarray(t_rebased)
    if not history_complete:
        return (np.nan, np.nan), dict(success=False, status="missing_week_history",
            message="Missing calendar week in fixed cohort history", n_fit=0, n_obs=0,
            fit_mask_theta=np.zeros(t.shape, dtype=bool), theta0_raw=np.nan)
    # Fit only the observed prefix when opening risk counts are supplied.
    # Pad the diagnostic fitting mask back to the original workbook shape.
    if risk_arr is not None:
        risk = np.asarray(risk_arr, dtype=float)
        if risk.shape == t.shape:
            empty = np.flatnonzero(risk <= 0.)
            if empty.size:
                stop = int(empty[0])
                if not stop:
                    return (np.nan, np.nan), dict(success=False, status="risk_set_exhausted",
                        message="No positive opening risk set", n_fit=0, n_obs=0,
                        fit_mask_theta=np.zeros(t.shape, dtype=bool), theta0_raw=np.nan)
                result, diag = fit_theta0_gompertz(np.asarray(h_arr)[:stop], t[:stop], np.asarray(quiet_mask)[:stop],
                    k_anchor_weeks, gamma_per_week, theta0_init,
                    None if deaths_arr is None else np.asarray(deaths_arr)[:stop], joint_seed=joint_seed,
                    iso_week=None if iso_week is None else np.asarray(iso_week)[:stop], wave=wave, alpha=alpha,
                    risk_arr=risk[:stop], history_complete=history_complete)
                mask = np.zeros(t.shape, dtype=bool)
                mask[:stop] = np.asarray(diag.get("fit_mask_theta", np.zeros(stop, dtype=bool)), dtype=bool)
                diag["fit_mask_theta"] = mask
                return result, diag
    if wave is None and iso_week is not None:
        cfg = get_covid_correction_config()
        if cfg and cfg["apply_correction"]:
            a = cfg["start_dt"].isocalendar()
            b = cfg["end_dt"].isocalendar()
            iso = np.asarray(iso_week)
            active = (iso >= a.year*100+a.week) & (iso <= b.year*100+b.week) & (t >= 0)
            if active.any():
                wave = (float(t[active][0]), float(t[active][-1]))
                alpha = cfg["apply_alpha"]
    if wave is not None and alpha is not None:
        model = SimpleNamespace(**globals())
        fit = _survivor_module().make_fitter(model, wave, float(alpha))
        result,diag=fit(h_arr, t_rebased, quiet_mask, k_anchor_weeks, gamma_per_week,
                   theta0_init, deaths_arr)
    else:
        result,diag=_fit_early_calibrated_gamma(h_arr, t_rebased, quiet_mask, k_anchor_weeks,
                                               gamma_per_week, theta0_init, deaths_arr)
    # Opening survival calibrates k analytically, without a solver bound on k.
    diag["k_hit_bound"] = False
    _sampling_diagnostics(deaths_arr,risk_arr,t,diag)
    return result,diag


def apply_nph_correction_post_inversion(*args, **kwargs):
    from types import SimpleNamespace
    model = SimpleNamespace(**globals())
    model.apply_nph_correction_post_inversion = _apply_nph_identity_or_fallback
    return _survivor_module().make_correction(model)(*args, **kwargs)


if __name__ == "__main__":
    main()
