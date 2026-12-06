"""Gompertz rate calibration and quiet-window gamma-frailty fitting."""

import numpy as np
from scipy.optimize import minimize_scalar


def integrated_exposure(hazard, theta):
    """Invert a marginal cumulative hazard on the proportional gamma scale."""
    hazard, theta = np.broadcast_arrays(hazard, theta)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.divide(np.expm1(theta * hazard), theta,
                         out=hazard.copy(), where=theta > 0.)


def opening_calibration(hazard, time, eligible, weeks, slope):
    """Return the observed opening hazard and corresponding unit exposure."""
    anchor = eligible & (time < weeks)
    if not np.array_equal(time[anchor], np.arange(weeks)):
        return None
    observed = float(hazard[anchor].sum())
    exposure = float(np.expm1(slope * weeks) / slope)
    if not np.isfinite(observed) or observed <= 0. or not np.isfinite(exposure):
        return None
    return observed, exposure


def rate_for_theta(opening, theta):
    observed, exposure = opening
    return integrated_exposure(observed, theta) / exposure


def search_theta(loss, ceiling):
    """Probe the bounded domain and refine each detected local minimum."""
    grid = np.r_[0., np.geomspace(min(1e-6, ceiling * 1e-6), ceiling, 101)]
    cost = loss(grid)
    best = int(np.argmin(cost))
    value, theta = cost[best], grid[best]
    iterations = 0
    minima = list(np.flatnonzero((cost[1:-1] <= cost[:-2]) & (cost[1:-1] <= cost[2:]) &
                               ((cost[1:-1] < cost[:-2]) | (cost[1:-1] < cost[2:]))) + 1)
    if np.isfinite(value) and best in (0, len(grid) - 1):
        minima.append(best)
    for index in minima:
        refined = minimize_scalar(lambda x: loss(np.array([x]))[0], method="bounded",
                                  bounds=(grid[max(0, index-1)], grid[min(len(grid)-1, index+1)]),
                                  options={"xatol": 1e-9})
        iterations += refined.nfev
        if refined.success and refined.fun < value:
            value, theta = refined.fun, refined.x
    return float(theta), bool(np.isfinite(value)), len(grid) + iterations


def fit_proportional(hazard, time, quiet, weeks, slope, deaths, minimum, ceiling, marked=None):
    valid = np.isfinite(hazard) & np.isfinite(time) & (time >= 0.)
    eligible = valid if marked is None else valid & ~marked
    anchor = eligible & (time < weeks)
    fit = eligible & quiet & ~anchor
    mask = anchor | fit
    positions = np.flatnonzero(mask)
    observed = hazard[fit]
    times = time[fit]
    n_fit = len(observed)
    quiet_deaths = float(np.sum(deaths[fit])) if deaths is not None else np.nan
    diag = dict(success=False, n_obs=n_fit, n_fit=n_fit, fit_mask_theta=fit,
                n_quiet_bins=n_fit, total_quiet_deaths=quiet_deaths, min_quiet_deaths=minimum,
                quiet_window_start=float(times[0]) if n_fit else np.nan,
                quiet_window_end=float(times[-1]) if n_fit else np.nan,
                theta0_raw=np.nan, k_hat=np.nan, status="insufficient_data",
                gap_first_pass=None, gap_seed_status="unavailable_seed")
    opening = opening_calibration(hazard, time, eligible, weeks, slope)
    if opening is None:
        diag.update(status="early_calibration_unavailable", message="Complete positive opening calibration required")
        return (np.nan, np.nan), diag
    zero_rate = float(rate_for_theta(opening, 0.))
    if n_fit < 3:
        diag.update(k_hat=zero_rate, message="n_fit<3")
        return (zero_rate, np.nan), diag
    if np.isfinite(quiet_deaths) and quiet_deaths < minimum:
        diag.update(success=True, status="insufficient_deaths", insufficient_deaths=True,
                    k_hat=zero_rate, theta0_raw=0., message=f"Quiet-window deaths below {minimum}")
        return (zero_rate, 0.), diag

    # Opening weeks supply geometry and are reserved from the frailty residuals.
    # A gap ends at entry to the first modeled week after the gap.
    separated = (np.diff(positions) > 1) | (np.diff(time[positions]) > 1.)
    entries = positions[1:][separated]
    segments = np.searchsorted(entries, np.flatnonzero(fit), side="right")
    cumulative = np.r_[0., np.cumsum(np.where(valid, np.maximum(hazard, 0.), 0.))]
    unit_entry = np.expm1(slope * time[entries]) / slope
    unit_start = np.expm1(slope * times) / slope
    unit_week = np.exp(slope * times) * np.expm1(slope) / slope

    def predictions(theta):
        k = rate_for_theta(opening, theta)[:, None]
        theta = theta[:, None]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            raw = integrated_exposure(cumulative[entries], theta) - k * unit_entry
            offsets = np.maximum.accumulate(np.column_stack((np.zeros(len(k)), raw)), axis=1)
            start = k * unit_start + offsets[:, segments]
            inc = k * unit_week / (1. + theta * start)
            pred = np.divide(np.log1p(theta * inc), theta, out=inc.copy(), where=theta > 0.)
        return pred, raw, offsets, start

    def score(theta, count=n_fit):
        pred, _, _, _ = predictions(theta)
        with np.errstate(over="ignore", invalid="ignore"):
            cost = np.sum((pred[:, :count] - observed[:count])**2, axis=1)
        return np.where(np.isfinite(cost) & np.isfinite(rate_for_theta(opening, theta)), cost, np.inf)

    theta, success, evaluations = search_theta(score, ceiling)
    if not success:
        diag.update(status="early_calibration_failed", message="No finite frailty objective")
        return (np.nan, np.nan), diag

    k = float(rate_for_theta(opening, theta))
    pred, raw, offsets, start = (x[0] for x in predictions(np.array([theta])))
    raw_increment = raw - offsets[:-1]
    applied = np.diff(offsets)
    has_deficit = bool(np.any(raw_increment <= 0.))
    bound = theta >= ceiling * .999
    weak = n_fit < 6 or (start[-1] - start[0]) < 1e-4
    status = "theta_upper_bound" if bound else ("weak_identifiability" if weak else "ok")
    error = observed - pred
    diag.update(success=True, status=status, message=status, k_hat=k, theta0_raw=theta,
                fitted_weekly_hazard=pred, rmse_hazard=float(np.sqrt(np.mean(error**2))),
                fit_residual_max=float(np.max(np.abs(error))),
                relRMSE_hazard_fit=float(np.sqrt(np.mean((error / (observed + 1e-12))**2))),
                theta_hit_bound=bound, identifiability_flag=weak, bad_fit=False,
                insufficient_signal=False, delta_negative=has_deficit,
                delta_negative_clamped=has_deficit, delta_raw_values=raw_increment.tolist(),
                delta_applied_values=applied.tolist(), n_iter=0, profile_evaluations=evaluations)

    # Keep the signed diagnostic out of the fit. Estimate its seed from the
    # contiguous pre-gap residuals, then evaluate raw changes at re-entry.
    seed_count = int(np.sum(segments == 0))
    diag["n_quiet_bins_prewave"] = seed_count
    if not len(entries):
        diag.update(gap_first_pass=[], gap_seed_status="ok", theta0_init=theta)
    elif seed_count >= 3:
        seed, seed_ok, _ = search_theta(lambda candidates: score(candidates, seed_count), ceiling)
        seed_bound = seed >= ceiling * .999
        seed_ok = seed_ok and not seed_bound
        _, seed_raw, _, _ = predictions(np.array([seed]))
        signed = np.diff(seed_raw[0], prepend=0.)
        prior = positions[:-1][separated]
        gaps = [(float(time[right]), float(value) if seed_ok else np.nan)
                for left, right, value in zip(prior, entries, signed, strict=True)
                if marked is None or not np.any(marked[left+1:right])]
        diag.update(gap_first_pass=gaps, gap_seed_status="ok" if seed_ok else "bounded_seed",
                    theta0_init=seed, seed_theta_hit_bound=seed_bound, seed_baseline_hit_bound=False)
    return (k, theta), diag
