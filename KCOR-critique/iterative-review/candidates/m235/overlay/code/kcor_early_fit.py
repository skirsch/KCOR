"""Gompertz rate calibration and quiet-window gamma-frailty fitting."""

import numpy as np
from scipy.optimize import brentq, minimize_scalar


NEAR_TIE_RELATIVE_LOSS = 0.01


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
    rate = integrated_exposure(observed, theta) / exposure
    if np.isfinite(rate).all():
        return rate
    with np.errstate(over="ignore", invalid="ignore"):
        return np.where(np.isfinite(rate), rate, np.exp(log_rate_for_theta(opening, theta)))


def log_rate_for_theta(opening, theta):
    observed, exposure = opening
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        product = theta * observed
        return np.where(theta > 0,
                        product + np.log(-np.expm1(-product)) - np.log(theta) - np.log(exposure),
                        np.log(observed / exposure))


def search_theta(loss, ceiling, switches=(), *, diagnostic=None):
    """Compare sampled, boundary and locally refined profile candidates."""
    grid = np.unique(np.r_[0., np.geomspace(min(1e-6, ceiling * 1e-6), ceiling, 101), switches])
    cost = loss(grid)
    if diagnostic is not None:
        diagnostic["profile_ceiling_evaluated"] = bool(np.isfinite(cost[-1]))
    best = int(np.argmin(cost))
    value, theta = cost[best], grid[best]
    iterations = 0
    minima = list(np.flatnonzero((cost[1:-1] <= cost[:-2]) & (cost[1:-1] <= cost[2:]) &
                               ((cost[1:-1] < cost[:-2]) | (cost[1:-1] < cost[2:]))) + 1)
    for endpoint, neighbor in ((0, 1), (-1, -2)):
        if np.isfinite(cost[endpoint]) and cost[endpoint] < cost[neighbor]:
            minima.append(endpoint % len(grid))
    inspect_ties = diagnostic is not None and len(switches) > 0
    candidates = [(cost[i], grid[i]) for i in minima] if inspect_ties else []
    if inspect_ties:
        candidates.extend((cost[i], grid[i]) for i in np.searchsorted(grid, switches))
    intervals = {(grid[max(0, index-1)], grid[min(len(grid)-1, index+1)]) for index in minima}
    for switch in switches:
        index = np.searchsorted(grid, switch)
        intervals.update(((grid[index-1], switch), (switch, grid[index+1])))
    for left, right in sorted(intervals):
        subintervals = [left, *(switch for switch in switches if left < switch < right), right]
        for lower, upper in zip(subintervals, subintervals[1:]):
            refined = minimize_scalar(lambda x: loss(np.array([x]))[0], method="bounded",
                                  bounds=(lower, upper),
                                  options={"xatol": 1e-9})
            iterations += refined.nfev
            if refined.success:
                if inspect_ties:
                    candidates.append((refined.fun, refined.x))
                if refined.fun < value:
                    value, theta = refined.fun, refined.x

    if inspect_ties and np.isfinite(value):
        region = np.searchsorted(switches, theta, side="right")
        for other_loss, other_theta in sorted(candidates):
            if not np.isfinite(other_loss) or other_loss > value * (1 + NEAR_TIE_RELATIVE_LOSS):
                break
            if np.searchsorted(switches, other_theta, side="right") == region:
                continue
            # A bounded refinement can land at an edge on a slope. Check that
            # the candidate is a local minimum in the full loss profile.
            step = 0.001 * max(1., other_theta)
            if abs(other_theta - theta) <= step:
                continue
            neighbors = np.clip(other_theta + np.array([-step, step]), 0., ceiling)
            nearby = loss(neighbors[neighbors != other_theta])
            if nearby.size and np.all(other_loss <= nearby) and np.any(other_loss < nearby):
                diagnostic.update(near_tied_theta=float(other_theta),
                                  near_tied_relative_loss=float((other_loss - value) / value if value else 0.))
                break
    return float(theta), bool(np.isfinite(value)), len(grid) + iterations


def gap_offset_switches(opening, entry_hazards, entry_exposures, ceiling):
    """Find crossings between the candidate cumulative gap offsets.

    Divide an offset difference by the positive inverted opening hazard.
    The resulting hazard increment ratio is nondecreasing in theta, since
    re-entry hazards follow the opening interval. Comparing to zero is
    also monotone because its numerator contains the opening interval.
    """
    h0, f0 = opening
    hazards = np.r_[0., entry_hazards]
    exposures = np.r_[0., entry_exposures]
    roots = set()
    for j in range(1, len(hazards)):
        for i in range(j):
            dh = hazards[j] - hazards[i]
            df = exposures[j] - exposures[i]
            if dh <= 0 or df <= 0:
                continue
            target = np.log(df / f0)

            def difference(theta):
                if theta == 0.:
                    return np.log(dh / h0) - target
                return (theta * (hazards[j] - h0)
                        + np.log(-np.expm1(-theta * dh))
                        - np.log(-np.expm1(-theta * h0)) - target)

            if difference(0.) < 0. < difference(ceiling):
                root = brentq(difference, 0., ceiling, xtol=1e-10)
                if 0. < root < ceiling:
                    roots.add(root)
    return sorted(roots)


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
            denominator = 1. + theta * start
            inc = k * unit_week / denominator
            pred = np.divide(np.log1p(theta * inc), theta, out=inc.copy(), where=theta > 0.)
            extreme = (theta[:, 0] > 0) & (np.any(~np.isfinite(denominator) | ~np.isfinite(pred), axis=1)
                                           | ~np.isfinite(k[:, 0]))
            if extreme.any():
                th = theta[extreme]
                log_rate = log_rate_for_theta(opening, th)
                log_theta_rate = np.log(th) + log_rate
                # Work in theta-scaled exposures. Divide the gap offset by k
                # in log space before subtraction, retaining its positive part.
                z = th * cumulative[entries]
                log_scaled_exposure = z + np.log(-np.expm1(-z))
                log_unit_entry = np.log(unit_entry)
                log_ratio = log_theta_rate + log_unit_entry - log_scaled_exposure
                log_offset = np.where(log_ratio < 0.,
                                      log_scaled_exposure + np.log(-np.expm1(log_ratio)), -np.inf)
                log_offsets = np.maximum.accumulate(np.column_stack((np.full(len(th), -np.inf), log_offset)), axis=1)
                log_start = np.logaddexp(log_theta_rate + np.log(unit_start), log_offsets[:, segments])
                log_inc = log_theta_rate + np.log(unit_week) - np.logaddexp(0., log_start)
                pred[extreme] = np.logaddexp(0., log_inc) / th
        return pred, raw, offsets, start

    def score(theta, count=n_fit):
        pred, _, _, _ = predictions(theta)
        with np.errstate(over="ignore", invalid="ignore"):
            cost = np.sum((pred[:, :count] - observed[:count])**2, axis=1)
        return np.where(np.isfinite(cost), cost, np.inf)

    switches = gap_offset_switches(opening, cumulative[entries], unit_entry, ceiling)
    theta, success, evaluations = search_theta(score, ceiling, switches, diagnostic=diag)
    if not success:
        diag.update(status="early_calibration_failed", message="No finite frailty objective")
        return (np.nan, np.nan), diag

    k = float(rate_for_theta(opening, theta))
    if not np.isfinite(k):
        diag.update(status="incomplete_profile", message="Selected opening rate is outside numeric range")
        return (np.nan, np.nan), diag
    pred, raw, offsets, start = (x[0] for x in predictions(np.array([theta])))
    raw_increment = raw - offsets[:-1]
    applied = np.diff(offsets)
    has_deficit = bool(np.any(raw_increment <= 0.))
    bound = theta >= ceiling * .999
    weak = n_fit < 6 or (start[-1] - start[0]) < 1e-4
    unresolved = not diag["profile_ceiling_evaluated"]
    status = ("incomplete_profile" if unresolved else
              "theta_upper_bound" if bound else "weak_identifiability" if weak else "ok")
    error = observed - pred
    diag.update(success=True, status=status, message=status, k_hat=k, theta0_raw=theta,
                fitted_weekly_hazard=pred, rmse_hazard=float(np.sqrt(np.mean(error**2))),
                fit_residual_max=float(np.max(np.abs(error))),
                relRMSE_hazard_fit=float(np.sqrt(np.mean((error / (observed + 1e-12))**2))),
                theta_hit_bound=bound, identifiability_flag=weak, bad_fit=False,
                insufficient_signal=False, delta_negative=has_deficit,
                delta_negative_clamped=has_deficit, delta_raw_values=raw_increment.tolist(),
                delta_applied_values=applied.tolist(), n_iter=0, profile_evaluations=evaluations)
    if "near_tied_theta" in diag:
        diag["message"] += (f" | near_tied_gap_fit: alternative theta={diag['near_tied_theta']:.6g}; "
                            f"relative loss increase={diag['near_tied_relative_loss']:.2%}")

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
