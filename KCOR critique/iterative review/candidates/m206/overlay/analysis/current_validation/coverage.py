"""Evaluate the early-calibrated fitter with the ordinary within-cohort bootstrap."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t

TIME = np.arange(53, dtype=float)
WINDOWS = ((2, 26), (35, 52))
QUIET = ((TIME >= 2) & (TIME <= 26)) | (TIME >= 35)
RATES = np.array([.002, .001])
THETA = np.array([[4., .5], [4., .5]])
POPULATION = 1_000_000
SEED = 20261124
REPETITIONS = 100
DRAWS = 199


def initialize(edition):
    global model, config, guard, probabilities
    os.environ.update(DATASET="Czech", KCOR_NPH_MODE="off", MONTE_CARLO="0")
    sys.path.insert(0, str(Path(edition) / "code"))
    import KCOR as model
    config = model.get_gompertz_theta_fit_config()
    guard = model.get_theta_degenerate_fit_config()
    assert model.DYNAMIC_HVE_SKIP_WEEKS == 2
    assert model.KCOR_NORMALIZATION_WEEKS_EFFECTIVE == 5
    assert config["k_anchor_weeks"] == 4
    g = config["gamma_per_week"]
    baseline = RATES[:, None] * np.expm1(g * np.maximum(TIME - 1, 0)) / g
    probabilities = np.empty((2, 2, 54))
    for age, dose in np.ndindex(THETA.shape):
        theta = THETA[age, dose]
        survival = np.exp(-np.log1p(theta * baseline[age]) / theta)
        survival[:2] = np.exp(-RATES[age] * (TIME[:2] + 1))
        survival[2:] *= survival[1]
        probabilities[age, dose] = np.r_[-np.diff(np.r_[1., survival]), survival[-1]]
    np.testing.assert_allclose(probabilities.sum(axis=2), 1., atol=1e-12)


def sample(rep, draws):
    rng = np.random.default_rng([SEED, 0, rep])
    observed = rng.multinomial(POPULATION, (probabilities / 4).ravel()).reshape(2, 2, 54)
    group_sizes = observed.sum(axis=-1)
    sampled = np.empty((draws + 1, *observed.shape), dtype=observed.dtype)
    sampled[0] = observed
    for draw in sampled[1:]:
        for group in np.ndindex(group_sizes.shape):
            size = int(group_sizes[group])
            draw[group] = rng.multinomial(size, observed[group] / size) if size else observed[group]
    assert np.all(sampled.sum(axis=-1) == group_sizes)
    return sampled


def fit_batch(batch):
    from pooling import expected_deaths_weights

    dead = batch[..., :-1]
    alive = np.cumsum(batch[..., ::-1], axis=-1)[..., ::-1][..., :-1]
    mr = dead / (alive + model.EPS)
    hazards = model.hazard_from_mr(mr)
    hazards[..., :2] = 0.
    results = np.empty((len(batch), 2, 2, 7))
    weights = np.array([
        expected_deaths_weights(rates, exposure)
        for rates, exposure in zip(mr[..., :4].reshape(len(batch), 2, -1),
                                   alive[..., :4].sum(axis=(2, 3)), strict=True)
    ])
    for r, age, dose in np.ndindex(hazards.shape[:3]):
        hazard = hazards[r, age, dose]
        (k, theta), diag = model.fit_theta0_gompertz(
            hazard, TIME - 2, QUIET, config["k_anchor_weeks"], config["gamma_per_week"],
            deaths_arr=dead[r, age, dose], risk_arr=alive[r, age, dose],
        )
        applied = theta if diag["success"] and np.isfinite(theta) and theta >= 0 else 0.
        applied, _, _ = model._apply_theta_degenerate_guard(applied, guard)
        curve = model.invert_gamma_frailty(hazard.cumsum(), applied)
        results[r, age, dose] = (
            curve[-1] / curve[5], k, applied, not diag["success"],
            bool(diag.get("sampling_flag", False)), bool(diag.get("delta_negative_clamped", False)),
            diag.get("n_iter", 0),
        )
    ratios = results[:, :, 1, 0] / results[:, :, 0, 0]
    log_ratios = np.log(ratios)
    pooled = np.exp(np.sum(weights * log_ratios, axis=1))

    # The archived experiment used one age-weight vector for its entire MC batch.
    early = mr[..., :4]
    counts = np.where(early > model.EPS, early, np.nan)
    earlier_weights = np.nanmean(counts, axis=(0, 2, 3)) * alive[..., :4].sum(axis=(0, 2, 3))
    earlier_weights /= earlier_weights.sum()
    matched = np.exp(log_ratios @ earlier_weights)
    return pooled, matched, ratios, results


def one(rep):
    return rep, fit_batch(sample(rep, DRAWS))


def mean_ci(values):
    mean = values.mean()
    margin = t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return [float(mean), float(mean - margin), float(mean + margin)]


def metrics(values, truth):
    low, high = np.quantile(values[:, 1:], [.025, .975], axis=1)
    covered = (low <= truth) & (high >= truth)
    count = int(covered.sum())
    ci = binomtest(count, len(values)).proportion_ci()
    answer = dict(covered=count, datasets=len(values), coverage_ci=[ci.low, ci.high],
                  mean_point_ci=mean_ci(values[:, 0]),
                  mean_width_ci=mean_ci(high - low),
                  below_truth=int((high < truth).sum()), above_truth=int((low > truth).sum()))
    return answer, low, high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    edition, output = args.edition.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    initialize(edition)
    exact, _, exact_age, exact_fits = fit_batch(probabilities[None] * POPULATION / 4)
    print("Deterministic KCOR", exact.tolist(), "age ratios", exact_age.tolist(), flush=True)
    datasets = {}
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(edition,)) as pool:
        futures = [pool.submit(one, rep) for rep in range(REPETITIONS)]
        for n, future in enumerate(as_completed(futures), 1):
            rep, value = future.result()
            datasets[rep] = value
            if n % 10 == 0:
                print(f"Completed {n}/{REPETITIONS} datasets", flush=True)
    pooled, matched, ratios, fits = map(np.stack, zip(*(datasets[i] for i in range(REPETITIONS))))
    assert np.isfinite(pooled).all()
    current, low, high = metrics(pooled, 1.)
    archived_weights, _, _ = metrics(matched, 1.)
    recentered, _, _ = metrics(pooled, exact[0])
    report = dict(
        fitter_sha256=hashlib.sha256((edition / "code/KCOR.py").read_bytes()).hexdigest(),
        fit_profile_sha256=hashlib.sha256((edition / "code/kcor_early_fit.py").read_bytes()).hexdigest(),
        method=dict(rate_calibration="early_survival_per_candidate_theta",
                    bootstrap_layout="disjoint_fixed_age_dose_sizes", windows=WINDOWS,
                    dataset_size=POPULATION, seed=SEED, bootstrap_draws=DRAWS, target=1.),
        current=current, historical_pooling_weights=archived_weights, exact_count_point=float(exact[0]),
        exact_count_parameters=exact_fits[0, :, :, 1:3].tolist(),
        recentered_diagnostic=recentered, current_by_age=[metrics(ratios[..., j], 1.)[0] for j in range(2)],
        fit_failures=int(fits[..., 3].sum()), max_iterations_used=int(fits[..., 6].max()),
        original_datasets_with_residual_flag=int(fits[:, 0, ..., 4].any(axis=(1, 2)).sum()),
        bootstrap_histories_with_residual_flag=int(fits[:, 1:, ..., 4].any(axis=(2, 3)).sum()),
        mean_frailty_ci=[mean_ci(fits[:, 0, :, d, 2].mean(axis=1)) for d in (0,1)],
    )
    clear = ~fits[:, 0, ..., 4].any(axis=(1, 2))
    clear_coverage, _, _ = metrics(pooled[clear], 1.)
    report["coverage_with_clear_point_screen"] = {
        key: clear_coverage[key] for key in ("covered", "datasets", "coverage_ci")
    }
    np.savez_compressed(output / "draws.npz", pooled=pooled, historical_weights=matched,
                        age_ratios=ratios, fits=fits)
    pd.DataFrame(dict(dataset=np.arange(REPETITIONS), kcor=pooled[:, 0],
                      low=low, high=high, covers=(low <= 1) & (high >= 1))).to_csv(
        output / "replicates.csv", index=False,
    )
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
