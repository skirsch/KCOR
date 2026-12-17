"""Matched conditional intervals for the worked week-52 dose-2 versus dose-0 contrast."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import replay
import numpy as np
import pandas as pd


def initialize(weeks):
    global dates, endpoint, anchor
    replay.initialize(weeks)
    dates = pd.to_datetime([f"{w//100}-W{w%100:02d}-1" for w in weeks],
                           format="%G-W%V-%u").to_numpy()
    endpoint = int(np.flatnonzero(dates == np.datetime64("2022-06-13"))[0])
    anchor = replay.K.KCOR_NORMALIZATION_WEEKS_EFFECTIVE - replay.K.DYNAMIC_HVE_SKIP_WEEKS
    assert endpoint == 52 - replay.K.DYNAMIC_HVE_SKIP_WEEKS and anchor < replay.wave[0]


def normalized_growth(history, fit):
    model = replay.K
    risk, deaths = history[:, :endpoint + 1]
    time = replay.time[:endpoint + 1]
    cumulative = np.cumsum(model.hazard_from_mr(deaths / risk))
    theta = model._apply_theta_degenerate_guard(fit["theta"], model.get_theta_degenerate_fit_config())[0]
    observed = model.invert_gamma_frailty(cumulative, theta)
    corrected, diagnostic = model.apply_nph_correction_post_inversion(
        observed, time + model.DYNAMIC_HVE_SKIP_WEEKS, dates[:len(time)], theta,
        fit["alpha"], dates[int(replay.wave[0])], dates[int(replay.wave[1])],
        fit["k"], replay.config["gamma_per_week"], t_rebased=time, observed_cumhaz=cumulative)
    if not (np.isfinite(corrected).all() and corrected[anchor] > 0):
        raise ValueError(diagnostic)
    return corrected[endpoint] / corrected[anchor], diagnostic["correction_mode"]


def evaluate(task):
    draw, control, exposed, control_fits = task
    exposed_fits = replay.fit(exposed, tuple(f["alpha"] for f in control_fits))
    rows = []
    for control_fit, exposed_fit in zip(control_fits, exposed_fits, strict=True):
        denominator, mode0 = normalized_growth(control, control_fit)
        numerator, mode2 = normalized_growth(exposed, exposed_fit)
        rows.append(dict(draw=draw, alpha=control_fit["alpha"], kcor=numerator / denominator,
                         residual0=control_fit["residual_flag"], residual2=exposed_fit["residual_flag"],
                         status0=control_fit["status"], status2=exposed_fit["status"],
                         mode0=mode0, mode2=mode2))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-only", action="store_true")
    args = parser.parse_args()
    source = replay.CANDIDATE / "data/Czech/KCOR_CMR.xlsx"
    weeks, control, draws0 = replay.histories(source)
    weeks2, exposed, draws2 = replay.histories(source, dose=2, seed=replay.SEED + 1)
    np.testing.assert_array_equal(weeks, weeks2)
    initialize(weeks)
    point = pd.DataFrame(evaluate((-1, control, exposed, replay.fit(control, (1., 1.18, 1.4)))))
    archived = pd.read_csv(replay.HERE / "archived-week52-kcor.csv").set_index("alpha")
    for a in (1., 1.4):
        np.testing.assert_allclose(point.loc[point.alpha.eq(a), "kcor"], archived.at[a, "KCOR"], atol=1e-6, rtol=0.)
    print(point.to_string(index=False), flush=True)
    if args.point_only:
        return
    saved = pd.read_csv(replay.HERE / "parameter-bootstrap-draws.csv")
    saved = saved.sort_values(["draw", "alpha"])
    controls = [group.to_dict("records") for _, group in saved.groupby("draw", sort=True)]
    assert len(controls) == replay.N_DRAWS
    tasks = ((i, draws0[i], draws2[i], fits) for i, fits in enumerate(controls))
    with ProcessPoolExecutor(6, initializer=initialize, initargs=(weeks,)) as pool:
        rows = [row for batch in pool.map(evaluate, tasks, chunksize=6) for row in batch]
    frame = pd.DataFrame(rows)
    pairs = frame.pivot(index="draw", columns="alpha", values="kcor")
    assert pairs.shape == (replay.N_DRAWS, 2) and np.isfinite(pairs).all().all()
    point = point.set_index("alpha")
    summaries = []
    for name, value, samples in (
        ("1.00", point.at[1., "kcor"], pairs[1.]),
        ("1.18", point.at[1.18, "kcor"], pairs[1.18]),
        ("1.18 minus 1.00", point.at[1.18, "kcor"] - point.at[1., "kcor"], pairs[1.18] - pairs[1.])):
        low, high = np.quantile(samples, [.025, .975])
        summaries.append(dict(alpha=name, estimate=value, low95=low, high95=high, draws=len(samples)))
    summary = pd.DataFrame(summaries)
    frame.to_csv(replay.HERE / "contrast-bootstrap-draws.csv", index=False)
    summary.to_csv(replay.HERE / "contrast-bootstrap-summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(frame.groupby(["alpha", "status0", "status2", "mode0", "mode2"]).size(), flush=True)


if __name__ == "__main__":
    main()
