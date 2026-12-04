"""Reproduce the first-order exposure screen and its comparison with the Czech refits."""
import json

import replay
import numpy as np
import pandas as pd


def main():
    folder = replay.HERE
    weeks, observed, _ = replay.histories(replay.CANDIDATE / "data/Czech/KCOR_CMR.xlsx")
    replay.initialize(weeks)
    risk, deaths = observed
    fits = pd.read_csv(folder / "fit-parameters.csv").set_index("alpha")
    k, theta = fits.loc[1.0, ["k", "theta"]]
    step_alpha = 0.18
    quiet = replay.quiet
    gamma = replay.config["gamma_per_week"]
    increment = k * np.exp(gamma * replay.time) * np.expm1(gamma) / gamma
    cumulative = np.r_[0, np.cumsum(replay.K.hazard_from_mr(deaths / risk))]
    start, last = map(int, replay.wave)
    stop = last + 1
    start_exposure = np.expm1(theta * cumulative[start]) / theta
    path = start_exposure + np.r_[0, np.cumsum(increment[start:stop])]
    no_wave_hazard = np.diff(np.log1p(theta * path)) / theta
    assert np.all(np.diff(cumulative)[start:stop] >= no_wave_hazard)
    wave_exposure = np.expm1(theta * cumulative[stop]) / theta - path[-1]
    wave = np.where(replay.time[quiet] >= stop, wave_exposure, 0.)

    saved = pd.read_csv(folder / "quiet-week-fitted-deaths.csv")
    assert np.array_equal(saved["opening_risk"], risk[quiet])
    assert np.array_equal(saved["week"].str.replace("-", "").astype(int), weeks[quiet])
    fitted = -np.log1p(-saved["fitted_deaths_alpha_1.00"].to_numpy() / risk[quiet])
    # Invert the proportional gamma interval identity to obtain opening C,
    # including every fitted gap offset. Add half the week's exposure increment.
    opening = increment[quiet] / np.expm1(theta * fitted) - 1 / theta
    assert abs(opening[0]) < 1e-9
    mid = opening + increment[quiet] / 2
    weights = fitted**2
    def mean(x):
        return float(np.average(x, weights=weights))
    mean_w, mean_c = mean(wave), mean(mid)
    sd_w = np.sqrt(mean((wave - mean_w)**2))
    sd_c = np.sqrt(mean((mid - mean_c)**2))
    ratio = sd_w / sd_c
    local = pd.DataFrame(replay.fit(observed, (0.999, 1.001))).set_index("alpha")
    draws = pd.read_csv(folder / "parameter-bootstrap-draws.csv")
    summary = dict(quiet_weeks=int(quiet.sum()), delta_alpha=step_alpha,
                   mean_w=mean_w, mean_c=mean_c, sd_w=sd_w, sd_c=sd_c,
                   sd_ratio=ratio, max_theta_c=theta * max(mid))
    for name in ("theta", "k"):
        screen = ratio if name == "theta" else theta*(mean_w + mean_c*ratio)
        pair = draws.pivot(index="draw", columns="alpha", values=name)
        changes = 100*(pair[1.18] / pair[1.0] - 1)
        summary[name] = dict(first_order_screen_percent=100*step_alpha*screen,
                             full_refit_change_percent=100*(fits.at[1.18,name]/fits.at[1.0,name]-1),
                             paired_95_percent_interval=np.quantile(changes, [.025,.975]).tolist(),
                             local_log_slope=(np.log(local.at[1.001,name])-np.log(local.at[0.999,name]))/.002)
    text = json.dumps(summary, indent=2)
    (folder / "parameter-screen.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
