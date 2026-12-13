"""Regenerate Figure 1 from the prespecified weekly S6 cohort comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/s6/skip_sensitivity"))
import skip_sensitivity as s6

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


BAND = 1955
DOSES = (0, 2)


def history_curve(counts):
    risk, dead = counts
    weekly = s6.K.hazard_from_mr(dead / risk)
    effective = np.where(s6.T >= s6.K.DYNAMIC_HVE_SKIP_WEEKS, weekly, 0.0)
    (k, theta), fit = s6.K.fit_theta0_gompertz(
        effective, s6.T - s6.K.DYNAMIC_HVE_SKIP_WEEKS, s6.QUIET,
        s6.CFG["k_anchor_weeks"], s6.CFG["gamma_per_week"],
        deaths_arr=dead, risk_arr=risk,
    )
    if not fit.get("success") or not np.isfinite(theta) or theta < 0:
        theta = 0.0
    theta, _, _ = s6.K._apply_theta_degenerate_guard(
        theta, s6.K.get_theta_degenerate_fit_config(),
    )
    observed = np.cumsum(effective)
    adjusted = s6.K.invert_gamma_frailty(observed, theta)
    return observed, adjusted, {
        "k": float(k), "theta": float(theta), "status": fit["status"],
        "residual_flag": bool(fit.get("sampling_flag", False)),
    }


def evaluate(counts):
    zero, two = map(history_curve, counts)
    anchor = s6.K.KCOR_NORMALIZATION_WEEKS_EFFECTIVE
    assert zero[1][anchor] > 0 and two[1][anchor] > 0
    growth0 = zero[1][anchor:] / zero[1][anchor]
    growth2 = two[1][anchor:] / two[1][anchor]
    return zero, two, growth2 / growth0


def replay_draw(counts):
    zero, two, curve = evaluate(counts)
    return (curve, zero[2]["residual_flag"], two[2]["residual_flag"],
            zero[2]["status"], two[2]["status"])


def render(curves, anchor_date, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(9.0, 5.8), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    observed = fig.add_subplot(grid[0, 0])
    adjusted = fig.add_subplot(grid[0, 1], sharey=observed)
    ratio = fig.add_subplot(grid[1, :])
    colors = ("#0072B2", "#D55E00")
    for ax, prefix, title in (
        (observed, "observed", "A  Observed cumulative hazards"),
        (adjusted, "adjusted", "B  After frailty adjustment"),
    ):
        for dose, color in zip(DOSES, colors, strict=True):
            ax.plot(curves.date, curves[f"{prefix}_d{dose}"], color=color,
                    lw=2.1, label=f"Dose {dose}")
        ax.set_title(title, loc="left", weight="bold")
        ax.yaxis.set_major_locator(MaxNLocator(5))
    top = curves[["observed_d0", "observed_d2", "adjusted_d0", "adjusted_d2"]].to_numpy().max()
    observed.set_ylim(0, top * 1.06)
    observed.set_ylabel("Cumulative hazard")
    observed.legend(loc="upper left", frameon=False)
    adjusted.tick_params(labelleft=False)
    ratio.axhline(1, color="#666666", lw=1.1, ls="--")
    ratio.fill_between(curves.date, curves.low95, curves.high95, color="#779CC5",
                       alpha=0.36, linewidth=0, label="Pointwise 95% interval")
    ratio.plot(curves.date, curves.kcor, color="#173C63", lw=2.05)
    ratio.scatter([anchor_date], [1], color="#173C63", s=21, zorder=4)
    ratio.set_ylabel("KCOR")
    ratio.set_title("C  Anchored KCOR (dose 2 vs dose 0)", loc="left", weight="bold")
    ratio.legend(loc="upper left", frameon=False)
    ratio.set_xlabel("Week beginning")
    for ax in (observed, adjusted, ratio):
        ax.set_xlim(curves.date.iloc[0], curves.date.iloc[-1])
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=0.23, lw=0.7)
        ax.set_axisbelow(True)
    fig.savefig(output, dpi=250, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT /
                        "documentation/preprint/figures/fig_kcor_weekly_intuition.png")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    weeks, observations, samples, source = s6.load(ROOT, s6.DRAWS)
    s6.initialize(ROOT, weeks)
    idx = s6.BANDS.index(BAND)
    skip = s6.K.DYNAMIC_HVE_SKIP_WEEKS
    anchor = s6.K.KCOR_NORMALIZATION_WEEKS_EFFECTIVE
    assert (skip, weeks[anchor], weeks[-1]) == (2, 202129, 202416)
    zero, two, point = evaluate(observations[idx])
    with ProcessPoolExecutor(args.workers, initializer=s6.initialize,
                             initargs=(ROOT, weeks)) as workers:
        results = list(workers.map(replay_draw, samples[idx], chunksize=12))
    draws = np.stack([row[0] for row in results])
    assert draws.shape == (999, len(point)) and np.isfinite(draws).all()
    np.testing.assert_array_equal(point[0], 1.0)
    np.testing.assert_array_equal(draws[:, 0], np.ones(s6.DRAWS))
    diagnostics = pd.DataFrame([row[1:] for row in results],
                               columns=["residual0", "residual2", "status0", "status2"])
    diagnostics.index.name = "draw"
    archive = pd.read_csv(ROOT / "analysis/early_calibrated_replays/s6/s6-all-window-draws.csv")
    archived = archive.loc[archive.birth_band.eq(BAND)].sort_values("draw")
    np.testing.assert_array_equal(archived.draw, diagnostics.index)
    np.testing.assert_allclose(draws[:, -1], archived.kcor, rtol=1e-8, atol=1e-10)
    for field in diagnostics:
        np.testing.assert_array_equal(diagnostics[field], archived[field])
    expected = pd.read_csv(ROOT / "analysis/s6/skip_sensitivity/skip-summary.csv")
    expected = expected.loc[expected.birth_band.eq(BAND) & expected.skip.eq(skip)].iloc[0]
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    np.testing.assert_allclose([point[-1], low[-1], high[-1]],
                               expected[["kcor", "low95", "high95"]].astype(float),
                               rtol=1e-8, atol=1e-10)

    dates = pd.to_datetime([date.fromisocalendar(int(w // 100), int(w % 100), 1) for w in weeks])
    curves = pd.DataFrame({"date": dates, "week": weeks,
                           "observed_d0": zero[0], "observed_d2": two[0],
                           "adjusted_d0": zero[1], "adjusted_d2": two[1]})
    curves.loc[anchor:, ["kcor", "low95", "high95"]] = np.column_stack([point, low, high])
    here = Path(__file__).resolve().parent
    curves.iloc[skip:].to_csv(here / "trajectory.csv", index=False)
    diagnostics.to_csv(here / "draw-diagnostics.csv")
    np.savez_compressed(here / "kcor-draws.npz", dates=dates[anchor:].to_numpy(), draws=draws)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render(curves.iloc[skip:], dates[anchor], args.output)

    with source.open("rb") as file:
        workbook_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    gap_status_path = here.parent / "early_calibrated_replays/s6/s6-gap-status.json"
    gap_status = json.loads(gap_status_path.read_text(encoding="utf-8"))
    summary = {
        "enrollment": "2021-W24", "birth_years": [1955, 1964], "age_in_2024": "60-69",
        "dose_pair": [2, 0], "skip_weeks": int(skip), "reference_week": "2021-W29",
        "endpoint_week": "2024-W16", "optional_wave_mode": "off", "draws": int(s6.DRAWS),
        "seed": s6.SEED, "endpoint_kcor": float(point[-1]),
        "endpoint_ci95": [float(low[-1]), float(high[-1])],
        "point_fit_by_dose": {"0": zero[2], "2": two[2]},
        "draws_with_residual_flag": int(diagnostics[["residual0", "residual2"]].any(axis=1).sum()),
        "signed_gap_status": {str(dose): gap_status[str(("2021_24", BAND, dose))] for dose in (0, 2)},
        "workbook_sha256": workbook_sha256,
        "verified_against": "S6 archived point, 999 endpoint draws and draw diagnostics",
    }
    (here / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()



