"""Plot observed weekly hazards after m201 frailty normalization for Czech dose 0."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.update(DATASET="Czech", KCOR_NPH_MODE="identified_only")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
CANDIDATE = Path(os.environ.get("KCOR_REVIEW_EDITION", Path.cwd())).resolve()
BOOK = CANDIDATE / "data/Czech/KCOR_CMR.xlsx"
BIRTH_BANDS = (1950, 1955)
SHEETS = ("2022_47", "2021_24")
END = "2024-14"
DRAWS = 999
SEED = 20261202


def analyze(sheet):
    os.chdir(CANDIDATE)
    sys.path.insert(0, str(CANDIDATE / "code"))
    import KCOR
    assert not KCOR.get_covid_correction_config()["apply_correction"]
    raw = pd.read_excel(BOOK, sheet_name=sheet, usecols=["YearOfBirth", "Dose", "ISOweekDied", "Alive", "Dead"])
    enroll = sheet.replace("_", "-")
    eligible = raw.loc[raw.YearOfBirth.isin(BIRTH_BANDS) & raw.Dose.eq(0) & raw.ISOweekDied.between(enroll, END)]
    strata = eligible.groupby(["YearOfBirth", "ISOweekDied"])[["Alive", "Dead"]].sum()
    weeks = strata.loc[BIRTH_BANDS[0]].index
    dates = pd.DatetimeIndex([pd.Timestamp.fromisocalendar(int(label[:4]), int(label[-2:]), 1) for label in weeks])
    assert weeks[0] == enroll and weeks[-1] == END
    assert np.all(np.diff(dates.to_numpy("datetime64[D]")) == np.timedelta64(7, "D"))
    observed = np.zeros((2, len(weeks)), dtype=np.int64)
    samples = np.zeros((DRAWS, 2, len(weeks)), dtype=np.int64)
    rng = np.random.default_rng([SEED, int(sheet.replace("_", ""))])
    for band in BIRTH_BANDS:
        block = strata.loc[band]
        np.testing.assert_array_equal(block.index, weeks)
        at_risk, deaths = block.to_numpy().T
        np.testing.assert_array_equal(at_risk[:-1] - deaths[:-1], at_risk[1:])
        cells = np.r_[deaths, at_risk[-1] - deaths[-1]]
        assert (cells >= 0).all() and cells.sum() == at_risk[0]
        draw = rng.multinomial(at_risk[0], cells / at_risk[0], size=DRAWS)
        observed += [at_risk, deaths]
        samples[:, 0] += np.cumsum(draw[:, ::-1], axis=1)[:, ::-1][:, :-1]
        samples[:, 1] += draw[:, :-1]

    t = np.arange(len(weeks), dtype=float)
    skip = KCOR.DYNAMIC_HVE_SKIP_WEEKS
    rebased = t - skip
    years = rebased / 52
    iso = weeks.str.replace("-", "", regex=False).astype(int).to_numpy()
    quiet, _, _ = KCOR._build_theta_quiet_mask(iso, t)
    quiet &= rebased >= 0
    assert quiet.sum() == (26 if sheet == "2022_47" else 41)
    cfg = KCOR.get_gompertz_theta_fit_config()
    guard = KCOR.get_theta_degenerate_fit_config()
    early = (rebased >= 0) & (rebased < cfg["k_anchor_weeks"])
    gamma = cfg["gamma_per_week"]
    assert np.isclose(gamma * 52, 0.085)
    fit_year = years[quiet]
    design = np.column_stack([np.ones(len(fit_year)), fit_year])
    projection = np.linalg.pinv(design)

    def estimate(counts):
        risk, deaths = counts
        h = np.where(rebased >= 0, KCOR.hazard_from_mr(deaths / risk), 0.)
        (k, theta), diagnostics = KCOR.fit_theta0_gompertz(
            h, rebased, quiet, cfg["k_anchor_weeks"], gamma,
            deaths_arr=deaths, risk_arr=risk, iso_week=iso,
        )
        assert diagnostics["success"], diagnostics["status"]
        theta = KCOR._apply_theta_degenerate_guard(theta, guard)[0]
        cumulative = KCOR.invert_gamma_frailty(np.cumsum(h), theta)
        weekly = np.diff(cumulative, prepend=0.)
        if theta > 1e-10:
            stable = np.exp(theta * (np.cumsum(h) - h)) * np.expm1(theta * h) / theta
            np.testing.assert_allclose(weekly, stable, rtol=1e-10, atol=1e-12)
        assert (weekly[quiet] > 0.).all()
        intercept, slope = projection @ np.log(weekly[quiet])
        return k, theta, intercept, slope, weekly, diagnostics

    k, theta, intercept, slope, weekly, diagnostics = estimate(observed)
    reference = k * (np.expm1(gamma) / gamma) * np.exp(gamma * rebased)
    observed_trend = np.exp(intercept + slope * years)
    draw_values = []
    for draw, counts in enumerate(samples, 1):
        bk, btheta, _, bslope, _, diag = estimate(counts)
        draw_values.append((draw, bk, btheta, bslope, diag["status"], bool(diag.get("sampling_flag"))))
        if draw % 250 == 0:
            print(enroll, "draws", draw, flush=True)
    draws = pd.DataFrame(draw_values, columns=["draw", "k", "theta", "slope", "status", "residual_flag"])
    lo, hi = draws.slope.quantile([.025, .975])
    summary = dict(
        enrollment=enroll, dose_at_enrollment=0, birth_years=[1950, 1959],
        opening_population=int(observed[0, 0]), quiet_weeks=int(quiet.sum()),
        quiet_deaths=int(observed[1, quiet].sum()), k=float(k), theta=float(theta),
        k_interval=draws.k.quantile([.025, .975]).tolist(),
        theta_interval=draws.theta.quantile([.025, .975]).tolist(),
        annual_log_hazard_slope=float(slope), annual_log_hazard_slope_interval=[float(lo), float(hi)],
        annual_relative_hazard_change=float(np.expm1(slope)), annual_relative_hazard_change_interval=np.expm1([lo, hi]).tolist(),
        fit_status=diagnostics["status"], residual_flag=bool(diagnostics.get("sampling_flag")),
        flagged_draws=int(draws.residual_flag.sum()), anchor_weeks=weeks[early].tolist(),
    )
    table = pd.DataFrame(dict(
        week=weeks, date=dates, quiet=quiet, early_rate_window=early, modeled=(rebased >= 0),
        risk=observed[0], deaths=observed[1], normalized_weekly_hazard=weekly,
        gompertz_weekly_hazard=reference, free_gompertz_trend=observed_trend,
    ))
    table.to_csv(OUT / f"weekly-{enroll}.csv", index=False)
    draws.to_csv(OUT / f"slope-draws-{enroll}.csv", index=False)
    return table, summary


def render(results):
    ink = "#222e39"
    empirical = "#13677b"
    reference_color = "#9a541e"
    shade = "#e8f3f5"
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "text.color": ink,
                         "axes.labelcolor": ink, "axes.edgecolor": "#bcc8ce", "xtick.color": ink, "ytick.color": ink})
    fig, axes = plt.subplots(2, 1, figsize=(11.3, 8.6), sharey=True)
    scale = 100_000
    for ax, (table, summary), subtitle in zip(axes, results, ("Winter calibration", "Quiet calibration"), strict=True):
        quiet = table.loc[table.quiet]
        starts = quiet.date.diff().dt.days.ne(7).cumsum()
        for _, block in quiet.groupby(starts):
            ax.axvspan(block.date.iloc[0] - pd.Timedelta(days=3.5),
                       block.date.iloc[-1] + pd.Timedelta(days=3.5), color=shade, zorder=0)
        m = table.loc[table.modeled]
        ax.plot(m.date, m.gompertz_weekly_hazard * scale, color=reference_color, ls="--", lw=2.0, zorder=2)
        q = m.loc[m.date.between(quiet.date.iloc[0], quiet.date.iloc[-1])]
        ax.plot(q.date, q.free_gompertz_trend * scale, color=empirical, lw=2.25, zorder=3)
        ax.scatter(quiet.date, quiet.normalized_weekly_hazard * scale, s=28, c=empirical,
                   edgecolors="white", linewidths=.55, zorder=5)
        early = m.loc[m.early_rate_window & ~m.quiet]
        if not early.empty:
            ax.scatter(early.date, early.normalized_weekly_hazard * scale, marker="D", facecolors="white",
                       edgecolors=reference_color, s=28, lw=1.3, zorder=5)
        pct = 100 * summary["annual_log_hazard_slope"]
        lo, hi = np.array(summary["annual_log_hazard_slope_interval"]) * 100
        ax.set_title(f'{summary["enrollment"].replace("-", "-W")}  {subtitle}', loc="left", fontsize=14, fontweight="bold", pad=9)
        ax.set_title(f"Estimated slope {pct:.1f}%/yr  [95% CI {lo:.1f}, {hi:.1f}]", loc="right", fontsize=11, pad=9)
        ax.set_yscale("log")
        ax.set_ylabel("Weekly hazard per 100,000")
        ax.grid(axis="y", color="#dce3e7", lw=.8, zorder=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4 if summary["enrollment"] == "2021-24" else 3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.set_xlim(m.date.iloc[0] - pd.Timedelta(days=12), m.date.iloc[-1] + pd.Timedelta(days=12))
    y0, y1 = axes[0].get_ylim()
    ticks = [tick for tick in (10, 20, 30, 40, 50, 60, 80, 100, 150, 200) if y0 < tick < y1]
    for ax in axes:
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
    fig.suptitle("Does mortality retain the 8.5% slope after frailty correction?",
                 x=.105, y=.964, ha="left", fontsize=18, fontweight="bold")
    fig.text(.105, .918, "Czech registry  |  Births 1950–1959  |  Dose 0 at enrollment", fontsize=12)
    legend = [
        Line2D([], [], marker="o", color="none", markerfacecolor=empirical, markeredgecolor="white", markersize=7, label="Corrected quiet-week observations"),
        Line2D([], [], color=empirical, lw=2.25, label="Estimated from observations"),
        Line2D([], [], color=reference_color, ls="--", lw=2.0, label="8.5%/yr input, at fitted k"),
        Line2D([], [], marker="D", color="none", markerfacecolor="white", markeredgecolor=reference_color, markersize=5, label="Early k weeks outside quiet windows"),
        Patch(facecolor=shade, label="Quiet windows used in fit"),
    ]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.105, .046), ncol=3, frameon=False,
               fontsize=9.0, columnspacing=1.1, borderaxespad=0)
    fig.text(.105, .023, "Log hazard scale. Slopes are annual changes in log hazard. Intervals use 999 person-bootstrap refits.", fontsize=9.2)
    fig.subplots_adjust(left=.105, right=.975, top=.854, bottom=.150, hspace=.39)
    fig.savefig(OUT / "kcor-dose0-normalized-hazard.png", dpi=185, facecolor="white")
    plt.close(fig)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    with ProcessPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(analyze, SHEETS))
    render(results)
    summary = dict(
        candidate="m201", mode="proportional frailty normalization",
        input_hashes={path: digest(CANDIDATE / path) for path in
                      ("data/Czech/KCOR_CMR.xlsx", "data/Czech/Czech.yaml", "code/KCOR.py")},
        draws=DRAWS, seed=SEED, fits=[fit for _, fit in results],
    )
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
