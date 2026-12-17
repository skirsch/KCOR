"""Render S6 trajectories from archived estimates with the mortality follow-up caveat."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def render_trajectory(frame, band):
    frame = frame.loc[frame.date <= "2024-08-19"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.axhline(1, color="gray", ls="--", lw=.8)
    for (dose, group), color in zip(frame.groupby("dose"), ("#1f77b4", "#ff7f0e"), strict=True):
        dates = pd.to_datetime(group.date)
        ax.plot(dates, group.kcor, color=color, label=f"Dose {dose} / Dose 0")
        ax.fill_between(dates, group.low, group.high, color=color, alpha=.18)
    ax.axvspan(pd.Timestamp("2024-06-24"), pd.Timestamp("2024-08-19"),
               color="0.5", alpha=.16, label="Provisional follow-up")
    ax.set(xlabel="Calendar date", ylabel="Anchored KCOR")
    ax.legend(loc="best")
    fig.autofmt_xdate()
    fig.tight_layout()
    dest = ROOT / "documentation/preprint/figures"
    name = "kcor_realdata_allages_enroll2022w26_eval2023.png"
    if band != -2:
        dest /= "supplement"
        name = f"kcor_realdata_yob{band}_enroll2022w26_eval2023.png"
    fig.savefig(dest / name, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "analysis/early_calibrated_replays/s6-figures")
    args = parser.parse_args()
    for birth_band in (1930, 1940, 1950, -2):
        render_trajectory(pd.read_csv(args.input_dir / f"trajectory-{birth_band}.csv"), birth_band)


if __name__ == "__main__":
    main()
