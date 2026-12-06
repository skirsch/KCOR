"""Show raw Czech dose-zero mortality, configured quiet windows and W47 calibration."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

HERE = Path(__file__).resolve().parent
TEAL, PURPLE = "#146975", "#51428b"
QUIET, ANCHOR, SKIP = "#deefec", "#ffe9c6", "#e9e9ee"
INK = "#1c2833"


def read(enrollment):
    data = pd.read_csv(HERE / f"weekly-{enrollment}.csv", parse_dates=["date"])
    data["rate"] = 100_000 * data.deaths / data.risk
    return data


def week_span(ax, data, color):
    first = data.date.iloc[0]
    last = data.date.iloc[-1] + pd.Timedelta(days=7)
    ax.axvspan(first, last, color=color, linewidth=0, zorder=0)
    return first + (last - first) / 2


def window_label(ax, center, label, color=INK):
    ax.text(center, 1.025, label, color=color, ha="center", va="bottom",
            transform=ax.get_xaxis_transform(), fontweight="medium", fontsize=10)


def style(ax):
    ax.set_ylabel("Weekly deaths per 100,000")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#bfc9ce")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe4e8", linewidth=.8)


def main():
    early, late = read("2021-24"), read("2022-47")
    quiet = early.loc[early.quiet]
    calibration = late.loc[late.early_rate_window]
    skip = late.loc[~late.modeled]
    assert late.week.iloc[0] == "2022-47"
    assert list(skip.week) == ["2022-47", "2022-48"]
    assert list(calibration.week) == ["2022-49", "2022-50", "2022-51", "2022-52"]
    assert not calibration.quiet.any()
    groups = quiet.date.diff().dt.days.ne(7).cumsum()
    windows = list(quiet.groupby(groups))
    expected = [("2021-26","2021-36"), ("2022-22","2022-25"), ("2023-19","2023-40"), ("2024-11","2024-14")]
    assert [(q.week.iloc[0],q.week.iloc[-1]) for _, q in windows] == expected

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":INK,
                         "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK})
    fig, axes = plt.subplots(2,1,figsize=(11.4,7.8),gridspec_kw={"height_ratios":[1.65,1]})
    full, detail = axes
    for (_, block), (start,end) in zip(windows, expected, strict=True):
        center = week_span(full, block, QUIET)
        window_label(full, center, f"{start[:4]}-W{start[-2:]}–{end[-2:]}", "#12504d")
    week_span(full, calibration, ANCHOR)
    for data, color in ((early,TEAL),(late,PURPLE)):
        full.plot(data.date, data.rate, color=color, linewidth=1.6, zorder=2)
    full.axvline(late.date.iloc[0], linewidth=1.05, ls="--", color=PURPLE, alpha=.74)
    full.set_xlim(early.date.iloc[0]-pd.Timedelta(days=25), early.date.iloc[-1]+pd.Timedelta(days=28))
    full.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,4,7,10]))
    full.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    style(full)
    full.legend(handles=[
        Line2D([],[], color=TEAL, lw=2, label="2021-W24 cohort"),
        Line2D([],[], color=PURPLE, lw=2, label="2022-W47 cohort"),
        Patch(facecolor=QUIET, label="Quiet windows"),
        Patch(facecolor=ANCHOR, label="W47 cohort’s four calibration weeks"),
    ], loc="upper right", fontsize=9.5, ncol=2, frameon=True, facecolor="white",
        edgecolor="#e7ebee", framealpha=.95)

    week_span(detail, skip, SKIP)
    week_span(detail, calibration, ANCHOR)
    late_zoom = late.loc[late.week.between("2022-47","2023-08")]
    detail.plot(late_zoom.date, late_zoom.rate, marker="o", markersize=4, color=PURPLE, lw=1.9)
    detail.set_xlim(late_zoom.date.iloc[0]-pd.Timedelta(days=6), late_zoom.date.iloc[-1]+pd.Timedelta(days=6))
    detail.set_xticks(late_zoom.date)
    detail.set_xticklabels(["W"+w[-2:] for w in late_zoom.week], fontsize=10)
    style(detail)
    window_label(detail, skip.date.mean()+pd.Timedelta(days=3.5), "W47 enrollment + two-week skip", PURPLE)
    window_label(detail, calibration.date.mean()+pd.Timedelta(days=3.5), "W49–W52 estimate k", "#81460a")

    fig.suptitle("Observed mortality and the Czech quiet windows", x=.107,y=.967,ha="left",fontsize=19,fontweight="bold")
    fig.text(.107,.913,"Birth years 1950–1959  |  Dose 0 at enrollment  |  Observed deaths before frailty correction",fontsize=11.5)
    fig.text(.107,.403,"2022-W47 cohort at enrollment",fontsize=13.7,fontweight="bold")
    fig.text(.107,.032,"Weeks are labeled by their start. Quiet windows are the periods designated for frailty fitting.",fontsize=9.5)
    fig.subplots_adjust(left=.107,right=.974,top=.840,bottom=.099,hspace=.61)
    fig.savefig(HERE/"czech-dose0-observed-mortality-quiet-windows.png",dpi=185,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
