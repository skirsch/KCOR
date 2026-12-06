"""Verify and format the 2021-W24 age-band slope results."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def interval(row, metric, low, high, sign=""):
    value, lo, hi = (100 * row[key] for key in (metric,low,high))
    if not np.isfinite(value):
        return "Unavailable"
    point = f"{value:{sign}.1f}"
    if not np.isfinite(lo) or not np.isfinite(hi):
        return point + " (interval unavailable)"
    return point + f" [{lo:{sign}.1f}, {hi:{sign}.1f}]"


def main():
    data = pd.read_csv(HERE / "w24-corrected-and-residual-slopes-by-age.csv")
    samples = pd.read_csv(HERE / "w24-slope-bootstrap-by-age.csv")
    assert len(data) == 28 and data.group.is_unique
    assert len(samples) == 28_000
    assert set(data.category) == {"pooled","decade","five_year"}
    np.testing.assert_allclose(data.corrected_slope - .085, data.residual_slope)
    np.testing.assert_allclose(data.lower95 - .085, data.residual_lower95)
    np.testing.assert_allclose(data.upper95 - .085, data.residual_upper95)
    for i, row in enumerate(data.itertuples(index=False)):
        x = samples.loc[samples.group==row.group].set_index("draw")
        assert x.index.tolist() == list(range(1000))
        if np.isfinite(row.corrected_slope):
            np.testing.assert_allclose(x.loc[0, row.method], row.corrected_slope)
            b = x.loc[1:, row.method]
            assert b.notna().sum() == row.bootstrap_valid
            if row.bootstrap_valid>1:
                bounds = b.quantile([.025,.975]).to_numpy()
                if row.bootstrap_valid==999:
                    np.testing.assert_allclose(bounds,[row.lower95,row.upper95])
                else:
                    data.loc[i,["lower95","upper95","residual_lower95","residual_upper95"]] = [*bounds,*(bounds-.085)]
    data.to_csv(HERE / "w24-corrected-and-residual-slopes-by-age.csv", index=False)

    lines = [
        "# Corrected and residual slopes for Czech enrollment 2021-W24", "",
        "Dose 0 at enrollment, using the 41 configured quiet weeks through 2024-W14 and the m201 four-week fixed-rate estimator.",
        "The corrected slope is the annual slope of log normalized weekly hazard. The residual slope is the corrected slope minus 8.5 percentage points per year.",
        "The analysis uses 999 person-bootstrap draws stratified by five-year birth band. For rows with fewer valid refits, the percentile interval is conditional on the valid refits. The pooled fit combines people with known birth years and estimates its own frailty variance. It is a separate fit from the birth-band analyses.",
        "", "An asterisk marks groups that used a count-weighted log-linear fit. This method includes weeks with zero deaths, which occur in at least one of the original or bootstrap series for these groups.",
        "",
    ]
    header = "| Birth years | Corrected slope, %/yr [95% CI] | Residual slope, pp/yr [95% CI] | Quiet deaths | Point residual flag | Valid refits | Flagged bootstrap draws |"
    sep = "|---|---:|---:|---:|---|---:|---:|"
    table = {}
    for category, heading in (("decade","Birth decades"),("five_year","Five-year registry bands")):
        select = data.loc[data.category.eq(category) | (data.category.eq("pooled") if category=="decade" else False)]
        section = [f"## {heading}", "", header, sep]
        for _, row in select.iterrows():
            name = "All known ages" if row.group == "all_known" else row.group.replace("-", "–")
            if row.method == "event_time_slope":
                name += "*"
            corrected = interval(row,"corrected_slope","lower95","upper95")
            residual = interval(row,"residual_slope","residual_lower95","residual_upper95","+")
            flag = "Yes" if row.point_residual_flag else "No"
            section.append(f"| {name} | {corrected} | {residual} | {row.quiet_deaths:,} | {flag} | {row.bootstrap_valid}/999 | {row.bootstrap_flagged}/999 |")
        table[category] = section
        lines.extend(section + [""])
    lines.append("[Full-precision results](w24-corrected-and-residual-slopes-by-age.csv) | [Bootstrap draws](w24-slope-bootstrap-by-age.csv) | [Bootstrap replay](w24_slopes_batched.py) | [Point fit and resampling](w24_slopes_by_age.py) | [Source counts](extract_w24_age_histories.py)")
    (HERE / "w24-residual-slope-by-age.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(table["decade"]))


if __name__ == "__main__":
    main()
