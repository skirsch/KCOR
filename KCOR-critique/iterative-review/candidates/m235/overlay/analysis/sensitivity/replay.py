"""Regenerate the current Czech all-ages parameter sensitivity sweep and figure."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
PROVENANCE = HERE / "current/provenance.json"
FIGURE = "documentation/preprint/figures/fig_sensitivity_overview.png"
SUPPLEMENT = ROOT / "documentation/preprint/supplement.md"
SUMMARY_START = "<!-- czech-sensitivity-results:start -->"
SUMMARY_END = "<!-- czech-sensitivity-results:end -->"
GRID_FILES = (
    "code/KCOR.py", "code/kcor_early_fit.py", "code/kcor_survivor.py", "code/bootstrap_reporting.py",
    "code/krf_observation.py", "code/manufacturer_history.py",
    "code/fixed_cohort_history.py", "code/pooling.py", "code/source_age_bands.py", "code/iso_weeks.py",
    "code/generate_sensitivity_figure.py", "data/Czech/Czech.yaml", "data/Czech/KCOR_CMR.xlsx",
    "requirements.txt", "analysis/sensitivity/replay.py",
    "analysis/sensitivity/current/KCOR_SA_cells.csv", "analysis/sensitivity/current/KCOR_SA.xlsx",
    "analysis/sensitivity/summary.json", "analysis/sensitivity/ranges.csv", FIGURE,
)


def grid_hashes():
    hashes = {}
    for path in GRID_FILES:
        with (ROOT / path).open("rb") as stream:
            hashes[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def summarize():
    x=pd.read_csv(HERE/'current/KCOR_SA_cells.csv')
    rows=[]
    for (en,n,d),g in x.groupby(['enrollment','dose_num','dose_den'],sort=True):
        v=g.kcor.dropna()
        assert len(g)==49
        rows.append(dict(enrollment=en,dose_num=int(n),dose_den=int(d),cells=len(g),valid=len(v),minimum=float(v.min()) if len(v) else None,maximum=float(v.max()) if len(v) else None,crosses_one=bool(len(v) and v.min()<1<v.max()),report_date=g.report_date.iloc[0]))
    result=dict(comparisons=len(rows),valid_cells=int(x.kcor.notna().sum()),total_cells=len(x),crossing_comparisons=sum(a['crosses_one'] for a in rows),comparisons_with_unavailable=sum(a['valid']!=49 for a in rows),minimum=float(x.kcor.min()),maximum=float(x.kcor.max()),rows=rows)
    displayed = x.loc[x.enrollment.eq("2021_24")]
    pairs = ["dose_num", "dose_den"]
    by_reference = displayed.groupby(pairs + ["reference_weeks"]).kcor
    by_offset = displayed.groupby(pairs + ["quiet_start_offset"]).kcor
    result["displayed_max_quiet_span"] = float((by_reference.max() - by_reference.min()).max())
    result["displayed_max_reference_span"] = float((by_offset.max() - by_offset.min()).max())
    (HERE/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    pd.DataFrame(rows).to_csv(HERE/'ranges.csv',index=False)
    return result

def verify_grid():
    """Compare every plotted grid to the per-cell export and record its exact inputs."""
    sys.path.insert(0, str(ROOT / "code"))
    from generate_sensitivity_figure import read_sensitivity_output

    output = HERE / "current"
    book = output / "KCOR_SA.xlsx"
    cells = pd.read_csv(output / "KCOR_SA_cells.csv")
    details = pd.read_excel(book, sheet_name="Cell details")
    pd.testing.assert_frame_equal(cells, details, check_dtype=False, rtol=1e-13, atol=1e-14)
    panels = read_sensitivity_output(book)
    arm_fields = ["residual_screen_num", "residual_screen_den"]
    by_window = ["enrollment", "dose_num", "dose_den", "quiet_start_offset"]
    windows = cells[by_window + arm_fields].drop_duplicates()
    assert not windows.duplicated(by_window).any()
    assert windows[arm_fields].isin(["clear", "flag", "unavailable"]).all().all()
    verified = 0
    for panel in panels.values():
        pair = cells.loc[cells.enrollment.eq(panel["cohort"])
                         & cells.dose_num.eq(panel["dose_num"]) & cells.dose_den.eq(panel["dose_den"])]
        expected = pair.pivot(index="reference_weeks", columns="quiet_start_offset", values="kcor")
        expected.columns = [f"offset_{offset}w" for offset in expected.columns]
        grid = panel["df"]
        assert set(grid.columns) == set(expected.columns) and set(grid.index) == set(expected.index)
        np.testing.assert_allclose(grid, expected.loc[grid.index, grid.columns],
                                   rtol=1e-13, atol=1e-14, equal_nan=True)
        verified += grid.size
    assert verified == len(cells)

    report = dict(cells_verified=verified, pair_windows=len(windows),
                  pair_windows_flagged=int(windows[arm_fields].eq("flag").any(axis=1).sum()),
                  arm_screen_counts=windows.groupby(arm_fields).size().rename("pair_windows").reset_index().to_dict("records"),
                  figure_enrollment="2021_24", sha256=grid_hashes())
    PROVENANCE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report

def update_supplement(result, provenance):
    results = (
        f"The sweep returned {result['valid_cells']:,} of {result['total_cells']:,} point estimates across "
        f"{result['comparisons']} configured comparisons. In {result['crossing_comparisons']} comparisons, "
        f"the grid had values on both sides of one. The overall range was {result['minimum']:.3f} to "
        f"{result['maximum']:.3f}. In the three displayed 2021-24 comparisons, the largest KCOR span "
        f"from shifting the quiet-window start at a fixed reference was {result['displayed_max_quiet_span']:.3f}. "
        f"The largest span from varying the reference at a fixed quiet window was "
        f"{result['displayed_max_reference_span']:.3f}. Full grids, fit statuses and the reproduction "
        "script are in the analysis/sensitivity directory."
    )
    caption = (
        "Anchored KCOR point estimates on June 13, 2022 for the three Czech 2021-24 all-ages "
        "dose comparisons. Rows vary reference length and columns vary the quiet-window start. "
        "All panels use a shared color scale centered at one. The exploratory weekly residual "
        f"screen flagged at least one dose group in {provenance['pair_windows_flagged']} of "
        f"{provenance['pair_windows']} dose-pair and quiet-window combinations in the full sweep."
    )
    source = SUPPLEMENT.read_text(encoding="utf8")
    figure = f"![{caption}](figures/fig_sensitivity_overview.png){{#fig:sensitivity_overview}}"
    block = "\n\n".join((SUMMARY_START, results, figure, SUMMARY_END))
    pattern = re.escape(SUMMARY_START) + r".*?" + re.escape(SUMMARY_END)
    updated, substitutions = re.subn(pattern, lambda match: block, source, flags=re.DOTALL)
    if substitutions != 1:
        raise ValueError("Expected one Czech sensitivity results block in supplement.md")
    if updated != source:
        SUPPLEMENT.write_text(updated, encoding="utf8")


def current_provenance():
    try:
        previous = json.loads(PROVENANCE.read_text(encoding="utf8"))
        if isinstance(previous, dict) and previous.get("sha256") == grid_hashes():
            return previous
    except (OSError, ValueError):
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-if-stale", action="store_true",
                        help="Reuse outputs when all analysis inputs and results match their recorded hashes")
    args = parser.parse_args()
    if args.refresh_if_stale:
        provenance = current_provenance()
        if provenance is not None:
            result = json.loads((HERE / "summary.json").read_text(encoding="utf8"))
            update_supplement(result, provenance)
            print("Verified current Czech sensitivity grid and supplement results.")
            return

    env = os.environ.copy()
    for key in ("SA_COHORTS", "SA_DOSE_PAIRS", "SA_YOB", "SA_ANCHOR_WEEKS",
                "SA_BASELINE_WEEKS", "SA_QUIET_START_OFFSETS"):
        env.pop(key, None)
    env.update(
        DATASET="Czech",
        SENSITIVITY_ANALYSIS="1",
        KCOR_NPH_MODE="off",
        KCOR_RISK_HISTORY_POLICY="death_only",
        KCOR_BOOTSTRAP_DRAWS="0",
        KCOR_BOOTSTRAP_LAYOUT="disjoint",
        MONTE_CARLO="0",
    )
    output = HERE / "current"
    output.mkdir(exist_ok=True)
    workbook = output / "KCOR_SA.xlsx"
    subprocess.run(
        [sys.executable, str(ROOT / "code/KCOR.py"), str(ROOT / "data/Czech/KCOR_CMR.xlsx"),
         str(workbook), "Sensitivity Analysis", "SA.log"],
        env=env, cwd=ROOT, check=True,
    )
    result = summarize()
    assert result["comparisons"] == 27 and result["total_cells"] == 27 * 49
    subprocess.run(
        [sys.executable, str(ROOT / "code/generate_sensitivity_figure.py"), "--input", str(workbook),
         "--output", str(ROOT / FIGURE), "--cohort", "2021_24", "--style", "heatmap"],
        cwd=ROOT, check=True,
    )
    update_supplement(result, verify_grid())


if __name__ == "__main__":
    main()
