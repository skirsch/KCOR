"""Regenerate the current Czech all-ages parameter sensitivity sweep and figure."""
import os,sys,subprocess,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
def summarize():
    x=pd.read_csv(HERE/'current/KCOR_SA_cells.csv')
    rows=[]
    for (en,n,d),g in x.groupby(['enrollment','dose_num','dose_den'],sort=True):
        v=g.kcor.dropna()
        assert len(g)==49
        rows.append(dict(enrollment=en,dose_num=int(n),dose_den=int(d),cells=len(g),valid=len(v),minimum=float(v.min()) if len(v) else None,maximum=float(v.max()) if len(v) else None,crosses_one=bool(len(v) and v.min()<1<v.max()),report_date=g.report_date.iloc[0]))
    result=dict(comparisons=len(rows),valid_cells=int(x.kcor.notna().sum()),total_cells=len(x),crossing_comparisons=sum(a['crosses_one'] for a in rows),comparisons_with_unavailable=sum(a['valid']!=49 for a in rows),minimum=float(x.kcor.min()),maximum=float(x.kcor.max()),rows=rows)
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

    files = ["code/KCOR.py", "code/kcor_survivor.py", "code/bootstrap_reporting.py",
             "code/generate_sensitivity_figure.py", "data/Czech/Czech.yaml", "data/Czech/KCOR_CMR.xlsx",
             "analysis/sensitivity/replay.py", "analysis/sensitivity/current/KCOR_SA_cells.csv",
             "analysis/sensitivity/current/KCOR_SA.xlsx", "documentation/preprint/figures/fig_sensitivity_overview.png"]
    hashes = {}
    for path in files:
        with (ROOT / path).open("rb") as stream:
            hashes[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(cells_verified=verified, pair_windows=len(windows),
                  pair_windows_flagged=int(windows[arm_fields].eq("flag").any(axis=1).sum()),
                  arm_screen_counts=windows.groupby(arm_fields).size().rename("pair_windows").reset_index().to_dict("records"),
                  figure_enrollment="2021_24", sha256=hashes)
    (output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report

def main():
    env=os.environ.copy()
    for k in ('SA_COHORTS','SA_DOSE_PAIRS','SA_YOB','SA_BASELINE_WEEKS','SA_QUIET_START_OFFSETS'):env.pop(k,None)
    env.update(DATASET='Czech',SENSITIVITY_ANALYSIS='1',KCOR_NPH_MODE='identified_only',KCOR_BOOTSTRAP_DRAWS='0',KCOR_BOOTSTRAP_LAYOUT='disjoint',MONTE_CARLO='0')
    output=HERE/'current';output.mkdir(exist_ok=True)
    subprocess.run([sys.executable,str(ROOT/'code/KCOR.py'),str(ROOT/'data/Czech/KCOR_CMR.xlsx'),str(output/'KCOR_SA.xlsx'),'Sensitivity Analysis','SA.log'],env=env,cwd=ROOT,check=True)
    result=summarize()
    assert result['comparisons']==27 and result['total_cells']==27*49
    subprocess.run([sys.executable,str(ROOT/'code/generate_sensitivity_figure.py'),'--input',str(output/'KCOR_SA.xlsx'),'--output',str(ROOT/'documentation/preprint/figures/fig_sensitivity_overview.png'),'--cohort','2021_24','--style','heatmap'],cwd=ROOT,check=True)
    verify_grid()
if __name__=='__main__': main()
