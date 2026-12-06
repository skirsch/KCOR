"""Round 22.4. Compare fit qualifications through both workbook entry points."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from test_round19_mc_reader import K, case, run, section


def legacy_draw_sheets(directory):
    histories = pd.concat([case(draw, 20) for draw in range(5)]).assign(MCPlannedDraws=4)
    batch, _, batch_log = run(histories, write=True, high=1960)
    source = directory / "legacy.xlsx"
    output = directory / "result.xlsx"
    with pd.ExcelWriter(source) as writer:
        for draw, rows in histories.groupby("mc_id"):
            rows.drop(columns="mc_id").to_excel(writer, sheet_name=str(draw), index=False)
    with redirect_stdout(io.StringIO()) as log, redirect_stderr(io.StringIO()):
        K.process_workbook(str(source), str(output))
    sheets = pd.read_excel(output, sheet_name=None)
    assert set(sheets) == {str(i) for i in range(5)}
    legacy = pd.concat(sheets.values(), ignore_index=True)
    order = ["mc_id", "YearOfBirth", "Dose_num", "Dose_den", "Date"]
    columns = order + ["KCOR", "theta0_status_num", "theta0_status_den", "residual_screen_flag"]
    for table in (legacy, batch):
        table["KCOR"] = pd.to_numeric(table.KCOR, errors="coerce")
    pd.testing.assert_frame_equal(legacy[columns].sort_values(order).reset_index(drop=True),
                                  batch[columns].sort_values(order).reset_index(drop=True))
    interval_reports = []
    for report in (log.getvalue(), batch_log):
        total = section(report, "1 vs 0 - All Ages")
        assert total.count("fit_flagged (audit-only)") == 5
        assert "Numerically complete draws with fit flags: 4" in total
        intervals = [line for line in total.splitlines() if "95% CI:" in line]
        assert len(intervals) == 2 and all("audit-only" in line for line in intervals)
        interval_reports.append(intervals)
    assert interval_reports[0] == interval_reports[1]
    print("Legacy sheets and batched draws match for estimates, arm statuses, residual flags and both interval reports.")


def sensitivity_cell(directory):
    sheet = "2025_24"
    os.environ.update(SENSITIVITY_ANALYSIS="1", MONTE_CARLO="0", KCOR_NPH_MODE="off",
                      SA_BASELINE_WEEKS="4", SA_QUIET_START_OFFSETS="0")
    K.MONTE_CARLO_MODE = False
    K.ENROLLMENT_DATES = [sheet]
    K.OVERRIDE_DOSE_PAIRS = [(1, 0)]
    dates = pd.date_range("2025-06-09", periods=56, freq="7D")
    frames = []
    for dose in (0, 1):
        dead = 20 + np.arange(len(dates)) % 3 + 4 * dose
        alive = 20_000 - np.r_[0, dead.cumsum()[:-1]]
        frames.append(pd.DataFrame(dict(YearOfBirth=1950, Dose=dose, Sex="F", DateDied=dates,
                      ISOweekDied=dates.strftime("%G-%V"), Alive=alive, Dead=dead)))
    source = directory / "sensitivity-input.xlsx"
    output = directory / "KCOR_SA.xlsx"
    pd.concat(frames).to_excel(source, sheet_name=sheet, index=False)
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        K.process_workbook(str(source), str(output))
    cells = pd.read_csv(directory / "KCOR_SA_cells.csv")
    assert len(cells) == 1
    row = cells.iloc[0]
    assert row.status == "fit_flagged (audit-only)" and row.fit_warning == "NOT_IDENTIFIED", row
    assert row.fit_num == row.fit_den == "NOT_IDENTIFIED", row
    assert abs(row.kcor - 1.00689271) < 1e-7, row
    book = load_workbook(output)
    cell = book.active["B2"]
    assert cell.data_type == "n" and np.isclose(cell.value, row.kcor)
    assert "NOT_IDENTIFIED" in cell.number_format and "audit-only" in cell.number_format
    book.close()
    print(f"Sensitivity cell {row.kcor:.8f} retains both arm warnings in CSV and a numeric warning-labelled Excel cell.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
        legacy_draw_sheets(Path(name))
        sensitivity_cell(Path(name))
