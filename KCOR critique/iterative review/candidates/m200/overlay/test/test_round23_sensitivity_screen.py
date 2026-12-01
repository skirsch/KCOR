"""Verify which dose triggered the residual screen through the workbook and figure."""
from pathlib import Path
import tempfile

import pandas as pd
from test_sensitivity_ordinary import SHEET, fixture, run
from generate_sensitivity_figure import read_sensitivity_output


def test_sensitivity_screen():
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        source = directory / "input.xlsx"
        book = directory / "KCOR_SA.xlsx"
        for dose in (0, 1):
            frame = fixture()
            arm = frame.Dose.eq(dose) & frame.YearOfBirth.eq(1940)
            shock = pd.Timestamp("2023-05-01")
            frame.loc[arm & frame.DateDied.eq(shock), "Dead"] += 250
            frame.loc[arm & frame.DateDied.gt(shock), "Alive"] -= 250
            frame.to_excel(source, sheet_name=SHEET, index=False)
            run(source, directory, "identified_only", True)
            rows = pd.read_csv(directory / "KCOR_SA_cells.csv")
            assert rows.status.eq("ok").all()
            assert rows.residual_screen_num.eq("flag" if dose else "clear").all()
            assert rows.residual_screen_den.eq("clear" if dose else "flag").all()
            pd.testing.assert_frame_equal(rows, pd.read_excel(book, sheet_name="Cell details"))
            panel, = read_sensitivity_output(book).values()
            assert panel["screen_note"] == "Weekly residual screen flagged 1/1 windows"
            assert len(panel["df"]) == len(rows) == 3

        old = directory / "legacy.xlsx"
        panel["df"].to_excel(old, sheet_name=panel["sheet_name"])
        old_panel, = read_sensitivity_output(old).values()
        assert old_panel["screen_note"] == "Weekly residual screen unavailable"


if __name__ == "__main__":
    test_sensitivity_screen()
    print("Dose-specific Excel, CSV, heatmap, and historical workbook checks passed.")
