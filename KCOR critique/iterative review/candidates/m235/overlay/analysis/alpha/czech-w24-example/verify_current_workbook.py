"""Check the refitted Czech sensitivity points against the ordinary workbook."""
import os
from pathlib import Path
import tempfile

from contextlib import redirect_stdout, redirect_stderr
import io
import numpy as np
import pandas as pd

from current_replay import OUTPUT
import replay


def main():
    source = replay.CANDIDATE / "data/Czech/KCOR_CMR.xlsx"
    frame = pd.read_excel(source, sheet_name="2021_24",
                          usecols=["DateDied", "YearOfBirth", "Dose", "Alive", "Dead"])
    frame["DateDied"] = pd.to_datetime(frame.DateDied)
    frame = frame.loc[frame.YearOfBirth.isin([1950, 1955]) & frame.Dose.isin([0, 2]) &
                      frame.DateDied.between("2021-06-14", "2024-04-01")]
    frame = frame.groupby(["DateDied", "YearOfBirth", "Dose"], as_index=False)[["Alive", "Dead"]].sum()
    frame["Sex"] = "O"
    frame["ISOweekDied"] = frame.DateDied.dt.strftime("%G-%V")
    weeks = np.sort(frame.loc[frame.DateDied.ge("2021-06-28"), "DateDied"].dt.strftime("%G%V").astype(int).unique())
    replay.initialize(weeks)
    K = replay.K
    K.ENROLLMENT_DATES = ["2021_24"]
    K.OVERRIDE_DOSE_PAIRS = [(2, 0)]
    K.OVERRIDE_YOBS = [1950]
    os.environ.update(KCOR_AGGREGATE_SCOPE="partial", KCOR_BOOTSTRAP_DRAWS="0",
                      MONTE_CARLO="0", KCOR_NPH_MODE="forced_alpha")
    K.get_covid_correction_config()
    points = pd.read_csv(OUTPUT / "point-grid.csv").set_index("alpha")
    checked = []
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        frame.to_excel(path / "input.xlsx", sheet_name="2021_24", index=False)
        for alpha in (1., 1.18, 1.4):
            K._DATASET_COVID_CORRECTION_CACHE["forced_alpha"] = alpha
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rows = K.process_workbook(str(path / "input.xlsx"), str(path / "output.xlsx"),
                                          str(path / "run.log"), return_rows=True)
            selected = rows.loc[rows.YearOfBirth.eq(1950) & rows.Dose_num.eq(2) & rows.Dose_den.eq(0) &
                                pd.to_datetime(rows.Date).eq(pd.Timestamp("2022-06-13"))]
            assert len(selected) == 1
            value = float(selected.KCOR.iloc[0])
            np.testing.assert_allclose(value, points.at[alpha, "kcor"], atol=1e-7, rtol=1e-7)
            checked.append(dict(alpha=alpha, workbook=value, replay=points.at[alpha, "kcor"]))
    pd.DataFrame(checked).to_csv(OUTPUT / "workbook-verification.csv", index=False)
    print(pd.DataFrame(checked).to_string(index=False))


if __name__ == "__main__":
    main()
