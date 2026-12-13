"""Fixed Japan2 enrollment retains recorded doses outside standalone export bounds."""
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def invoke(script, *args):
    env = dict(os.environ, DATASET="japan2", MONTE_CARLO="0", BYPASS_FREEZE="0",
               ENROLLMENT_DATES="2022-17", KRF_OBSERVATION_SIDECAR="",
               PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    return subprocess.run(
        [sys.executable, str(ROOT / script), *map(str, args)],
        env=env, capture_output=True, encoding="utf-8"
    )


def test_standalone_window_cannot_reclassify_fixed_enrollment(tmp_path):
    people = []
    for name, doses in {"zero": [], "two": ["2021-06-10", "2021-07-10"],
                         "three": ["2021-06-10", "2021-07-10", "2022-02-01"]}.items():
        row = dict(id=name, age="50-59", date_age="2023-01-01",
                   date_death="2022-05-05" if name == "three" else "")
        for index, date in enumerate(doses, 1):
            row[f"date_dose{index}"] = date
            row[f"pharma_dose{index}"] = "Moderna" if index == 1 else "Pfizer"
        people.append(row)
    source = tmp_path / "raw.csv"
    pd.DataFrame(people).to_csv(source, index=False)
    config = tmp_path / "config.yaml"
    config.write_text(
        "input: raw.csv\noutput: filtered.csv\nstartDate: 2022-01-01\n"
        "mortalityCoverage:\n  raw.csv:\n    endDate: '2022-05-08'\n    evidence: synthetic complete follow-up\n",
        encoding="utf-8",
    )
    res = invoke("data/japan2/convert.py", "-c", config)
    assert res.returncode == 0, res.stderr
    filtered = pd.read_csv(tmp_path / "filtered.csv", keep_default_na=False).set_index("ID")
    assert filtered.KRFTruncatedDoseHistory.eq(1).all()
    assert filtered.V1Date.to_dict() == {"zero":"", "two":"", "three":"2022-02-01"}

    adapted = tmp_path / "records.csv"
    adapted.write_bytes(b"keep existing output")
    res = invoke("code/krf_adapter.py", tmp_path / "filtered.csv", adapted)
    assert res.returncode != 0 and "using convert.py --for-kcor" in res.stderr, res.stderr
    assert adapted.read_bytes() == b"keep existing output"

    # An upper bound can also create an incomplete standalone history.
    short = tmp_path / "early-only.csv"
    res = invoke("data/japan2/convert.py", "-i", source, "-o", short, "--end-date", "2021-12-31")
    assert res.returncode == 0 and "KRFTruncatedDoseHistory" in pd.read_csv(short, nrows=0), res.stderr

    target = tmp_path / "krf_kcor.csv"
    res = invoke("data/japan2/convert.py", "-c", config, "-o", target, "--for-kcor")
    assert res.returncode == 0, res.stderr
    full = pd.read_csv(target, keep_default_na=False).set_index("ID")
    assert "KRFTruncatedDoseHistory" not in full
    assert full.V1Date.to_dict() == {"zero":"", "two":"2021-06-10", "three":"2021-06-10"}
    assert full.V1Brand.to_dict() == {"zero":"", "two":"M", "three":"M"}
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "filtered.csv", keep_default_na=False).set_index("ID"), filtered)
    res = invoke("code/krf_adapter.py", target, adapted)
    assert res.returncode == 0, res.stderr
    workbook = tmp_path / "counts.xlsx"
    res = invoke("code/KCOR_CMR.py", adapted, workbook)
    assert res.returncode == 0, res.stderr
    table = pd.read_excel(workbook, sheet_name="2022_17")
    opening = table.loc[table.YearOfBirth.gt(0) & table.ISOweekDied.eq("2022-17")]
    dose = opening.groupby("Dose").Alive.sum()
    assert dose[dose.gt(0)].to_dict() == {0:1, 2:1, 3:1}
