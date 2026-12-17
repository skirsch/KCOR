"""Japan2 source-age regression across KRF, CMR and weekly KCOR."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from source_age_bands import age_band_key, birth_date_bounds


def test_source_age_bounds():
    lo, hi = birth_date_bounds("60-69", pd.Timestamp("2024-12-31"))
    assert (str(lo.date()), str(hi.date())) == ("1955-01-01", "1964-12-31")
    lo, hi = birth_date_bounds("60-69", pd.Timestamp("2025-03-31"))
    assert (str(lo.date()), str(hi.date())) == ("1955-04-01", "1965-03-31")
    lo, hi = birth_date_bounds("100+", pd.Timestamp("2025-03-31"))
    assert pd.isna(lo) and str(hi.date()) == "1925-03-31"


@pytest.fixture(scope="module")
def japan2_counts(tmp_path_factory):
    work = tmp_path_factory.mktemp("japan2-age")
    raw, krf, records, cmr = (work / name for name in (
        "japan.csv", "krf.csv", "records.csv", "cmr.xlsx"))
    people = []
    dates = pd.date_range("2021-11-15", periods=96, freq="7D")
    for age_band in ("00-09", "60-69", "100+", "20-29"):
        for dose in (0, 2):
            for idx in range(450):
                row = dict(id=f"{age_band}/{dose}/{idx}", age=age_band,
                           date_age="2025-03-31" if idx % 2 else "2024-12-31",
                           date_death=dates[idx % len(dates)].date().isoformat() if idx < 288 else "",
                           date_dose1="", date_dose2="", pharma_dose1="", pharma_dose2="")
                if dose:
                    row.update(date_dose1="2021-07-20", date_dose2="2021-08-17",
                               pharma_dose1="pfizer", pharma_dose2="pfizer")
                people.append(row)
    pd.DataFrame(people).to_csv(raw, index=False)
    env = dict(os.environ, DATASET="japan2", ENROLLMENT_DATES="2021-44", MONTE_CARLO="0",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    config = work / "mortality.yaml"
    cutoff = (dates[-1] + pd.Timedelta(days=6)).date().isoformat()
    config.write_text(f"mortalityCoverage:\n  {raw.name}:\n    endDate: '{cutoff}'\n    evidence: synthetic complete follow-up\n",
                      encoding="utf-8")
    commands = (
        ["data/japan2/convert.py", "-c", config, "-i", raw, "-o", krf, "--for-kcor"],
        ["code/krf_adapter.py", krf, records],
        ["code/KCOR_CMR.py", records, cmr],
    )
    for command in commands:
        result = subprocess.run([sys.executable, "-B", *map(str, command)], cwd=ROOT,
                                env=env, capture_output=True, text=True, encoding="utf-8")
        assert result.returncode == 0, result.stdout[-5000:] + result.stderr
    source = pd.read_csv(krf)
    adapted = pd.read_csv(records)
    assert source.YearOfBirth.isna().all() and adapted.YearOfBirth.isna().all()
    assert set(adapted.AgeBand) == {"00-09", "20-29", "60-69", "100+"}
    assert set(adapted.AgeReferenceDate) == {"2024-12-31", "2025-03-31"}
    return cmr, env, work


def test_japan2_cmr_uses_recorded_age_bands(japan2_counts):
    cmr, _, _ = japan2_counts
    frame = pd.read_excel(cmr, sheet_name="2021_44")
    assert set(frame.SourceAgeGroup) == {
        "Source age 20–29", "Source age 60–69", "Source age 100+", "All available ages"}
    assert set(frame.Birth1960Status) == {"unresolved_source_age_band"}
    assert set(frame.Birth1960AmbiguousRecords) == {900}
    assert set(frame.SourceAgeBandsWithheld) == {"Source age 0–9"}
    opening = frame.loc[frame.ISOweekDied.eq("2021-44") & frame.Dose.isin([0, 2])]
    assert set(opening.groupby(["YearOfBirth", "Dose"]).Alive.sum().xs(
        age_band_key("100+")).values) == {450}
    assert set(opening.groupby(["YearOfBirth", "Dose"]).Alive.sum().xs(-2).values) == {1350}
    assert not frame.YearOfBirth.eq(-60).any()


def test_japan2_weekly_output_preserves_age_and_cutoff_status(japan2_counts):
    cmr, env, work = japan2_counts
    target = work / "kcor.xlsx"
    driver = """
import os
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path.cwd() / 'code'))
import KCOR as K
K.ENROLLMENT_DATES = ['2021_44']
K.OVERRIDE_DOSE_PAIRS = [(2, 0)]
K.process_workbook(sys.argv[1], sys.argv[2], log_filename=str(Path(sys.argv[2]).with_suffix('.log')))
K.OVERRIDE_YOBS = [-60]
try:
    K.process_workbook(sys.argv[1], str(Path(sys.argv[2]).with_name('cutoff.xlsx')), return_rows=True)
except ValueError as exc:
    assert 'Birth-year filters are unavailable' in str(exc), str(exc)
else:
    raise AssertionError('unsupported cutoff passed')
"""
    run_env = dict(env, KCOR_BOOTSTRAP_DRAWS="3", KCOR_BOOTSTRAP_WORKERS="1", KCOR_NPH_MODE="off",
                   KCOR_BOOTSTRAP_LAYOUT="disjoint", KCOR_AGGREGATE_SCOPE="exhaustive")
    # Windows spawn requires a real script with a guarded entry point.
    script = work / "exercise_year_age.py"
    script.write_text("def run():\n" + "\n".join("    " + line for line in driver.splitlines()) +
                      "\n\nif __name__ == '__main__':\n    run()\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "-B", str(script), str(cmr), str(target)], cwd=ROOT,
                            env=run_env, capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr
    frame = pd.read_excel(target, sheet_name="dose_pairs")
    for label in ("Source age 20–29", "Source age 60–69", "Source age 100+", "All available ages"):
        assert label in set(frame.population_label)
        values = frame.loc[frame.population_label.eq(label), "KCOR"].dropna()
        assert len(values) > 0
        np.testing.assert_allclose(values, 1.0, atol=1e-10)
    assert set(frame.Birth1960Status) == {"unresolved_source_age_band"}
    assert not frame.YearOfBirth.eq(-60).any()
    row = frame.loc[frame.population_label.eq("Source age 60–69") & frame.KCOR.notna()]
    assert row.CI_lower.notna().any() and row.CI_upper.notna().any()
