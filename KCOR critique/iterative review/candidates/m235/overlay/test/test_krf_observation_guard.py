"""Reject KRF observation exits before publishing death-only counts."""

import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def run_script(candidate, script, args, mc=False, sidecar=None):
    env = dict(os.environ, DATASET="Czech", PYTHONIOENCODING="utf-8",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               ENROLLMENT_DATES="2021-24", MC_ENROLLMENT_DATE="2021_24",
               MONTE_CARLO="1" if mc else "0", MC_ITERATIONS="3", MC_THREADS="1",
               KRF_OBSERVATION_SIDECAR=str(sidecar) if sidecar else "")
    return subprocess.run([sys.executable, "-B", script, *map(str, args)],
                          cwd=candidate, env=env, text=True, encoding="utf-8", capture_output=True)


def three_people(censor_dates):
    return pd.DataFrame({
        "ID": ["observed", "left", "death"], "YearOfBirth": ["1950"] * 3,
        "DeathDate": ["", "", "2021-07-08"], "CensorDate": censor_dates,
    })


def adapt(tmp_path, censor_dates, candidate=ROOT):
    source, adapted = tmp_path / "krf.csv", tmp_path / "records.csv"
    three_people(censor_dates).to_csv(source, index=False)
    run = run_script(candidate, "code/krf_adapter.py", [source, adapted])
    return run, adapted


@pytest.mark.parametrize("mc", [False, True])
def test_early_exit_stops_cmr_without_replacing_output(tmp_path, mc):
    run, adapted = adapt(tmp_path, ["", "2021-06-20", ""])
    assert run.returncode == 0, run.stderr
    assert pd.read_csv(adapted).loc[1, "CensorDate"] == "2021-06-20"
    target = tmp_path / "cmr.xlsx"
    target.write_bytes(b"existing output")
    run = run_script(ROOT, "code/KCOR_CMR.py", [adapted, target], mc)
    assert run.returncode != 0
    assert "KRF CensorDate: 1 record(s)" in run.stderr
    assert "final included week ends on 2021-07-11" in run.stderr
    assert target.read_bytes() == b"existing output"
    assert not list(tmp_path.glob(".kcor-cmr-*"))


@pytest.mark.parametrize("day", ["", "2021-07-11", "2021-07-12"])
def test_fully_observed_cohorts_are_accepted(tmp_path, day):
    run, adapted = adapt(tmp_path, ["", day, "2021-07-08" if day else ""])
    assert run.returncode == 0, run.stderr
    data = pd.read_csv(adapted)
    if not day:
        assert "CensorDate" not in data
    else:
        assert data.loc[2, "KRFDeathDate"] == "2021-07-08"
    target = tmp_path / "cmr.xlsx"
    run = run_script(ROOT, "code/KCOR_CMR.py", [adapted, target])
    assert run.returncode == 0, run.stderr
    output = pd.read_excel(target, sheet_name="2021_24")
    last = output.loc[output.ISOweekDied.eq("2021-27") & output.Dose.eq(0) & output.YearOfBirth.eq(1950)]
    assert (last.Alive.sum(), last.Dead.sum()) == (3, 1)


@pytest.mark.parametrize("exit_dates", [
    ["", "", "2021-07-07"],  # A death within the same week occurs after observation ends.
    ["", "2021-07-10", ""],  # The last week contains a day without observation.
])
def test_exit_during_last_week_still_requires_full_observation(tmp_path, exit_dates):
    run, adapted = adapt(tmp_path, exit_dates)
    assert run.returncode == 0, run.stderr
    target = tmp_path / "cmr.xlsx"
    run = run_script(ROOT, "code/KCOR_CMR.py", [adapted, target])
    assert run.returncode != 0
    assert f"earliest observation end {max(exit_dates)}" in run.stderr
    assert not target.exists()


@pytest.mark.parametrize("bad", ["NA", "2021-02-29", "2021-6-2"])
def test_censor_dates_cannot_be_silently_discarded_as_parse_errors(tmp_path, bad):
    run, adapted = adapt(tmp_path, ["", bad, ""])
    assert run.returncode != 0
    assert "Invalid KRF CensorDate" in run.stderr
    assert not adapted.exists()


@pytest.mark.parametrize("mc", [False, True])
@pytest.mark.parametrize(("censor_dates", "registry_end", "last_week"), [
    (["2021-08-15", "2021-08-15", ""], None, "2021-32"),
    (["2021-08-20", "2021-08-15", ""], None, "2021-32"),
    (["2021-08-15", "2021-08-14", ""], None, "2021-31"),
    (["2021-08-15", "", ""], None, "2021-27"),
    (["", "", ""], "2021-08-18", "2021-32"),
])
def test_event_free_tail_requires_coverage(tmp_path, mc, censor_dates, registry_end, last_week):
    run, adapted = adapt(tmp_path, censor_dates)
    assert run.returncode == 0, run.stderr
    sidecar = None
    if registry_end:
        sidecar = tmp_path / "krf.sidecar.yaml"
        sidecar.write_text(f"observationEndDate: {registry_end}\n", encoding="utf-8")
    target = tmp_path / "cmr.xlsx"
    run = run_script(ROOT, "code/KCOR_CMR.py", [adapted, target], mc, sidecar)
    assert run.returncode == 0, run.stderr
    rows = pd.read_excel(target, sheet_name="2021_24")
    rows = rows[rows.Dose.eq(0) & rows.YearOfBirth.eq(1950)]
    if mc:
        assert rows.groupby("mc_id").ISOweekDied.max().to_dict() == {0:last_week, 1:last_week, 2:last_week}
        rows = rows[rows.mc_id.eq(0)]
    assert rows.ISOweekDied.max() == last_week
    assert rows.loc[rows.ISOweekDied.eq("2021-27"), "Dead"].sum() == 1
    tail = rows[rows.ISOweekDied.gt("2021-27")].groupby("ISOweekDied")[["Alive", "Dead"]].sum()
    last_number = int(last_week.split("-")[1])
    assert list(tail.index) == [f"2021-{i}" for i in range(28, last_number + 1)]
    assert tail.Alive.eq(2).all() and tail.Dead.eq(0).all()


@pytest.mark.parametrize("mc", [False, True])
def test_registry_end_preserves_early_exit_guard(tmp_path, mc):
    run, adapted = adapt(tmp_path, ["", "2021-07-25", ""])
    assert run.returncode == 0, run.stderr
    sidecar = tmp_path / "krf.sidecar.yaml"
    sidecar.write_text("observationEndDate: 2021-08-15\n", encoding="utf-8")
    target = tmp_path / "cmr.xlsx"
    target.write_bytes(b"existing output")
    run = run_script(ROOT, "code/KCOR_CMR.py", [adapted, target], mc, sidecar)
    assert run.returncode != 0
    assert "final included week ends on 2021-08-15" in run.stderr
    assert target.read_bytes() == b"existing output"


def test_all_event_free_population_with_documented_coverage(tmp_path):
    source, adapted = tmp_path / "krf.csv", tmp_path / "records.csv"
    raw = three_people(["2021-08-15"]*3)
    raw["DeathDate"] = ""
    raw.to_csv(source, index=False)
    run = run_script(ROOT, "code/krf_adapter.py", [source, adapted])
    assert run.returncode == 0, run.stderr
    target = tmp_path / "cmr.xlsx"
    run = run_script(ROOT, "code/KCOR_CMR.py", [adapted, target])
    assert run.returncode == 0, run.stderr
    rows = pd.read_excel(target, sheet_name="2021_24")
    assert rows.ISOweekDied.max() == "2021-32"
    assert rows.Dead.sum() == 0
