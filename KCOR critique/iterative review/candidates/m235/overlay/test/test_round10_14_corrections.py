"""Targeted regressions for the approved m209 input and reporting corrections."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from test_round7_workbook import K, input_frame
from bootstrap_reporting import histories, draw_history, gap_diagnostic
from fixed_cohort_history import invalid_components

ROOT = Path(__file__).resolve().parents[1]


def test_reporting_date_and_birth_labels():
    assert K.get_reporting_date("2016_09") == "2017-02-27"
    meta = dict(MCSourceYOBStart=1930, MCSourceYOBEnd=1960, MCSourceBirthBandYears=5)
    assert K._mc_population_label("All Ages", -2, meta) == "All Ages (source birth bands 1930-1934 through 1960-1964)"
    assert K._mc_population_label("Born 1960+", -60, meta) == "Born 1960+ (source birth bands 1960-1964)"
    assert "birth-year labels" in K._mc_population_label("All Ages", -2, {k:v for k,v in meta.items() if k!="MCSourceBirthBandYears"})


def test_integer_death_only_and_missing_counts(monkeypatch):
    monkeypatch.setenv("KCOR_RISK_HISTORY_POLICY", "death_only")
    dates = pd.date_range("2021-06-14", periods=3, freq="7D")
    frame = pd.DataFrame(dict(DateDied=dates, YearOfBirth=1940, Sex="F", Dose=0,
                              Alive=[10**9, 10**9-11, 10**9-21], Dead=[10]*3))
    assert invalid_components(frame, dates[0])
    with pytest.raises(ValueError):
        histories(frame, "2021_24", "disjoint")
    # A recorded zero differs from an unobserved count even when no later risk
    # set distinguishes them.
    frame["Alive"] = [100, 90, 80]
    frame.loc[2, "Dead"] = 0
    assert not invalid_components(frame, dates[0], layout="table8")
    frame.loc[2, "Dead"] = np.nan
    assert (1940, 0) in invalid_components(frame, dates[0], layout="table8")


def test_equivalent_bootstrap_inputs():
    frame = input_frame("2023_01")
    baseline = draw_history(histories(frame, "2023_01", "disjoint"), np.random.default_rng(123))
    for variant in (frame.drop(columns="ISOweekDied"), frame.assign(PT=frame.Alive-.5*frame.Dead)):
        actual = draw_history(histories(variant, "2023_01", "disjoint"), np.random.default_rng(123))
        pd.testing.assert_frame_equal(actual.sort_index(axis=1), baseline.sort_index(axis=1))
    no_sex = frame.drop(columns="Sex")
    explicit = no_sex.assign(Sex="O")
    a = draw_history(histories(no_sex, "2023_01", "disjoint"), np.random.default_rng(123))
    b = draw_history(histories(explicit, "2023_01", "disjoint"), np.random.default_rng(123))
    pd.testing.assert_frame_equal(a.sort_index(axis=1), b.sort_index(axis=1))


def test_wave_gap_diagnostic():
    time = np.arange(50, dtype=float)
    gamma = .085 / 52
    exposure = np.diff(.002*np.expm1(gamma*np.arange(51))/gamma)
    exposure[10:15] += .006
    exposure[15:20] *= .2
    h = np.diff(np.log1p(4*np.r_[0., np.cumsum(exposure)])/4)
    _, diag = K.fit_theta0_gompertz(h, time, (time < 10)|(time >= 20), 4, gamma,
                                    wave=(10., 14.), alpha=1.)
    assert diag["delta_negative_clamped"]
    key = ("synthetic", 1950, 0)
    _, states = gap_diagnostic({key:diag["gap_first_pass"]}, [])
    assert states[key] == "not_assessed"


def test_excluded_age_does_not_invalidate_selected_bucket(tmp_path, monkeypatch):
    for key,value in (("AGE_RANGE",10),("YEAR_RANGE",(1945,1949)),
                      ("MONTE_CARLO_MODE",False),("ENROLLMENT_DATES",["2023_01"]),
                      ("OVERRIDE_DOSE_PAIRS",[(1,0)]),("OVERRIDE_YOBS",None)):
        monkeypatch.setattr(K,key,value)
    monkeypatch.setenv("KCOR_NPH_MODE","off")
    monkeypatch.setenv("KCOR_BOOTSTRAP_LAYOUT","disjoint")
    dates = pd.date_range("2023-01-02", periods=30, freq="7D")
    parts = []
    for age in (1942,1946):
        for dose in (0,1):
            dead = 20+np.arange(30)%3+dose*3+(2*dose)*(np.arange(30)>12)
            parts.append(pd.DataFrame(dict(DateDied=dates, ISOweekDied=dates.strftime("%G-%V"),
                       YearOfBirth=age, Sex="F", Dose=dose, Alive=20000-np.r_[0,dead.cumsum()[:-1]], Dead=dead)))
    frame = pd.concat(parts,ignore_index=True)
    bad = frame.copy()
    bad.loc[bad.YearOfBirth.eq(1942)&bad.Dose.eq(0)&bad.DateDied.ge(dates[8]),"Alive"] -= 1
    points = []
    for i, source in enumerate((frame,bad)):
        path=tmp_path/f"{i}.xlsx"
        source.to_excel(path,sheet_name="2023_01",index=False)
        with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            out=K.process_workbook(str(path),str(tmp_path/"out.xlsx"),str(tmp_path/"run.log"),return_rows=True)
        point=out[out.YearOfBirth.eq(1940)].sort_values("Date").iloc[-1]
        assert point.normalization_status=="ok"
        points.append([point.KCOR,point.KCOR_unanchored])
    np.testing.assert_allclose(points[0],points[1],rtol=0,atol=0)


@pytest.mark.parametrize("n", [80, 84])
def test_converter_opening_and_prior_deaths(tmp_path, n):
    source, output = tmp_path/"people.csv", tmp_path/"output.xlsx"
    with (ROOT/"data/Czech/records_10k.csv").open(newline="",encoding="utf-8") as stream:
        header=next(csv.reader(stream))
    start=pd.Timestamp("2021-06-14")
    with source.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream);writer.writerow(header)
        for i in range(n):
            row=[""]*len(header)
            # Four earlier deaths belong to a separate population; the 80
            # selected people first experience a death in week 26.
            earlier=i>=80
            death=(start+pd.Timedelta(weeks=2+i)).strftime("%G-%V") if i<26 else "2021-20" if earlier else ""
            row[0],row[2],row[3],row[50],row[52]=i,2,"1940-1944" if earlier else "1950-1954",death,0
            writer.writerow(row)
    sidecar = tmp_path / "mortality.yaml"
    sidecar.write_text("observationEndDate: 2022-01-02\n", encoding="utf-8")
    env=dict(os.environ,MONTE_CARLO="0",DATASET="Czech",ENROLLMENT_DATES="2021-24",PYTHONIOENCODING="utf-8",
             KRF_OBSERVATION_SIDECAR=str(sidecar))
    run=subprocess.run([sys.executable,"-B",str(ROOT/"code/KCOR_CMR.py"),str(source),str(output)],
                       cwd=tmp_path,env=env,capture_output=True,encoding="utf-8",errors="replace")
    assert run.returncode==0,run.stdout[-4000:]+run.stderr[-4000:]
    frame=pd.read_excel(output,sheet_name="2021_24")
    post=frame[frame.ISOweekDied.ge("2021-24")].sort_values(["YearOfBirth","Sex","DCCI","Dose","ISOweekDied"])
    keys=["YearOfBirth","Sex","DCCI","Dose"]
    np.testing.assert_array_equal(post.cumDead_prev,post.groupby(keys).Dead.cumsum()-post.Dead)
    age=post[post.YearOfBirth.eq(1950)&post.Sex.eq("F")&post.DCCI.eq(0)&post.Dose.eq(0)].sort_values("ISOweekDied")
    assert age.ISOweekDied.iloc[:3].tolist()==["2021-24","2021-25","2021-26"]
    assert age.Alive.iloc[:3].tolist()==[80,80,80]
    assert age.Dead.iloc[:3].tolist()==[0,0,1]
