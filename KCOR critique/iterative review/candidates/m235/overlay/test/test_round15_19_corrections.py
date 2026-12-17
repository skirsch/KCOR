"""Regression tests for the approved m215 repairs."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_krf_dose_brand_follows_sort(tmp_path):
    frame=pd.DataFrame(dict(ID=["a","b","c"],YearOfBirth=[1955]*3,DeathDate=[""]*3,
        Sex=["F"]*3,V1Date=["2021-06-01","2021-05-01","2021-05-01"],V1Brand=["M","O",""],
        V2Date=["2021-05-01","",""],V2Brand=["P","",""]))
    src,dst=tmp_path/"in.csv",tmp_path/"out.csv"
    frame.to_csv(src,index=False)
    subprocess.run([sys.executable,"-B",str(ROOT/"code/krf_adapter.py"),str(src),str(dst)],check=True)
    out=pd.read_csv(dst,keep_default_na=False).set_index("ID")
    assert out.loc["a","VaccineCode_FirstDose"]=="CO01" and out.loc["a","VaccineCode_SecondDose"]=="CO02"
    assert out.loc["b","VaccineCode_FirstDose"]=="OTHER" and out.loc["c","VaccineCode_FirstDose"]==""


def test_sex_overlap_rejected_without_invalidating_good_doses():
    from fixed_cohort_history import invalid_components
    rows=[]
    dates=pd.date_range("2021-06-14",periods=10,freq="7D")
    for dose in (0,1):
        for sex in ("F","M"):
            for age in (1940,1950,1960):
                pop=1000 if age!=1960 else 2400
                d=np.full(10,8 if age!=1960 else 20)
                if age==1960 and dose==1 and sex=="M":d[-1]=12
                rows.append(pd.DataFrame(dict(YearOfBirth=age,Dose=dose,Sex=sex,DateDied=dates,Alive=pop-np.r_[0,d.cumsum()[:-1]],Dead=d)))
    bad=invalid_components(pd.concat(rows),dates[0],layout="table8")
    assert set(bad)=={(1960,1)} and "sex-specific" in str(bad)


def test_km_opening_population_and_iso():
    km=load_module("km_check",ROOT/"validation/kaplan_meier/code/KM.py")
    assert km.get_enrollment_date("2020_01")==pd.Timestamp("2019-12-30")
    dates=pd.date_range("2019-12-30",periods=2,freq="7D")
    f=pd.DataFrame(dict(YearOfBirth=[1950]*2,DateDied=dates,Alive=[100,80],Dead=[20,0]))
    curve=km.compute_km_by_age(f)
    equalized=km.equalize_population_ref_to(curve,curve)
    np.testing.assert_allclose(equalized.survivors/equalized.opening_population,[.8,.8])


def test_anchored_comparator_covariance():
    ds=load_module("ds_check",ROOT/"validation/DS-CMRR/DS-CMRR.py")
    dates=pd.date_range("2021-06-14",periods=4,freq="7D")
    f=pd.concat([pd.DataFrame(dict(YearOfBirth=1950,Dose=dose,DateDied=dates,
         ISOweekDied=dates.strftime("%G-%V"),Alive=1000-np.arange(4)*10,Dead=10))
         for dose in (0,1)],ignore_index=True)
    f=ds.prep_sheet(f,"2021_24",1920,2000,lambda *a:None)
    for mode in ("kish","sumw2"):
        out=ds.standardized_ratio(f,{1950:1.},"2021_24",1,variance_method=mode)
        np.testing.assert_allclose(out.iloc[1][["KCOR","CI_lower","CI_upper"]].astype(float),[1,1,1])
        # Two identical arms, independent Poisson count approximation:
        # Var(log K(3)/K(1)) = 2*(1/20 - 1/40).
        expected=np.exp(1.96*np.sqrt(2*(1/20-1/40)))
        np.testing.assert_allclose(out.iloc[-1].CI_upper,expected,rtol=1e-12)
    age=ds.age_specific_ratios(f,"2021_24",1)
    np.testing.assert_allclose(age.iloc[1][["KCOR","CI_lower","CI_upper"]].astype(float),[1,1,1])


def test_unclipped_wave_increment():
    from kcor_survivor import planned_gompertz_increment
    rate=1e-8;gamma=1/52;t=np.array([825.])
    val=planned_gompertz_increment(rate,gamma,t,np.expm1(gamma)/gamma)
    np.testing.assert_allclose(val,[.0784208585],rtol=1e-8)


def test_pre_wave_discarded_gap_not_reported():
    import KCOR as K
    from kcor_survivor import Profile
    s=np.arange(24.);g=.085/52;k=.005;theta=3.
    quiet=(s<=7)|(s>=13)
    h=np.diff(np.log1p(theta*k*np.expm1(g*np.arange(25))/g)/theta)
    h[8:10]*=.5;h[10:13]*=2
    for alpha in (1.,1.18):
        (kk,tt),d=K.fit_theta0_gompertz(h,s,quiet,4,g,wave=(10,12),alpha=alpha,deaths_arr=np.full(s.shape,100.))
        p=Profile(h,s,quiet,4,g,(10,12),reserve_opening=True)
        q1,raw,applied,_=p.predict(kk,tt,alpha)
        p.segments=[x for x in p.segments if x[2]!=1]
        q2,*_=p.predict(kk,tt,alpha)
        np.testing.assert_array_equal(q1,q2)
        assert raw==applied==[] and d["gap_first_pass"]==[] and not d["delta_negative_clamped"]
