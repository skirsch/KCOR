"""Count fixed cohorts and aggregate the Czech Ministry's 2021 daily surveillance."""

from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "code"))
from mfg_codes import MFG_DICT, MODERNA, PFIZER

RAW = ROOT / "data/Czech/Otevrena-data-NR-26-30-COVID-19-prehled-populace-2024-01.csv.gz"
EPI = "https://onemocneni-aktualne.mzcr.cz/api/v2/covid-19/nakazeni-vyleceni-umrti-testy.csv"
VAC = "https://opendata.ecdc.europa.eu/covid19/vaccine_tracker/csv/data.csv"
DOSES = ("Prvni", "Druha", "Treti", "Ctvrta", "Pata", "Sesta")
D = [f"Datum_{dose}_davka" for dose in DOSES]
M = [f"OckovaciLatkaKod_{dose}_davka" for dose in DOSES[:4]]
METRICS = [
    "entry_population",
    "reference_deaths",
    "reference_covid_marked_deaths",
    "reference_covid_marked_deaths_first_week",
    "reference_person_weeks",
    "prewave_deaths_postskip",
    "prewave_covid_marked_deaths_postskip",
    "newly_in_dose_group_prior4",
    "first_dose_during_reference",
    "first_dose_before_wave",
    "first_dose_by_endpoint",
    "additional_dose_before_wave",
    "additional_dose_by_endpoint",
]
WEEKS = range(13, 41)
DECADES = [-1, *range(1920, 2010, 10)]
ALLOWED = {key for key, mfg in MFG_DICT.items() if mfg in {PFIZER, MODERNA}}
NEVER = 999999


def week_number(series):
    # Parse the same week notation as the converter with only one date conversion
    # per distinct field value, rather than once per record.
    unique = series.dropna().unique()
    parsed = pd.to_datetime(pd.Series(unique, dtype="str") + "-1", format="%G-%V-%u", errors="coerce")
    iso = parsed.dt.strftime("%G%V").fillna(str(NEVER)).astype("int32")
    return series.map(dict(zip(unique, iso))).fillna(NEVER).to_numpy(dtype=np.int32)


def counts_from_registry():
    fields = ["Infekce", "RokNarozeni", "DatumUmrtiLPZ", "Umrti", *D, *M]
    counts = np.zeros((len(WEEKS), 2, len(METRICS), len(DECADES)), dtype=np.int64)
    week_range = np.arange(1, 53, dtype=np.int32)
    daily = np.zeros((len(week_range), 3), dtype=np.int64)
    eligible_total = 0
    for chunk in pd.read_csv(RAW, usecols=fields, dtype="str", chunksize=500_000):
        y = pd.to_numeric(chunk.RokNarozeni.str.extract(r"(\d{4})", expand=False),
                          errors="coerce").fillna(-1).astype("int16")
        keep = (chunk.Infekce.fillna("0").astype("int16").le(1) &
                (y.eq(-1) | y.between(1920, 2005)))
        for col in M:
            keep &= chunk[col].isna() | chunk[col].isin(ALLOWED)
        chunk, y = chunk.loc[keep], y.loc[keep].to_numpy()
        death = week_number(chunk.DatumUmrtiLPZ.str.replace(r"[^0-9-]", "", regex=True))
        marked = chunk.Umrti.notna().to_numpy()
        first, second, *later = (week_number(chunk[d]) for d in D)
        # Match the converter's exclusion of records whose first dose date
        # is later than their recorded all-cause death date.
        valid = (first == NEVER) | (death == NEVER) | (first <= death)
        y, death, marked = y[valid], death[valid], marked[valid]
        first, second, *later = [dose[valid] for dose in (first, second, *later)]
        eligible_total += len(y)
        age = np.where(y < 0, 0, 1 + (y - 1920) // 10)
        third_plus = np.minimum.reduce(later)
        within = (death >= 202101) & (death <= 202152)
        second2021 = (second >= 202101) & (second <= 202152)
        daily[:, 0] += np.bincount(death[within] - 202101, minlength=52)
        daily[:, 1] += np.bincount(death[within & marked] - 202101, minlength=52)
        daily[:, 2] += np.bincount(second[second2021] - 202101, minlength=52)
        for ix, week in enumerate(WEEKS):
            entry = 202100 + week
            ref0, ref1 = entry + 2, entry + 5
            early = (death >= ref0) & (death <= ref1)
            alive = death >= entry
            prewave = (death >= ref0) & (death < 202141)
            exposed = (second < entry) & (third_plus >= entry)
            unexposed = (first >= entry) & (second >= entry) & (third_plus >= entry)
            for j, cohort in enumerate((alive & unexposed, alive & exposed)):
                early_death = cohort & early
                new = np.zeros(len(y), dtype=bool) if j == 0 else (second >= entry - 4)
                additional = first if j == 0 else third_plus
                masks = (cohort, early_death, early_death & marked, early_death & marked & (death == ref0),
                         None, cohort & prewave, cohort & prewave & marked, cohort & new,
                         cohort & (first >= ref0) & (first <= ref1) & (first <= death),
                         cohort & (first >= entry) & (first < 202141) & (first <= death),
                         cohort & (first >= entry) & (first <= 202252) & (first <= death),
                         cohort & (additional >= entry) & (additional < 202141) & (additional <= death),
                         cohort & (additional >= entry) & (additional <= 202252) & (additional <= death))
                for m, selected in enumerate(masks):
                    if selected is not None:
                        counts[ix, j, m] += np.bincount(age[selected], minlength=len(DECADES))
                denom = np.clip(death[cohort] - ref0 + 1, 0, 4)
                counts[ix, j, 4] += np.bincount(age[cohort], weights=denom,
                                               minlength=len(DECADES)).astype("int64")
        print(f"Processed {eligible_total:,} eligible D0/D2 source records (all dose statuses)", flush=True)
    rows = []
    for ix, week in enumerate(WEEKS):
        for j, dose in enumerate((0, 2)):
            by_age = dict(zip(map(str, DECADES), counts[ix, j].T))
            by_age["all_ages"] = counts[ix, j].sum(axis=1)
            by_age["born_1960_plus"] = counts[ix, j, :, [DECADES.index(y) for y in range(1960, 2010, 10)]].sum(axis=0)
            for age_name, values in by_age.items():
                rows.append(dict(enrollment_week=week, enrollment_monday=date.fromisocalendar(2021, week, 1),
                                 first_counted_week=week+2, fourth_counted_week=week+5,
                                 age_group=age_name, dose=dose, **dict(zip(METRICS, values))))
    pd.DataFrame(rows).to_csv(HERE / "maximum-enrollment-span-cohort-counts.csv", index=False)
    return pd.DataFrame(dict(week=week_range, registry_all_deaths=daily[:, 0],
                             registry_covid_marked_deaths=daily[:, 1], registry_second_dose_records=daily[:, 2]))


def surveillance():
    d = pd.read_csv(EPI)["datum prirustkovy_pocet_nakazenych prirustkovy_pocet_umrti".split()]
    iso = pd.to_datetime(d.datum).dt.isocalendar()
    d = d.assign(week=iso.week, year=iso.year)
    d = (d[d.year.eq(2021)]
         .groupby("week")[["prirustkovy_pocet_nakazenych", "prirustkovy_pocet_umrti"]]
         .sum().rename(columns={"prirustkovy_pocet_nakazenych": "ministry_reported_cases",
                                "prirustkovy_pocet_umrti": "ministry_reported_covid_deaths"}).reset_index())
    v = pd.read_csv(VAC, usecols=["YearWeekISO", "ReportingCountry", "Region", "TargetGroup", "SecondDose"])
    v = v.loc[v.ReportingCountry.eq("CZ") & v.Region.eq("CZ") & v.TargetGroup.eq("ALL") &
              v.YearWeekISO.str.startswith("2021-W")].copy()
    assert not v.empty
    v["week"] = v.YearWeekISO.str[-2:].astype(int)
    v = v.groupby("week", as_index=False)["SecondDose"].sum().rename(columns={"SecondDose": "ecdc_cz_second_doses"})
    return d.merge(v, on="week", how="outer", validate="one_to_one")


if __name__ == "__main__":
    cohorts = counts_from_registry()
    national = surveillance()
    national.merge(cohorts, on="week", how="outer", validate="one_to_one").to_csv(
        HERE / "maximum-enrollment-span-weekly-surveillance.csv", index=False)
