"""Trace missing-birth-year S6 dose-0 counts back to the person-level input."""

from collections import Counter
import json
from pathlib import Path
import sys

from paired_window_bootstrap import DEFAULT_CANDIDATE, HERE
import pandas as pd


ENROLLMENT = pd.Timestamp("2021-06-14")


def main():
    candidate = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_CANDIDATE
    sys.path.insert(0, str(candidate / "analysis/eligibility"))
    from audit import ALLOWED, CODES, DATES, week

    dose_dates = [*DATES, "Datum_Pata_davka", "Datum_Sesta_davka"]
    source, = (candidate / "data/Czech").glob("Otevrena*.csv.gz")
    weekly = Counter()
    counts = Counter()
    fields = ["RokNarozeni", "Infekce", "DatumPozitivity", "DatumUmrtiLPZ", "Pohlavi", "DCCI",
              *dose_dates, *CODES]
    for frame in pd.read_csv(source, usecols=fields, dtype=str, chunksize=400_000):
        unknown_age = pd.to_numeric(frame.RokNarozeni.str[:4], errors="coerce").isna()
        first_record = pd.to_numeric(frame.Infekce, errors="coerce").fillna(0).le(1)
        product = (frame[CODES].isin(ALLOWED) | frame[CODES].isna()).all(axis=1)
        subset = frame.loc[unknown_age & first_record & product]
        death = week(subset.DatumUmrtiLPZ, death=True)
        first_dose = week(subset[DATES[0]])
        alive = (death.isna() | death.ge(ENROLLMENT)) & ~(death.notna() & first_dose.gt(death))
        before = pd.concat([week(subset[col]).lt(ENROLLMENT) for col in dose_dates], axis=1).any(axis=1)
        selected = subset.loc[alive & ~before]
        death = death.loc[selected.index]
        counts["opening_risk"] += len(selected)
        counts["birth_field_blank"] += int(selected.RokNarozeni.isna().sum())
        counts["sex_field_blank"] += int(selected.Pohlavi.isna().sum())
        counts["dcci_field_blank"] += int(selected.DCCI.isna().sum())
        counts["positive_test_date_recorded"] += int(selected.DatumPozitivity.notna().sum())
        counts["any_recorded_dose_date"] += int(selected[dose_dates].notna().any(axis=1).sum())
        weekly.update(death.dropna().dt.strftime("%G-%V").value_counts().to_dict())

    periods = (("2021-26", "2021-36"), ("2022-22", "2022-25"), ("2022-19", "2022-40"),
               ("2023-19", "2023-40"), ("2024-11", "2024-14"))
    holdout = pd.read_csv(HERE / "forecast_weekly.csv")
    holdout = holdout[(holdout.dose == 0) & holdout.age_group.eq("Unknown age")]
    for row in holdout.itertuples():
        label = f"{row.week//100}-{row.week%100:02}"
        assert weekly[label] == row.deaths
        assert counts["opening_risk"] - sum(n for w, n in weekly.items() if w < label) == row.opening
    full_weeks = pd.date_range(ENROLLMENT, "2024-04-21", freq="7D").strftime("%G-%V")
    rows = []
    risk = counts["opening_risk"]
    for label in full_weeks:
        rows.append(dict(week=label, opening=risk, deaths=weekly[label]))
        risk -= weekly[label]
    frame = pd.DataFrame(rows)
    frame.to_csv(HERE / "unknown_age_weekly_registry.csv", index=False)
    summary = []
    for start, end in periods:
        g = frame[frame.week.between(start, end)]
        summary.append(dict(start=start, end=end, deaths=int(g.deaths.sum()),
                            weekly_rate_per_100000=float(100000*g.deaths.sum()/g.opening.sum())))
    results = {"cohort_counts": dict(counts), "periods": summary, "verified_holdout_weeks": len(holdout)}
    (HERE / "unknown_age_audit.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
