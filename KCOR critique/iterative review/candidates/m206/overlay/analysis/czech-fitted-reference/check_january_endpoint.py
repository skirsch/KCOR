"""Compare the archived dose-2/dose-0 curves at the common January 1 endpoint."""

import pandas as pd

from check_enrollment_windows import HERE, compare, saved_histories


def main():
    data = saved_histories()
    data["Date"] = pd.to_datetime(data.Date)
    archived = pd.read_csv(HERE / "matched_52week_points_all_dates.csv")
    original = archived.query("YearOfBirth == -2 and Dose_num == 2 and Dose_den == 0")
    original = original.set_index("EnrollmentDate").KCOR_point
    # Saved dates label the Monday of the week. The week ending Jan 1 was W52.
    endpoint = pd.Timestamp.fromisocalendar(2022, 52, 1)
    curves_by_enrollment = {}
    for week in range(20, 29):
        cohort = f"2021_{week}"
        group = data.loc[data.EnrollmentDate.eq(cohort)].copy()
        curves_by_enrollment[week] = {
            int(dose): rows.set_index("Date").adj_cum_hazard.sort_index()
            for dose, rows in group.groupby("Dose")
        }
        baseline = next(row for row in compare(curves_by_enrollment[week], week, week, "original")
                        if (row["dose_num"], row["dose_den"]) == (2, 0))
        assert abs(baseline["kcor"] - original[cohort]) < 1e-8
    rows = []
    for week in range(20, 29):
        for cohort, calendar, label in (
            (week, week, "fixed_endpoint_own_calendar"),
            (20, week, "fixed_membership_fixed_endpoint"),
            (week, 28, "same_calendar"),
        ):
            rows.extend(row for row in compare(curves_by_enrollment[cohort], cohort, calendar, label,
                                              endpoint_date=endpoint)
                        if (row["dose_num"], row["dose_den"]) == (2, 0))
    result = pd.DataFrame(rows)
    assert result.kcor.notna().all() and len(result) == 27
    result["endpoint_week_ends"] = (endpoint + pd.Timedelta(days=6)).date()
    result.to_csv(HERE / "january_2023_endpoint_checks.csv", index=False)
    result["sweep_week"] = result["calendar_week"].where(result.check.ne("same_calendar"),
                                                         result["enrollment_week"])
    print(result.pivot(index="sweep_week", columns="check", values="kcor").round(4).to_string())


if __name__ == "__main__":
    main()
