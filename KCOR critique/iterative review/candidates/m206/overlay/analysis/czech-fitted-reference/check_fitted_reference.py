"""Compare four-week and fitted baseline references at the January endpoint."""

import numpy as np
import pandas as pd

from check_enrollment_windows import HERE, refitted_curve, saved_histories


def main():
    histories = saved_histories()
    histories["Date"] = pd.to_datetime(histories.Date)
    published = pd.read_csv(HERE / "january_2023_endpoint_checks.csv")
    selected = published[published.check.isin(["fixed_endpoint_own_calendar", "same_calendar"])]
    rows = []
    for w in range(20, 29):
        rates, statuses = {}, {}
        for dose in (0, 2):
            group = histories.loc[histories.EnrollmentDate.eq(f"2021_{w}") &
                                  histories.Dose.eq(dose)].set_index("Date").sort_index()
            fitted, status, rate = refitted_curve(group, None)
            np.testing.assert_allclose(fitted, group.adj_cum_hazard, rtol=1e-7, atol=1e-10)
            assert np.isfinite(rate) and rate > 0
            rates[dose], statuses[dose] = rate, status
        fitted_ratio = rates[2] / rates[0]
        for row in selected[selected.enrollment_week.eq(w)].to_dict("records"):
            row.update(k0=rates[0], k2=rates[2], fit_status0=statuses[0], fit_status2=statuses[2],
                       fitted_reference_ratio=fitted_ratio, fitted_reference_kcor=row["endpoint_ratio"] / fitted_ratio)
            rows.append(row)
    results = pd.DataFrame(rows)
    assert len(results) == 18
    results.to_csv(HERE / "january_2023_fitted_reference_checks.csv", index=False)
    print(results[["check", "enrollment_week", "fit_status0", "fit_status2", "reference_ratio",
                   "fitted_reference_ratio", "kcor", "fitted_reference_kcor"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
