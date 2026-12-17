"""Matched bootstrap of the archived Czech 2/0 reference comparison by birth decade."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import json

from bootstrap_january_references import DRAWS, END, HERE, K, ORIGINAL, SEED, SHIFTED, np, pd


GROUPS = (-2, -60, *range(1920, 2010, 10))
CHECKPOINT = HERE / "january_reference_draws_by_age"
SUMMARY = HERE / "january_2023_reference_intervals_by_age.csv"
REPORT = HERE / "january_2023_reference_intervals_by_age.md"
ARCHIVED = (
    (HERE.parent / "czech-before-after-m185/revised.xlsx", (20, 24)),
    (HERE / "KCOR_shift_points.xlsx", (21, 22, 23, 25, 26, 27, 28)),
)


def aggregate_histories(enrollment, groups):
    source = ORIGINAL if enrollment in (20, 24) else SHIFTED
    frame = pd.read_excel(source, sheet_name=f"2021_{enrollment}",
                          usecols=["DateDied", "YearOfBirth", "Dose", "Alive", "Dead"])
    frame["DateDied"] = pd.to_datetime(frame.DateDied)
    start = pd.Timestamp.fromisocalendar(2021, enrollment, 1)
    frame = frame.loc[frame.Dose.isin([0, 2]) & frame.DateDied.ge(start)]
    dates = pd.DatetimeIndex(sorted(frame.DateDied.unique()))
    assert dates[0] == start and END in dates
    assert np.all(np.diff(dates.to_numpy()) == np.timedelta64(7, "D"))
    observed = {group: np.zeros((2, len(dates), 2), dtype=np.int64) for group in GROUPS}
    draws = {group: np.zeros((DRAWS, 2, len(dates), 2), dtype=np.int64) for group in groups if group != -2}
    for dose_index, dose in enumerate((0, 2)):
        block = frame.loc[frame.Dose.eq(dose)]
        eligible = block.YearOfBirth.gt(0) | block.YearOfBirth.eq(-1)
        bands = block.loc[eligible].groupby(["YearOfBirth", "DateDied"])[["Alive", "Dead"]].sum()
        rng = np.random.default_rng(np.random.SeedSequence([SEED, enrollment, dose]))
        for age, band in bands.groupby(level=0):
            values = band.droplevel(0).reindex(dates).to_numpy()
            assert np.isfinite(values).all() and np.array_equal(values, values.astype(np.int64))
            values = values.astype(np.int64)
            risk, deaths = values.T
            np.testing.assert_array_equal(risk[:-1] - deaths[:-1], risk[1:])
            cells = np.r_[deaths, risk[-1] - deaths[-1]]
            assert np.all(cells >= 0) and cells.sum() == risk[0]
            size = int(cells.sum())
            sampled = rng.multinomial(size, cells / size, size=DRAWS) if size else None
            observed[-2][dose_index] += values
            targets = []
            if age > 0:
                targets.append((int(age) // 10) * 10)
            if age >= 1960:
                targets.append(-60)
            for group in targets:
                observed[group][dose_index] += values
                if sampled is not None and group in draws:
                    draws[group][:, dose_index, :, 0] += sampled[:, ::-1].cumsum(axis=1)[:, ::-1][:, :-1]
                    draws[group][:, dose_index, :, 1] += sampled[:, :-1]
        for group in (-2, -60):
            matching = block.YearOfBirth.eq(group)
            if matching.any():
                supplied = block.loc[matching].groupby("DateDied")[["Alive", "Dead"]].sum().reindex(dates)
                np.testing.assert_array_equal(observed[group][dose_index], supplied.to_numpy())
    return dates, observed, draws


def calculate_group(dates, histories, observed, enrollment, group):
    weeks = np.arange(len(dates), dtype=float)
    iso = dates.strftime("%G%V").astype(int).to_numpy()
    quiet = K._build_theta_quiet_mask(iso, weeks)[0]
    config = K.get_gompertz_theta_fit_config()
    guard = K.get_theta_degenerate_fit_config()
    skip = K.DYNAMIC_HVE_SKIP_WEEKS
    reference = K.KCOR_NORMALIZATION_WEEKS_EFFECTIVE
    endpoint = dates.get_loc(END)

    def fit(counts):
        risk, deaths = counts.T
        if not risk[0]:
            return np.nan, np.nan, np.nan, "risk_set_exhausted", False
        mortality = np.divide(deaths, risk, out=np.zeros_like(weeks), where=risk > 0)
        h = np.where(weeks >= skip, K.hazard_from_mr(mortality), 0.)
        (rate, variance), diag = K.fit_theta0_gompertz(
            h, weeks - skip, quiet, config["k_anchor_weeks"], config["gamma_per_week"],
            deaths_arr=deaths, risk_arr=risk)
        variance = variance if diag["success"] and np.isfinite(variance) and variance >= 0 else 0.
        variance = K._apply_theta_degenerate_guard(variance, guard)[0]
        h[risk <= 0] = np.nan
        cumulative = K.invert_gamma_frailty(np.cumsum(h), variance)
        reliable_rate = (diag["success"] and diag["status"] != "insufficient_deaths"
                         and np.isfinite(rate) and rate > 0)
        return (cumulative[reference], cumulative[endpoint], rate if reliable_rate else np.nan,
                diag["status"], bool(diag.get("sampling_flag", False)))

    def paired(counts):
        ref0, end0, k0, status0, flag0 = fit(counts[0])
        ref2, end2, k2, status2, flag2 = fit(counts[1])
        # A positive denominator is required even when the endpoint ratio is zero.
        ref_ratio = K._finite_hazard_ratio(ref2, ref0)
        end_ratio = K._finite_hazard_ratio(end2, end0)
        fitted_ratio = K._finite_hazard_ratio(k2, k0)
        return dict(endpoint_ratio=end_ratio, reference_ratio=ref_ratio, fitted_reference_ratio=fitted_ratio,
                    kcor=K._finite_hazard_ratio(end_ratio, ref_ratio),
                    fitted_reference_kcor=K._finite_hazard_ratio(end_ratio, fitted_ratio),
                    k0=k0, k2=k2, status0=status0, status2=status2, residual0=flag0, residual2=flag2)

    point = paired(observed)
    if group == -2:
        cached = HERE / "january_reference_draws" / f"W{enrollment}.csv"
        draws = pd.read_csv(cached)
        source = pd.read_csv(HERE / "january_2023_fitted_reference_checks.csv")
        record = source.loc[source.check.eq("fixed_endpoint_own_calendar") &
                            source.enrollment_week.eq(enrollment)].iloc[0]
        fields = ["endpoint_ratio", "reference_ratio", "fitted_reference_ratio", "kcor",
                  "fitted_reference_kcor", "k0", "k2"]
        np.testing.assert_allclose([point[field] for field in fields], record[fields].to_numpy(float),
                                   rtol=1e-7, atol=1e-10)
    else:
        checkpoint = CHECKPOINT / f"W{enrollment}-{group}.csv"
        if checkpoint.exists():
            draws = pd.read_csv(checkpoint)
        else:
            draws = pd.DataFrame.from_records(paired(draw) for draw in histories)
            draws.insert(0, "draw", np.arange(DRAWS))
            temp = checkpoint.with_suffix(".tmp")
            draws.to_csv(temp, index=False)
            temp.replace(checkpoint)
    assert list(draws.draw) == list(range(DRAWS))
    row = dict(enrollment_week=enrollment, year_of_birth=group, **point)
    for metric in ("kcor", "fitted_reference_kcor"):
        values = draws[metric].to_numpy()
        complete = np.isfinite(values).all() and np.isfinite(point[metric])
        lower, upper = np.quantile(values, [.025, .975]) if complete else (np.nan, np.nan)
        row.update({f"{metric}_low95": lower, f"{metric}_high95": upper,
                    f"{metric}_valid_draws": int(np.isfinite(values).sum())})
    row["residual_flagged_draws"] = int((draws.residual0 | draws.residual2).sum())
    row["non_ok_fit_draws"] = int((draws.status0.ne("ok") | draws.status2.ne("ok")).sum())
    return row


def run_enrollment(enrollment, groups):
    dates, observed, draws = aggregate_histories(enrollment, groups)
    print(f"W{enrollment}: source histories and supplied aggregate counts verified.", flush=True)
    rows = []
    for group in groups:
        rows.append(calculate_group(dates, draws.get(group), observed[group], enrollment, group))
        print(f"W{enrollment}, {group}: {DRAWS} draws summarized.", flush=True)
    output = enrollment_summary(enrollment, groups)
    temporary = output.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(output)
    return enrollment


def load_archived_endpoint():
    columns = ["EnrollmentDate", "YearOfBirth", "Date", "Dose_num", "Dose_den",
               "KCOR", "KCOR_unanchored", "anchor_ratio"]
    points = []
    for path, weeks in ARCHIVED:
        frame = pd.read_excel(path, sheet_name="dose_pairs", usecols=columns)
        mask = (frame.EnrollmentDate.isin([f"2021_{week}" for week in weeks]) &
                frame.YearOfBirth.isin(GROUPS) & pd.to_datetime(frame.Date).eq(END) &
                frame.Dose_num.eq(2) & frame.Dose_den.eq(0))
        frame = frame.loc[mask].copy()
        frame["enrollment_week"] = frame.EnrollmentDate.str[-2:].astype(int)
        points.append(frame)
    result = pd.concat(points).rename(columns={"YearOfBirth": "year_of_birth"})
    assert not result.duplicated(["enrollment_week", "year_of_birth"]).any()
    return result[["enrollment_week", "year_of_birth", "KCOR", "KCOR_unanchored", "anchor_ratio"]].rename(
        columns={"KCOR": "archived_kcor", "KCOR_unanchored": "archived_endpoint_ratio",
                 "anchor_ratio": "archived_reference_ratio"})


def write_report(table, groups, destination, summary):
    def cell(row, metric, reference):
        value, lower, upper, anchor = (getattr(row, key) for key in
                                       (metric, f"{metric}_low95", f"{metric}_high95", reference))
        if not np.isfinite(value):
            return "Unavailable"
        interval = f"[{lower:.3f}, {upper:.3f}]" if np.isfinite(lower) else "[interval unavailable]"
        return f"{value:.3f} {interval} ({anchor:.3f})"

    lines = ["# Czech dose 2 vs dose 0 at the January 1, 2023 endpoint", "",
             "Each cell gives KCOR [pointwise 95% bootstrap interval] (anchor ratio). "
             "Both estimates use the same adjusted endpoint ratio. The second column uses the observed "
             "four-week anchor and the third uses the fitted Gompertz baseline ratio.", "",
             "Each pair uses the same 999 person-bootstrap draws within an enrollment. The resampling unit "
             "is the person's reconstructed event history, sampled within source birth band and dose. "
             "The same sampled counts contribute to overlapping populations in a given enrollment. "
             "The two-week skip, configured quiet windows and ordinary proportional fitter match the archived sweep. "
             "The all-ages population includes unknown birth year. Intervals are conditional on the fitter and are "
             "pointwise within enrollments, which share participants.", "",
             "The ordinary frailty fallback is retained. The fitted reference requires a positive joint baseline "
             "rate in both doses. An undefined point or incomplete set of valid draws leaves the percentile "
             "interval unavailable. Fit statuses and residual counts remain in the CSV.", "",
             f"[Full precision and diagnostics]({summary.name}) · "
             "[Reproduction script](bootstrap_january_references_by_age.py)", ""]
    for group in groups:
        label = {-2: "All ages", -60: "Born 1960 or later"}.get(group, f"Birth years {group}–{group + 9}")
        lines.extend([f"## {label}", "",
                      "| 2021 enrollment | KCOR with four-week anchor | KCOR with fitted k₂/k₀ reference |",
                      "|---|---:|---:|"])
        for row in table.loc[table.year_of_birth.eq(group)].itertuples(index=False):
            original = cell(row, "kcor", "reference_ratio")
            fitted = cell(row, "fitted_reference_kcor", "fitted_reference_ratio")
            lines.append(f"| W{row.enrollment_week} | {original} | {fitted} |")
        lines.append("")
    destination.write_text("\n".join(lines), encoding="utf-8")


def group_suffix(groups):
    return "" if groups == GROUPS else "_" + "_".join(str(group) for group in groups)


def enrollment_summary(enrollment, groups):
    return CHECKPOINT / f"W{enrollment}-summary{group_suffix(groups)}.csv"


def verify_and_write(groups):
    table = pd.concat([pd.read_csv(enrollment_summary(week, groups)) for week in range(20, 29)])
    assert len(table) == 9 * len(groups)
    recorded = load_archived_endpoint()
    table = table.merge(recorded, on=["enrollment_week", "year_of_birth"], how="left", indicator=True,
                        validate="one_to_one")
    for point, archived in (("kcor", "archived_kcor"), ("endpoint_ratio", "archived_endpoint_ratio"),
                            ("reference_ratio", "archived_reference_ratio")):
        expected = table[archived].notna()
        np.testing.assert_allclose(table.loc[expected, point], table.loc[expected, archived], rtol=1e-7, atol=1e-10)
        print(f"Verified {expected.sum()} archived values for {point}.", flush=True)
    table["archived_row_available"] = table.pop("_merge").eq("both")
    if -2 in groups:
        old = pd.read_csv(HERE / "january_2023_reference_intervals.csv").set_index("enrollment_week")
        all_ages = table.loc[table.year_of_birth.eq(-2)].set_index("enrollment_week")
        for metric in ("kcor", "kcor_low95", "kcor_high95", "fitted_reference_kcor",
                       "fitted_reference_kcor_low95", "fitted_reference_kcor_high95"):
            np.testing.assert_allclose(all_ages[metric], old[metric], rtol=1e-7, atol=1e-10)
    summary = SUMMARY.with_stem(SUMMARY.stem + group_suffix(groups))
    report = REPORT.with_stem(REPORT.stem + group_suffix(groups))
    table.to_csv(summary, index=False)
    write_report(table, groups, report, summary)
    print(f"Saved {len(table)} comparisons to {summary.name} and {report.name}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--groups", nargs="+", type=int, choices=GROUPS, default=GROUPS)
    args = parser.parse_args()
    groups = tuple(args.groups)
    if len(groups) != len(set(groups)):
        parser.error("Repeat each group at most once.")
    CHECKPOINT.mkdir(exist_ok=True)
    inputs = (ORIGINAL, SHIFTED, HERE / "code/KCOR.py", HERE / "data/Czech/Czech.yaml",
              HERE / "january_2023_fitted_reference_checks.csv",
              *(path for path, _ in ARCHIVED))
    hashes = {}
    for path in inputs:
        with path.open("rb") as stream:
            hashes[str(path.relative_to(HERE.parents[1]))] = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = dict(seed=SEED, draws=DRAWS, endpoint=str((END + pd.Timedelta(days=6)).date()), inputs=hashes)
    manifest = CHECKPOINT / "settings.json"
    if manifest.is_file():
        assert json.loads(manifest.read_text(encoding="utf-8")) == settings
    else:
        manifest.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    pending = [week for week in range(20, 29) if not enrollment_summary(week, groups).is_file()]
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = [pool.submit(run_enrollment, week, groups) for week in pending]
            for task in as_completed(tasks):
                print(f"W{task.result()}: all groups complete.", flush=True)
    verify_and_write(groups)


if __name__ == "__main__":
    main()
