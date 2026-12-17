"""Extend the Czech 1950–1959 dose-2/0 January endpoint comparison to W29–W35."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json

import bootstrap_january_references_by_age as age
from bootstrap_january_references import DRAWS, END, HERE, K, SEED, SHIFTED, np, pd
from check_enrollment_windows import refitted_curve
from audit_maximum_enrollment_span import ALLOWED, D, M, NEVER, RAW, week_number


START_WEEK = 28
WEEKS = tuple(range(START_WEEK, 36))
BIRTH_BANDS = (1950, 1955)
DOSES = (0, 2)
CHECKPOINT = HERE / "january_reference_draws_extension_1950"
POINTS = HERE / "january_2023_reference_points_extension_1950.csv"
EXISTING = HERE / "january_2023_reference_intervals_by_age_1950.csv"
COMBINED = HERE / "january_2023_reference_intervals_W20_W35_1950.csv"
REPORT = COMBINED.with_suffix(".md")
DATE_GRID = pd.date_range("2021-07-12", "2030-12-31", freq="W-MON")
DEATH_WEEKS = DATE_GRID.strftime("%G%V").to_numpy(dtype=np.int32)


def build_histories():
    """Reconstruct each birth-band/dose risk set from its frozen membership."""
    entrants = np.zeros((len(WEEKS), len(DOSES), len(BIRTH_BANDS)), dtype=np.int64)
    deaths = np.zeros((*entrants.shape, len(DATE_GRID)), dtype=np.int64)
    fields = ["Infekce", "RokNarozeni", "DatumUmrtiLPZ", *D, *M]
    for chunk in pd.read_csv(RAW, usecols=fields, dtype="str", chunksize=500_000):
        keep = chunk.RokNarozeni.isin(["1950-1954", "1955-1959"])
        chunk = chunk.loc[keep]
        keep = chunk.Infekce.fillna("0").astype(int).le(1)
        for col in M:
            keep &= chunk[col].isna() | chunk[col].isin(ALLOWED)
        chunk = chunk.loc[keep]
        source_band = chunk.RokNarozeni.eq("1955-1959").to_numpy(dtype=np.int64)
        death = week_number(chunk.DatumUmrtiLPZ.str.replace(r"[^0-9-]", "", regex=True))
        first, second, *later = (week_number(chunk[col]) for col in D)
        third_plus = np.minimum.reduce(later)
        valid = (first == NEVER) | (death == NEVER) | (first <= death)
        for index, week in enumerate(WEEKS):
            entry = 202100 + week
            at_risk = valid & (death >= entry)
            dose0 = (first >= entry) & (second >= entry) & (third_plus >= entry)
            dose2 = (second < entry) & (third_plus >= entry)
            for dose_index, dose_mask in enumerate((dose0, dose2)):
                entered = at_risk & dose_mask
                entrants[index, dose_index] += np.bincount(source_band[entered], minlength=len(BIRTH_BANDS))
                died = entered & (death != NEVER)
                week_index = np.searchsorted(DEATH_WEEKS, death[died])
                assert (week_index < len(DATE_GRID)).all()
                assert np.array_equal(DEATH_WEEKS[week_index], death[died])
                np.add.at(deaths[index, dose_index], (source_band[died], week_index), 1)
    return entrants, deaths


def archived_histories(path, week):
    frame = pd.read_excel(path, sheet_name=f"2021_{week}",
                          usecols=["DateDied", "YearOfBirth", "Dose", "Alive", "Dead"])
    frame["DateDied"] = pd.to_datetime(frame["DateDied"])
    start = pd.Timestamp.fromisocalendar(2021, week, 1)
    frame = frame.loc[frame.Dose.isin(DOSES) & frame.YearOfBirth.isin(BIRTH_BANDS) & frame.DateDied.ge(start)]
    dates = pd.DatetimeIndex(sorted(frame.DateDied.unique()))
    index = pd.MultiIndex.from_product([DOSES, BIRTH_BANDS, dates])
    counts = frame.groupby(["Dose", "YearOfBirth", "DateDied"])[["Alive", "Dead"]].sum().reindex(index)
    assert counts.notna().all().all()
    return dates, counts.to_numpy(dtype=np.int64).reshape(2, 2, len(dates), 2)


def get_histories(entrants, deaths, week, last_date):
    start = pd.Timestamp.fromisocalendar(2021, week, 1)
    dates = pd.date_range(start, last_date, freq="W-MON")
    index = WEEKS.index(week)
    selected = DATE_GRID.get_indexer(dates)
    assert (selected >= 0).all() and END in dates
    death_counts = deaths[index][:, :, selected]
    start_risk = entrants[index][..., None]
    removed = np.cumsum(death_counts, axis=-1) - death_counts
    risks = start_risk - removed
    assert (risks >= death_counts).all()
    return dates, np.stack([risks, death_counts], axis=-1)


def check_audit(week, count):
    registry = pd.read_csv(HERE / "maximum-enrollment-span-cohort-counts.csv")
    rows = registry.loc[registry.enrollment_week.eq(week) & registry.age_group.eq("1950")].sort_values("dose")
    np.testing.assert_array_equal(count[:, :, 0, 0].sum(axis=1), rows.entry_population)
    reference = count[:, :, K.DYNAMIC_HVE_SKIP_WEEKS:K.KCOR_NORMALIZATION_WEEKS_EFFECTIVE + 1]
    np.testing.assert_array_equal(reference[..., 1].sum(axis=(1, 2)), rows.reference_deaths)
    np.testing.assert_array_equal(reference[..., 0].sum(axis=(1, 2)), rows.reference_person_weeks)


def get_points(week, dates, counts):
    pairs = [refitted_curve(pd.DataFrame(block, columns=["Alive", "Dead"], index=dates), omit=None)
             for block in counts.sum(axis=1)]
    (curve0, status0, k0), (curve2, status2, k2) = pairs
    i = K.KCOR_NORMALIZATION_WEEKS_EFFECTIVE
    endpoint_ratio = K._finite_hazard_ratio(curve2.loc[END], curve0.loc[END])
    observed_anchor = K._finite_hazard_ratio(curve2.iloc[i], curve0.iloc[i])
    fitted_anchor = K._finite_hazard_ratio(k2, k0)
    return dict(enrollment_week=week, year_of_birth=1950, endpoint_ratio=endpoint_ratio,
                reference_ratio=observed_anchor, fitted_reference_ratio=fitted_anchor,
                kcor=K._finite_hazard_ratio(endpoint_ratio, observed_anchor),
                fitted_reference_kcor=K._finite_hazard_ratio(endpoint_ratio, fitted_anchor),
                k0=k0, k2=k2, status0=status0, status2=status2)


def fit_week(week, dates, counts):
    """Run the same joint fit and interval calculation as the earlier sweep."""
    age.CHECKPOINT = CHECKPOINT
    draws = np.zeros((DRAWS, 2, len(dates), 2), dtype=np.int64)
    for dose_index, dose in enumerate(DOSES):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, week, dose]))
        for band in counts[dose_index]:
            risk, death = band.T
            np.testing.assert_array_equal(risk[:-1] - death[:-1], risk[1:])
            cells = np.r_[death, risk[-1] - death[-1]]
            size = int(cells.sum())
            assert size > 0 and size == risk[0]
            sampled = rng.multinomial(size, cells / size, size=DRAWS)
            draws[:, dose_index, :, 0] += sampled[:, ::-1].cumsum(axis=1)[:, ::-1][:, :-1]
            draws[:, dose_index, :, 1] += sampled[:, :-1]
    result = age.calculate_group(dates, draws, counts.sum(axis=1), week, 1950)
    print(f"W{week}: {DRAWS} paired refits complete.", flush=True)
    return result


def table_row(row):
    key = "kcor"
    fitted = "fitted_reference_kcor"

    def cell(metric, anchor):
        return f"{row[metric]:.3f} [{row[f'{metric}_low95']:.3f}, {row[f'{metric}_high95']:.3f}] ({row[anchor]:.3f})"

    return f"| W{row.enrollment_week} ({row.enrollment_monday}) | {cell(key, 'reference_ratio')} | {cell(fitted, 'fitted_reference_ratio')} |"


def write_report(results, existing):
    results["archived_row_available"] = False
    existing = existing.rename(columns={"KCOR": "archive_kcor", "KCOR_unanchored": "archive_endpoint_ratio",
                                        "anchor_ratio": "archive_reference_ratio"})
    combined = pd.concat([existing, results], ignore_index=True).sort_values("enrollment_week")
    assert combined.enrollment_week.tolist() == list(range(20, 36))
    combined.insert(1, "enrollment_monday", [pd.Timestamp.fromisocalendar(2021, int(week), 1).date().isoformat()
                                            for week in combined.enrollment_week])
    combined.to_csv(COMBINED, index=False)
    lines = ["# Czech births 1950–1959, dose 2 versus dose 0", "",
             "Each result gives KCOR [pointwise 95% person-bootstrap interval] (anchor ratio) at the common January 1, 2023 endpoint. The two methods use the same adjusted endpoint ratio. Each enrollment uses the same 999 individual-history draws for both anchors, resampled within enrollment dose and source birth band with joint baseline and frailty refitting. Enrollments share participants.", "",
             "W20–W28 reproduce the archived comparison. W29–W35 add weekly enrollments using the same registry inclusion rule, two-week stabilization skip, quiet windows and proportional KCOR. W24–W31 have all four early weeks inside the designated 2021 quiet window. W32–W35 extend into its autumn shoulder before the configured wave start.", "",
             "The reconstructed weekly numbers at risk and deaths matched both original source birth bands and both dose groups in the archived W28 and W30 CMR histories. W28 also reproduced both archived KCOR anchors and estimates.", "",
             "| Enrollment | KCOR with four-week anchor | KCOR with fitted k₂/k₀ anchor |",
             "|---|---:|---:|", *(table_row(row) for _, row in combined.iterrows()), "",
             f"The dose-2 point fit triggered the residual screen in every added week. In W29–W35, the screen flagged one or both doses in {results.residual_flagged_draws.min()}–{results.residual_flagged_draws.max()} of {DRAWS} draws per enrollment. All refits returned an OK fit status. The intervals describe sampling variation under the fitted model.", "",
             "[Full precision and diagnostics](january_2023_reference_intervals_W20_W35_1950.csv) · [Reproduction script](bootstrap_january_enrollment_extension_1950.py) · [Enrollment span audit](maximum-enrollment-span-cohort-counts.csv)", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    CHECKPOINT.mkdir(exist_ok=True)
    paths = (RAW, SHIFTED, EXISTING, HERE / "bootstrap_january_references_by_age.py", HERE / "code/KCOR.py",
             HERE / "data/Czech/Czech.yaml", HERE / "audit_maximum_enrollment_span.py")
    hashes = {}
    for path in paths:
        with path.open("rb") as source:
            hashes[path.name] = hashlib.file_digest(source, "sha256").hexdigest()
    manifest = CHECKPOINT / "settings.json"
    settings = dict(draws=DRAWS, seed=SEED, sources=hashes)
    if manifest.exists():
        assert settings == json.loads(manifest.read_text(encoding="utf-8"))
    else:
        manifest.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    cache = CHECKPOINT / "registry_histories.npz"
    if cache.exists():
        with np.load(cache) as data:
            entrants, deaths = data["entrants"], data["deaths"]
    else:
        print("Rebuilding exact frozen cohorts from the Czech registry archive.", flush=True)
        entrants, deaths = build_histories()
        np.savez_compressed(cache, entrants=entrants, deaths=deaths)
    old_dates, old_counts = archived_histories(SHIFTED, 28)
    dates28, counts28 = get_histories(entrants, deaths, 28, old_dates[-1])
    np.testing.assert_array_equal(dates28, old_dates)
    np.testing.assert_array_equal(counts28, old_counts)
    existing = pd.read_csv(EXISTING)
    points = pd.DataFrame(get_points(week, *get_histories(entrants, deaths, week, old_dates[-1])) for week in WEEKS)
    metrics = ["endpoint_ratio", "reference_ratio", "fitted_reference_ratio", "kcor", "fitted_reference_kcor", "k0", "k2"]
    np.testing.assert_allclose(points.loc[points.enrollment_week.eq(28), metrics].to_numpy(float),
                               existing.loc[existing.enrollment_week.eq(28), metrics].to_numpy(float),
                               rtol=1e-7, atol=1e-10)
    histories = {week: get_histories(entrants, deaths, week, old_dates[-1]) for week in WEEKS}
    for week, (_, counts) in histories.items():
        check_audit(week, counts)
    points.loc[points.enrollment_week.gt(28)].to_csv(POINTS, index=False)
    print(f"Verified exact W28 weekly histories and reproduced archived points through {old_dates[-1].date()}. "
          f"W29–W35 points are in {POINTS.name}. Starting bootstrap.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(fit_week, week, *histories[week]) for week in WEEKS if week > 28]
        results = pd.DataFrame(task.result() for task in as_completed(tasks))
    results = results.sort_values("enrollment_week")
    np.testing.assert_allclose(results[metrics], points.loc[points.enrollment_week.gt(28), metrics], rtol=1e-7, atol=1e-10)
    assert results["kcor_valid_draws"].eq(DRAWS).all() and results["fitted_reference_kcor_valid_draws"].eq(DRAWS).all()
    write_report(results, existing)
    print(f"Saved the 16 enrollments in {COMBINED.name} and {REPORT.name}.", flush=True)


if __name__ == "__main__":
    main()
