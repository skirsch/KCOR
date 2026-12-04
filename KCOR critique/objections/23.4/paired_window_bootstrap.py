"""Replay the published S6 all-ages draws with one quiet window omitted."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DEFAULT_CANDIDATE = HERE.parents[2] / "work/kcor-review-candidates/m188"
FIRST_WEEK, LAST_WEEK = 202124, 202416
OMITTED = (202319, 202340)
DOSES = (0, 2)
SEED = 20261126
N_DRAWS = 999


def initialize(candidate, weeks):
    global replay, fitter, full_windows, shorter_windows
    path = candidate / "analysis/solver_scaling/s6_replay.py"
    spec = importlib.util.spec_from_file_location("s6_replay", path)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    replay.initialize(candidate, weeks)
    fitter = replay.precision.K
    full_windows = fitter.get_theta_estimation_windows()
    shorter_windows = [window for window in full_windows
                       if (window["start_int"], window["end_int"]) != OMITTED]
    if len(full_windows) != len(shorter_windows) + 1:
        raise ValueError("Expected exactly one configured 2023 quiet window to omit")


def cohort_draws(source, raw=None, *, known_age_only=False):
    if raw is None:
        raw = pd.read_excel(source, sheet_name="2021_24",
                            usecols=["YearOfBirth", "Dose", "ISOweekDied", "Alive", "Dead"])
    else:
        raw = raw.copy()
    raw["week"] = raw.ISOweekDied.astype(str).str.replace("-", "", regex=False).str[:6].astype(int)
    raw = raw[raw.Dose.isin(DOSES) & raw.week.between(FIRST_WEEK, LAST_WEEK)]
    grouped = raw.groupby(["YearOfBirth", "Dose", "week"])[["Alive", "Dead"]].sum()
    weeks = grouped.index.get_level_values("week").unique().sort_values().to_numpy()
    assert len(weeks) == 149

    # Preserve the publication runner's order and one shared RNG across strata.
    groups = grouped.groupby(level=["YearOfBirth", "Dose"])
    first = [(year, dose) for dose in DOSES for year in (1975, 1980)]
    strata = first + [key for key, _ in groups if (key[0] > 0 or key[0] == -1) and key not in first]
    rng = np.random.default_rng(SEED)
    observed = np.zeros((len(DOSES), 2, len(weeks)), dtype=np.int64)
    draws = np.zeros((N_DRAWS, len(DOSES), 2, len(weeks)), dtype=np.int64)
    for year, dose in strata:
        history = grouped.loc[(year, dose)]
        np.testing.assert_array_equal(history.index, weeks)
        values = history.to_numpy()
        risk, deaths = values.T.astype(np.int64)
        np.testing.assert_array_equal(values, np.column_stack([risk, deaths]))
        np.testing.assert_array_equal(risk[:-1] - deaths[:-1], risk[1:])
        cells = np.r_[deaths, risk[-1] - deaths[-1]]
        assert cells.sum() == risk[0] and (cells >= 0).all()
        col = DOSES.index(dose)
        if risk[0]:
            sample = rng.multinomial(risk[0], cells / risk[0], size=N_DRAWS)
        if known_age_only and year == -1:
            continue
        observed[col] += [risk, deaths]
        if risk[0]:
            draws[:, col, 0] += sample[:, ::-1].cumsum(axis=1)[:, ::-1][:, :-1]
            draws[:, col, 1] += sample[:, :-1]

    for col, dose in enumerate(DOSES):
        total = grouped.loc[(-2, dose)]
        if known_age_only and (-1, dose) in grouped.index.droplevel("week"):
            total = total - grouped.loc[(-1, dose)]
        np.testing.assert_array_equal(observed[col], total.to_numpy().T)
    assert (draws[:, :, 0] > 0).all()
    return weeks, observed, draws


def estimate(counts):
    result = {}
    try:
        for mode, windows in (("full", full_windows), ("omitted", shorter_windows)):
            fitter._DATASET_THETA_ESTIMATION_WINDOWS_CACHE = windows
            arms = [replay.estimate(arm) for arm in counts]
            for dose, arm in zip(DOSES, arms):
                for field in ("theta", "status", "residual_flag", "upper_bound"):
                    result[f"{mode}_{field}{dose}"] = arm[field]
                mask = np.asarray(arm["fit_mask"], dtype=bool)
                if mode == "omitted":
                    in_window = (replay.precision.WEEKS >= OMITTED[0]) & (replay.precision.WEEKS <= OMITTED[1])
                    assert not mask[in_window].any()
                result[f"{mode}_fit_weeks{dose}"] = int(mask.sum())
            result[mode] = arms[1]["growth"] / arms[0]["growth"]
    finally:
        fitter._DATASET_THETA_ESTIMATION_WINDOWS_CACHE = full_windows
    result["difference"] = result["omitted"] - result["full"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    source = candidate / "data/Czech/KCOR_CMR.xlsx"
    weeks, observed, draws = cohort_draws(source)
    initialize(candidate, weeks)
    point = estimate(observed)
    archived = pd.read_csv(candidate / "analysis/gap_assessment/s6/s6-all-window-draws.csv")
    archived = archived.loc[archived.birth_band.eq(-2)].set_index("draw").sort_index()
    np.testing.assert_array_equal(archived.index, np.arange(N_DRAWS))
    saved_points = pd.read_csv(candidate / "analysis/s6/window-omission-detail.csv", keep_default_na=False)
    saved_points = saved_points[saved_points.birth_band.eq(-2)].set_index("omitted")
    for mode, label in (("full", "None"), ("omitted", str(OMITTED))):
        np.testing.assert_allclose(point[mode], saved_points.at[label, "kcor"], atol=1e-8, rtol=0)
    print("Observed pair reproduced.", point["full"], point["omitted"], flush=True)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(candidate, weeks)) as pool:
        rows = []
        for draw, row in enumerate(pool.map(estimate, draws, chunksize=8)):
            rows.append({"draw": draw, **row})
            if (draw + 1) % 200 == 0:
                print(f"Completed {draw+1} of {N_DRAWS} matched draws.", flush=True)
    frame = pd.DataFrame(rows)
    assert len(frame) == N_DRAWS and np.isfinite(frame[["full", "omitted", "difference"]]).all().all()
    np.testing.assert_allclose(frame.full, archived.kcor, atol=5e-7, rtol=0)
    max_difference = float(np.max(np.abs(frame.full.to_numpy() - archived.kcor.to_numpy())))
    summary = {
        "candidate": candidate.name, "enrollment": "2021-W24", "endpoint": "2024-W16",
        "draws": N_DRAWS, "seed": SEED, "omitted": ["2023-W19", "2023-W40"],
        "difference": "omitted minus full",
        "max_absolute_difference_from_archived_full_draws": max_difference,
        "results": {mode: {"point": point[mode],
                           "percentiles_2.5_50_97.5": np.percentile(frame[mode], [2.5, 50, 97.5]).tolist()}
                    for mode in ("full", "omitted", "difference")},
        "point_diagnostics": point,
        "diagnostics": {mode: {str(dose): {
            "status_counts": frame[f"{mode}_status{dose}"].value_counts().to_dict(),
            "residual_flagged": int(frame[f"{mode}_residual_flag{dose}"].sum()),
            "upper_bound": int(frame[f"{mode}_upper_bound{dose}"].sum())}
            for dose in DOSES} for mode in ("full", "omitted")},
    }
    with source.open("rb") as stream:
        summary["workbook_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output / "paired_window_draws.csv", index=False)
    (args.output / "paired_window_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
