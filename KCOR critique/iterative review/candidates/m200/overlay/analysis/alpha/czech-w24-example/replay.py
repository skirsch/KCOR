"""Compare fixed alpha values using all Czech quiet windows for births 1950–1959."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.update(DATASET="Czech", KCOR_NPH_MODE="identified_only")

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CANDIDATE = HERE.parents[2]
ALPHAS = (1.0, 1.18)
ALPHA_GRID = (1.0, 1.05, 1.10, 1.18, 1.25, 1.30, 1.40, 1.50, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0)
N_DRAWS = 999
SEED = 20261130


def initialize(weeks):
    global K, time, quiet, wave, config, windows
    sys.path.insert(0, str(CANDIDATE / "code"))
    import KCOR as K
    time = np.arange(len(weeks), dtype=float)
    quiet = K._build_theta_quiet_mask(weeks, time)[0]
    marked = time[(weeks >= 202141) & (weeks <= 202212)]
    assert len(marked) == 24 and int(quiet.sum()) == 41
    wave = marked[0], marked[-1]
    config = K.get_gompertz_theta_fit_config()
    windows = [(w["start_iso"], w["end_iso"], (weeks[quiet] >= w["start_int"])
                & (weeks[quiet] <= w["end_int"]))
               for w in sorted(K.get_theta_estimation_windows(), key=lambda w: w["start_int"])]
    assert sum(int(w[2].sum()) for w in windows) == int(quiet.sum())


def fit(history, alphas=ALPHAS):
    risk, deaths = history
    hazard = K.hazard_from_mr(deaths / risk)
    rows = []
    for alpha in alphas:
        (rate, theta), diagnostics = K.fit_theta0_gompertz(
            hazard, time, quiet, config["k_anchor_weeks"], config["gamma_per_week"],
            deaths_arr=deaths, risk_arr=risk, wave=wave, alpha=alpha)
        if not diagnostics["success"]:
            raise ValueError(f"fit failed at alpha={alpha}: {diagnostics['status']}")
        np.testing.assert_array_equal(diagnostics["fit_mask_theta"], quiet)
        predicted_hazards = diagnostics["fitted_weekly_hazard"]
        expected = risk[quiet] * (-np.expm1(-predicted_hazards))
        row = {"alpha": alpha, "k": rate, "theta": theta,
               "sse": float(np.sum((hazard[quiet] - predicted_hazards)**2)),
               "residual_flag": bool(diagnostics["sampling_flag"]),
               "wave_deficits": diagnostics["nonlinear_wave_deficits"],
               "status": diagnostics["status"]}
        for start, _, mask in windows:
            row[f"fitted_deaths_{start}"] = float(expected[mask].sum())
            row[f"observed_deaths_{start}"] = int(deaths[quiet][mask].sum())
        row["fitted_deaths_total"] = float(expected.sum())
        rows.append(row)
    return rows


def histories(source, dose=0, seed=SEED):
    columns = ["YearOfBirth", "Dose", "ISOweekDied", "Alive", "Dead"]
    raw = pd.read_excel(source, sheet_name="2021_24", usecols=columns)
    raw = raw[raw.YearOfBirth.isin([1950, 1955]) & raw.Dose.eq(dose)
              & raw.ISOweekDied.between("2021-26", "2024-14")]
    counts = raw.groupby(["YearOfBirth", "ISOweekDied"])[["Alive", "Dead"]].sum()
    labels = counts.loc[1950].index
    weeks = labels.str.replace("-", "", regex=False).astype(int).to_numpy()
    dates = pd.to_datetime([f"{w//100}-W{w%100:02d}-1" for w in weeks], format="%G-W%V-%u")
    assert np.all(np.diff(dates.to_numpy("datetime64[D]")) == np.timedelta64(7, "D"))
    rng = np.random.default_rng(seed)
    observed = np.zeros((2, len(labels)), dtype=np.int64)
    draws = np.zeros((N_DRAWS, 2, len(labels)), dtype=np.int64)
    for band in (1950, 1955):
        group = counts.loc[band]
        np.testing.assert_array_equal(group.index, labels)
        risk, deaths = group.to_numpy().T
        np.testing.assert_array_equal(risk[:-1] - deaths[:-1], risk[1:])
        cells = np.r_[deaths, risk[-1] - deaths[-1]]
        assert (cells >= 0).all() and cells.sum() == risk[0]
        sampled = rng.multinomial(risk[0], cells / risk[0], size=N_DRAWS)
        observed += [risk, deaths]
        draws[:, 0] += sampled[:, ::-1].cumsum(axis=1)[:, ::-1][:, :-1]
        draws[:, 1] += sampled[:, :-1]
    return weeks, observed, draws


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-only", action="store_true", help="Reproduce the 14 point fits.")
    args = parser.parse_args()
    source = CANDIDATE / "data/Czech/KCOR_CMR.xlsx"
    weeks, observed, draws = histories(source)
    initialize(weeks)
    if args.grid_only:
        grid = pd.DataFrame(fit(observed, ALPHA_GRID))
        grid.to_csv(HERE / "alpha-grid.csv", index=False)
        print(grid.to_string(index=False))
        return
    point = pd.DataFrame(fit(observed)).set_index("alpha")
    prior = pd.read_csv(HERE / "fit-parameters.csv").set_index("alpha")
    np.testing.assert_allclose(point[["k", "theta", "sse"]], prior[["k", "theta", "sse"]],
                               rtol=1e-7, atol=1e-12)
    print(point.to_string(), flush=True)
    with ProcessPoolExecutor(max_workers=6, initializer=initialize, initargs=(weeks,)) as pool:
        rows = []
        for i, results in enumerate(pool.map(fit, draws, chunksize=8)):
            rows.extend({"draw": i, **r} for r in results)
            if (i + 1) % 200 == 0:
                print(f"Completed {i+1} of {N_DRAWS} paired refits.", flush=True)
    frame = pd.DataFrame(rows)
    assert frame.groupby("alpha").size().eq(N_DRAWS).all()
    assert np.isfinite(frame[["k", "theta", "sse"]]).all().all()
    frame.to_csv(HERE / "parameter-bootstrap-draws.csv", index=False)
    output = []
    metrics = ["k", "theta", "sse", *[f"fitted_deaths_{w[0]}" for w in windows], "fitted_deaths_total"]
    for metric in metrics:
        paired = frame.pivot(index="draw", columns="alpha", values=metric)
        for alpha in ALPHAS:
            low, high = np.quantile(paired[alpha], [.025, .975])
            output.append({"metric": metric, "fit": str(alpha), "point": point.at[alpha, metric],
                           "lower95": low, "upper95": high})
        low, high = np.quantile(paired[1.18] - paired[1.0], [.025, .975])
        output.append({"metric": metric, "fit": "1.18 minus 1.0",
                       "point": point.at[1.18, metric] - point.at[1.0, metric],
                       "lower95": low, "upper95": high})
    summary = pd.DataFrame(output)
    summary.to_csv(HERE / "parameter-bootstrap-summary.csv", index=False)
    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {"draws": N_DRAWS, "seed": SEED, "candidate": CANDIDATE.name,
                "workbook_sha256": source_hash,
                "status_counts": {str(a): frame.loc[frame.alpha.eq(a), "status"].value_counts().to_dict()
                                  for a in ALPHAS}}
    (HERE / "bootstrap-provenance.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
