"""Recompute the historical Czech wave sensitivity with the early-calibrated fitter."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

import replay
from contrast_intervals import initialize, normalized_growth

ALPHAS = (1., 1.05, 1.10, 1.15, 1.18, 1.20, 1.25, 1.30, 1.35, 1.40)
BOOTSTRAP_ALPHAS = (1., 1.18)
OUTPUT = replay.HERE / "current"

def enrollment_histories(source, draws):
    """Resample within enrollment birth-band/dose strata, then apply the skip."""
    columns = ["YearOfBirth", "Dose", "ISOweekDied", "Alive", "Dead"]
    raw = pd.read_excel(source, sheet_name="2021_24", usecols=columns)
    raw = raw[raw.YearOfBirth.isin([1950, 1955]) & raw.Dose.isin([0, 2])
              & raw.ISOweekDied.between("2021-24", "2024-14")]
    counts = raw.groupby(["Dose", "YearOfBirth", "ISOweekDied"])[["Alive", "Dead"]].sum()
    labels = counts.loc[0, 1950].index
    weeks = labels.str.replace("-", "", regex=False).astype(int).to_numpy()
    dates = pd.to_datetime([f"{w//100}-W{w%100:02d}-1" for w in weeks],
                           format="%G-W%V-%u")
    assert np.all(np.diff(dates.to_numpy("datetime64[D]")) == np.timedelta64(7, "D"))
    skip = 2
    np.testing.assert_array_equal(weeks[:skip+1], [202124, 202125, 202126])
    histories, samples, audit = {}, {}, []
    for dose, seed in ((0, replay.SEED), (2, replay.SEED+1)):
        rng = np.random.default_rng(seed)
        observed = np.zeros((2, len(labels)), dtype=np.int64)
        sampled = np.zeros((draws, 2, len(labels)), dtype=np.int64)
        for band in (1950, 1955):
            group = counts.loc[dose, band]
            np.testing.assert_array_equal(group.index, labels)
            risk, deaths = group.to_numpy().T
            np.testing.assert_array_equal(risk[:-1] - deaths[:-1], risk[1:])
            cells = np.r_[deaths, risk[-1] - deaths[-1]]
            assert (cells >= 0).all() and cells.sum() == risk[0]
            events = rng.multinomial(risk[0], cells / risk[0], size=draws)
            at_risk = events[:, ::-1].cumsum(axis=1)[:, ::-1][:, :-1]
            assert np.all(at_risk[:, 0] == risk[0])
            np.testing.assert_array_equal(at_risk[:, :-1] - events[:, :-2], at_risk[:, 1:])
            observed += [risk, deaths]
            sampled[:, 0] += at_risk
            sampled[:, 1] += events[:, :-1]
            audit.append(dict(dose=dose, birth_band=band, enrollment=int(risk[0]),
                              skip_deaths=int(deaths[:skip].sum()),
                              observed_post_skip=int(risk[skip]),
                              sampled_post_skip_min=int(at_risk[:, skip].min()),
                              sampled_post_skip_max=int(at_risk[:, skip].max()),
                              sampled_post_skip_sd=float(at_risk[:, skip].std(ddof=1)) if draws > 1 else None))
        histories[dose] = observed[:, skip:]
        samples[dose] = sampled[:, :, skip:]
    return weeks[skip:], histories, samples, audit


def fit(history, alpha):
    K = replay.K
    risk, deaths = history
    hazard = K.hazard_from_mr(deaths / risk)
    ((k, theta), diag) = K.fit_theta0_gompertz(
        hazard, replay.time, replay.quiet, replay.config["k_anchor_weeks"],
        replay.config["gamma_per_week"], deaths_arr=deaths, risk_arr=risk,
        wave=replay.wave, alpha=alpha)
    if not diag["success"] or not np.isfinite(k) or not np.isfinite(theta):
        raise ValueError(f"alpha={alpha}, fit={diag['status']}")
    mask = np.asarray(diag["fit_mask_theta"], bool)
    np.testing.assert_array_equal(mask, replay.quiet & (replay.time >= replay.config["k_anchor_weeks"]))
    return dict(alpha=alpha, k=float(k), theta=float(theta), status=diag["status"],
                residual_flag=bool(diag["sampling_flag"]),
                quiet_fit_weeks=int(mask.sum()))


def evaluate(task):
    draw, control, exposed, alphas = task
    rows = []
    for alpha in alphas:
        a, b = fit(control, alpha), fit(exposed, alpha)
        g0, mode0 = normalized_growth(control, a)
        g2, mode2 = normalized_growth(exposed, b)
        rows.append(dict(draw=draw, alpha=alpha, kcor=g2 / g0,
                         k0=a["k"], k2=b["k"], theta0=a["theta"], theta2=b["theta"],
                         status0=a["status"], status2=b["status"],
                         residual0=a["residual_flag"], residual2=b["residual_flag"],
                         mode0=mode0, mode2=mode2, quiet_fit_weeks=a["quiet_fit_weeks"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--draws", type=int, default=replay.N_DRAWS)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    source = replay.CANDIDATE / "data/Czech/KCOR_CMR.xlsx"
    weeks, histories, samples, audit = enrollment_histories(source, args.draws)
    control, exposed = histories[0], histories[2]
    draws0, draws2 = samples[0], samples[2]
    print("Enrollment resampling audit:", json.dumps(audit), flush=True)
    initialize(weeks)
    points = pd.DataFrame(evaluate((-1, control, exposed, ALPHAS)))
    points.to_csv(OUTPUT / "point-grid.csv", index=False)
    print(points.to_string(index=False), flush=True)
    tasks = ((i, draws0[i], draws2[i], BOOTSTRAP_ALPHAS) for i in range(args.draws))
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(weeks,)) as pool:
        for i, result in enumerate(pool.map(evaluate, tasks, chunksize=4), start=1):
            rows.extend(result)
            if i % 50 == 0 or i == args.draws:
                print(f"Completed {i}/{args.draws}", flush=True)
                pd.DataFrame(rows).to_csv(OUTPUT / "partial-draws.csv", index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "bootstrap-draws.csv", index=False)
    pairs = frame.pivot(index="draw", columns="alpha", values="kcor")
    assert pairs.shape == (args.draws, 2) and np.isfinite(pairs).all().all()
    point = points.set_index("alpha").kcor
    summaries = []
    for name, value, values in (
        ("1.00", point[1.], pairs[1.]),
        ("1.18", point[1.18], pairs[1.18]),
        ("1.18 minus 1.00", point[1.18] - point[1.], pairs[1.18] - pairs[1.])):
        lo, hi = np.quantile(values, [.025, .975])
        summaries.append(dict(alpha=name, estimate=value, low95=lo, high95=hi, draws=len(values)))
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUTPUT / "bootstrap-summary.csv", index=False)
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance = dict(candidate=replay.CANDIDATE.name, workbook_sha256=digest,
                      draws=args.draws, control_seed=replay.SEED, exposed_seed=replay.SEED+1,
                      endpoint="2022-06-13", population="1950-1959", enrollment="2021-W24",
                      anchor_weeks=4, skip_weeks=2, wave="2021-W41 through 2022-W12",
                      bootstrap_population="2021-W24 enrollment, fixed within five-year birth band and dose; skip applied after resampling",
                      enrollment_audit=audit,
                      code_sha256={name: hashlib.sha256((replay.CANDIDATE / "code" / name).read_bytes()).hexdigest()
                                   for name in ("KCOR.py", "kcor_early_fit.py", "kcor_survivor.py")},
                      status_counts=frame.groupby(["alpha", "status0", "status2"]).size().to_string())
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    (OUTPUT / "partial-draws.csv").unlink(missing_ok=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
