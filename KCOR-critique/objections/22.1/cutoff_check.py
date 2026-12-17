"""Paired Czech proportional-wave cutoff checks for a fixed January 2023 endpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CUTOFFS = (202441, 202435, 202426, 202420, 202416, 202414, 202413, 202412, 202411, 202410)
BOOT_CUTOFFS = (202441, 202412, 202410)
ENDPOINT = 202252  # Monday 26 December, ending Sunday 1 January.


def initialize(candidate):
    global K, CFG
    sys.path.insert(0, str(candidate / "code"))
    os.environ.update(DATASET="Czech", KCOR_NPH_MODE="off")
    import KCOR as model
    K = model
    CFG = K.get_gompertz_theta_fit_config()


def fit_pair(weeks, counts, cutoff):
    length = np.searchsorted(weeks, cutoff, side="right")
    t = np.arange(length, dtype=float)
    quiet, _, _ = K._build_theta_quiet_mask(weeks[:length], t)
    skip = K.DYNAMIC_HVE_SKIP_WEEKS
    row, growth = {}, []
    for dose, (risk, deaths) in zip((0, 2), counts[:, :, :length]):
        hazard = np.where(t >= skip, K.hazard_from_mr(deaths / risk), 0.)
        (k, theta), diag = K.fit_theta0_gompertz(hazard, t - skip, quiet, CFG["k_anchor_weeks"],
            CFG["gamma_per_week"], risk_arr=risk, deaths_arr=deaths)
        if not diag["success"] or not np.isfinite(theta) or theta < 0:
            theta = 0.
        theta, _, _ = K._apply_theta_degenerate_guard(theta, K.get_theta_degenerate_fit_config())
        H = K.invert_gamma_frailty(hazard.cumsum(), theta)
        growth.append(H[weeks[:length] == ENDPOINT].item() / H[K.KCOR_NORMALIZATION_WEEKS_EFFECTIVE])
        row.update({f"k{dose}": k, f"theta{dose}": theta, f"status{dose}": diag["status"],
                    f"residual_flag{dose}": bool(diag.get("sampling_flag", False))})
    return dict(cutoff=cutoff, kcor=growth[1] / growth[0], **row)


def resample(task):
    draw, weeks, counts = task
    return [dict(draw=draw, **fit_pair(weeks, counts, cutoff)) for cutoff in BOOT_CUTOFFS]


def data_and_draws(wb, sheet, draws, seed):
    source = pd.read_excel(wb, sheet_name=sheet, usecols=["YearOfBirth", "Dose", "Alive", "Dead", "ISOweekDied"])
    source["week"] = source.ISOweekDied.astype(str).str.replace("-", "", regex=False).astype(int)
    source = source.loc[source.Dose.isin([0, 2]) & source.week.between(int(sheet.replace("_", "")), max(CUTOFFS))]
    groups = source.groupby(["Dose", "YearOfBirth", "week"])[["Alive", "Dead"]].sum()
    weeks = np.sort(source.week.unique())
    assert weeks[-1] == max(CUTOFFS) and ENDPOINT in weeks
    observed = np.zeros((2, 2, len(weeks)), dtype=np.int64)
    sampled = np.zeros((draws, *observed.shape), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for j, dose in enumerate((0, 2)):
        by_age = groups.loc[dose]
        for age, rows in by_age.groupby(level="YearOfBirth"):
            if age <= 0 and age != -1:
                continue
            risk, deaths = rows.droplevel("YearOfBirth").reindex(weeks).to_numpy().T
            assert np.array_equal(risk[:-1] - deaths[:-1], risk[1:])
            cells = np.r_[deaths, risk[-1] - deaths[-1]]
            assert cells.min() >= 0 and cells.sum() == risk[0]
            observed[j] += [risk, deaths]
            if risk[0]:
                people = rng.multinomial(risk[0], cells / risk[0], size=draws)
                sampled[:, j, 0] += people[:, ::-1].cumsum(axis=1)[:, ::-1][:, :-1]
                sampled[:, j, 1] += people[:, :-1]
        assert np.array_equal(observed[j], by_age.loc[-2].reindex(weeks).to_numpy().T)
    return weeks, observed, sampled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--draws", type=int, default=199)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    initialize(candidate)
    points, intervals = [], []
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(candidate,)) as pool:
        for i, sheet in enumerate(("2022_26", "2021_24")):
            weeks, observed, sampled = data_and_draws(candidate / "data/Czech/KCOR_CMR.xlsx", sheet, args.draws, 220100 + i)
            rows = [dict(enrollment=sheet, **fit_pair(weeks, observed, c)) for c in CUTOFFS]
            if sheet == "2021_24":
                published = pd.read_csv(candidate / "analysis/s6/window-omission-detail.csv", keep_default_na=False)
                full = published[(published.birth_band == -2) & (published.omitted == "None")].iloc[0]
                np.testing.assert_allclose([rows[4]["theta0"], rows[4]["theta2"]], [full.theta0, full.theta2], atol=1e-6)
            points.extend(rows)
            pd.DataFrame(points).to_csv(HERE / "cutoff-points.csv", index=False)
            print(pd.DataFrame(rows).to_string(index=False), flush=True)
            tasks = ((d, weeks, c) for d, c in enumerate(sampled))
            block = pd.DataFrame([row for cases in pool.map(resample, tasks, chunksize=8) for row in cases])
            baseline = block.loc[block.cutoff == max(CUTOFFS)].set_index("draw")
            for cutoff, part in block.groupby("cutoff"):
                part = part.set_index("draw").sort_index()
                assert part.index.equals(baseline.index) and np.isfinite(part.kcor).all()
                record = dict(enrollment=sheet, cutoff=cutoff, draws=len(part))
                for field in ["k0", "k2", "theta0", "theta2", "kcor"]:
                    for name, series in [(field, part[field]), (field+"_change", part[field] - baseline[field])]:
                        record[name+"_low"], record[name+"_high"] = np.percentile(series, (2.5, 97.5))
                intervals.append(record)
            pd.DataFrame(intervals).to_csv(HERE / "cutoff-intervals.csv", index=False)
            print(sheet, "matched bootstrap complete", flush=True)


if __name__ == "__main__":
    main()
