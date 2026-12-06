"""Verify the S8 array replay against the ordinary batched-MC workbook path."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import coverage as study
import numpy as np
import pandas as pd


def verify(edition, output):
    study.initialize(edition)
    model = study.model
    model.MONTE_CARLO_MODE = True
    model.MC_INCLUDE_AGGREGATES = True
    model.MC_YOB_START, model.MC_YOB_END = 1940, 1950
    model.MC_ENROLLMENT_DATE = "2021_24"
    model._DATASET_DOSE_PAIRS_CACHE = {"2021_24": [(1, 0)], "default": [(1, 0)]}
    dates = pd.date_range("2021-06-14", periods=53, freq="7D")
    model._DATASET_THETA_ESTIMATION_WINDOWS_CACHE = [
        dict(start_iso=dates[a].strftime("%G-%V"), end_iso=dates[b].strftime("%G-%V"),
             start_int=int(dates[a].strftime("%G%V")), end_int=int(dates[b].strftime("%G%V")))
        for a, b in study.WINDOWS
    ]
    model._DATASET_COVID_CORRECTION_CACHE = {}
    from bootstrap_reporting import draw_history, histories

    differences = []
    with TemporaryDirectory(prefix="kcor-current-coverage-") as scratch:
        folder = Path(scratch)
        for rep in (0, 34, 64):
            batch = study.sample(rep, 5)
            pooled, _, strata, _ = study.fit_batch(batch)
            alive = batch[..., ::-1].cumsum(axis=-1)[..., ::-1][..., :-1]
            frame = pd.concat([
                pd.DataFrame({
                    "ISOweekDied": dates.strftime("%G-%V"), "DateDied": dates,
                    "YearOfBirth": yob, "Sex": "O", "Dose": dose,
                    "Alive": alive[i, age, dose], "Dead": batch[i, age, dose, :-1], "mc_id": i,
                })
                for i in range(len(batch)) for age, yob in enumerate((1940, 1950)) for dose in (0, 1)
            ], ignore_index=True)
            rng = np.random.default_rng([study.SEED, 0, rep])
            original = rng.multinomial(study.POPULATION, (study.probabilities / 4).ravel())
            np.testing.assert_array_equal(original.reshape(2, 2, 54), batch[0])
            record = histories(frame.loc[frame.mc_id.eq(0)].drop(columns="mc_id"), "2021_24", "disjoint")
            for draw in range(1, len(batch)):
                sampled = draw_history(record, rng).sort_values(["YearOfBirth", "Dose", "DateDied"])
                np.testing.assert_array_equal(sampled["Dead"], batch[draw, ..., :-1].ravel())
                np.testing.assert_array_equal(sampled["Alive"], alive[draw].ravel())
            source = folder / "input.xlsx"
            frame.to_excel(source, sheet_name="2021_24", index=False)
            rows = model.process_workbook(str(source), str(folder / "output.xlsx"),
                                          str(folder / "fit.log"), return_rows=True)
            end = rows.loc[(rows.Date == dates[-1]) & rows.Dose_num.eq(1) & rows.Dose_den.eq(0)]
            for yob, expected in zip((0, 1940, 1950), (pooled, strata[:, 0], strata[:, 1])):
                selected = end.loc[end.YearOfBirth.eq(yob)].sort_values("mc_id")
                np.testing.assert_array_equal(selected.mc_id, np.arange(6))
                np.testing.assert_allclose(selected.KCOR, expected, atol=1e-12, rtol=1e-10)
                differences.extend(abs(selected.KCOR.to_numpy() - expected))
            print(f"Dataset {rep}: ordinary workbook and array replay agree.", flush=True)
    result = dict(replicates=[0, 34, 64], histories_per_dataset=6, age_groups=[0, 1940, 1950],
                  within_group_sampling_verified=True,
                  max_absolute_difference=float(max(differences)))
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result, flush=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
