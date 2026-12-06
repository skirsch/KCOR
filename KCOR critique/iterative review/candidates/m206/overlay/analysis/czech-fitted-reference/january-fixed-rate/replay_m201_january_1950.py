"""Replay the matched 1950s enrollment sweep with the m201 fixed-rate estimator."""
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os
from pathlib import Path
import sys

import bootstrap_january_references_by_age as age
import bootstrap_january_enrollment_extension_1950 as extension
HISTORICAL_EXTENSION = extension.CHECKPOINT

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
CANDIDATE = Path(os.environ.get("KCOR_REVIEW_EDITION", WORK / "kcor-review-candidates/m201")).resolve()
OUTPUT = WORK / "kcor-m201-fixed-rate-replays/january1950"


def initialize():
    os.chdir(CANDIDATE)
    os.environ.update(DATASET="Czech", KCOR_NPH_MODE="identified_only")
    sys.path.insert(0, str(CANDIDATE / "code"))
    spec = importlib.util.spec_from_file_location("kcor_m201_fixed_rate", CANDIDATE / "code/KCOR.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = module.get_gompertz_theta_fit_config()
    assert config["k_anchor_weeks"] == 4
    assert not module.get_covid_correction_config()["apply_correction"]
    age.K = extension.K = module
    age.CHECKPOINT = extension.CHECKPOINT = OUTPUT / "draws"


def run_week(week):
    if week <= 28:
        dates, histories, draws = age.aggregate_histories(week, (1950,))
        result = age.calculate_group(dates, draws[1950], histories[1950], week, 1950)
    else:
        with age.np.load(HISTORICAL_EXTENSION / "registry_histories.npz") as history:
            dates, counts = extension.get_histories(history["entrants"], history["deaths"], week, age.pd.Timestamp("2024-10-07"))
        extension.check_audit(week, counts)
        result = extension.fit_week(week, dates, counts)
    print("W" + str(week), *(round(result[k], 6) for k in ("kcor", "fitted_reference_kcor")), flush=True)
    return result


def main():
    (OUTPUT / "draws").mkdir(parents=True, exist_ok=True)
    assert extension.archived_histories(age.SHIFTED, 28)[0][-1] == age.pd.Timestamp("2024-10-07")
    weeks = (24, 20, 28, 35, 21, 22, 23, 25, 26, 27, 29, 30, 31, 32, 33, 34)
    with ProcessPoolExecutor(max_workers=2, initializer=initialize) as pool:
        rows = list(pool.map(run_week, weeks))
    frame = age.pd.DataFrame(rows).sort_values("enrollment_week")
    assert frame.enrollment_week.tolist() == list(range(20, 36))
    frame.to_csv(OUTPUT / "january-2023-1950-m201.csv", index=False)


if __name__ == "__main__":
    main()
