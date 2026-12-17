"""Check that the archived paper fits terminated successfully under the old cap."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent


def main():
    source_hashes = {}

    def evidence(relative):
        path = HERE / relative
        with path.open("rb") as stream:
            source_hashes[relative] = hashlib.file_digest(stream, "sha256").hexdigest()
        return path

    verified = {}
    for folder in ("table8", "table8-gaps"):
        with np.load(evidence(f"{folder}/identified_only-draws.npz")) as archive:
            assert archive["flags"].shape == (2, 1000, 2)
            assert not archive["flags"][:, :, 1].any()
            assert archive["parameters"].shape == (2, 1000, 9, 3)
            verified[folder] = int(np.prod(archive["parameters"].shape[:-1]))

    path = evidence("age-shift/diagnostics.json")
    age_shift = json.loads(path.read_text(encoding="utf-8"))
    groups = age_shift["point_diagnostics"] + [
        fit for draw in age_shift["draw_diagnostics"] for fit in draw
    ]
    assert len(groups) == 3000 and all(fit["success"] for fit in groups)
    verified["age-shift"] = len(groups)

    # In the S6 replay, a failed fit always receives exactly zero applied variance.
    endpoint = pd.read_csv(evidence("s6/s6-all-window-draws.csv"))
    points = json.loads(evidence("s6/s6-all-window.json").read_text(encoding="utf-8"))["points"]
    assert len(endpoint) == 6993 and endpoint[["theta0", "theta2"]].gt(0).all().all()
    assert len(points) == 14 and all(row["theta"] > 0.0 for row in points)
    verified["s6-endpoint"] = 2 * len(endpoint) + len(points)

    trajectory_n = 0
    for band in (1930, 1940, 1950, -2):
        draws = pd.read_csv(evidence(f"s6-figures/diagnostics-{band}.csv"))
        assert len(draws) == 2997 and draws.theta.gt(0).all()
        trajectory_n += len(draws)
    trajectory_points = json.loads(evidence("s6-figures/summary.json").read_text(encoding="utf-8"))
    assert len(trajectory_points) == 8
    assert all(row[key]["theta"] > 0 for row in trajectory_points for key in ("diag0", "diag_num"))
    verified["s6-trajectories"] = trajectory_n + 12

    output = {
        "old_cap": 25,
        "new_cap": 50,
        "archived_fit_counts": verified,
        "table8_gaps_note": "Table 8 and its independent gap diagnostic replay use the same histories.",
        "verified_reason": (
            "A larger cap adds iterations only to fits that exhausted the original budget. "
            "No archived fit tested here used an iteration-limit fallback."
        ),
        "sha256": source_hashes,
    }
    (HERE / "iteration-cap-audit.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()
