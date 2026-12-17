"""Keep frailty generation and mortality sampling on independent random streams."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "sim_grid/code"))
import generate_tail_sampling_sim as tail


def test_mid_mortality_stream_not_restarted_frailty_stream():
    cfg = tail.TailSamplingConfig()
    frailty_rng = np.random.default_rng(cfg.seed)
    z = tail.sample_mid_quantile_frailty(
        cfg.n_initial, cfg.lognormal_sigma, cfg.mid_quantile_low,
        cfg.mid_quantile_high, frailty_rng)
    p = -np.expm1(-cfg.baseline_hazard * z)
    historical_events = np.random.default_rng(cfg.seed).random(len(z)) < p
    events = tail.mid_mortality_rng(cfg).random(len(z)) < p
    assert historical_events.sum() == 128
    assert np.argsort(z)[:128].tolist() == sorted(
        np.flatnonzero(historical_events), key=lambda i: z[i])
    assert not np.array_equal(events, historical_events)
    # The mortality stream must not be the frailty-rank uniforms.
    assert not events[np.argsort(z)[:events.sum()]].all()
    _, alive, dead = tail.simulate_cohort_with_frailty(cfg, z)
    assert dead[0] == events.sum()
    np.testing.assert_array_equal(alive[:-1] - dead[:-1], alive[1:])


def test_matched_control_across_three_scenarios():
    cfg = tail.TailSamplingConfig(n_initial=2000)
    controls = [tail.run_tail_sampling_scenario(cfg, mode)["cohorts"][0]
                for mode in ("null", "harm", "benefit")]
    for cohort in controls[1:]:
        np.testing.assert_array_equal(cohort["alive"], controls[0]["alive"])
        np.testing.assert_array_equal(cohort["dead"], controls[0]["dead"])
        assert cohort["frailty_var"] == controls[0]["frailty_var"]
