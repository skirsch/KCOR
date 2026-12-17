"""Exact-data regressions for the archived fixed-rate solver."""
from pathlib import Path
import sys,os
import numpy as np
from scipy.optimize import minimize_scalar
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
os.environ.update(DATASET="Czech",KCOR_NPH_MODE="identified_only")
import KCOR as K
def test_scaled_proportional_solver():
    gamma=.085/52
    for k in (1e-6,1e-5,1e-4,.001):
        for theta in (.5,4.,50.):
            for n in (12,52):
                t=np.arange(n,dtype=float)
                B=k*np.expm1(gamma*np.arange(n+1))/gamma
                h=np.diff(np.log1p(theta*B)/theta)
                (kh,th),diag=K._fit_fixed_rate_gamma(h,t,np.ones(n,bool),4,gamma,account_entry=True)
                assert diag["success"],diag
                unit = np.expm1(gamma*np.arange(n+1))/gamma
                anchor = np.mean(h[:4]/np.diff(unit[:5]))
                assert np.isclose(kh, anchor, rtol=1e-13, atol=0)

                def loss(candidate):
                    pred = np.diff(np.log1p(candidate*anchor*unit))/candidate
                    return np.mean(((pred-h)/np.mean(h))**2)

                optimum = minimize_scalar(loss, bounds=(1e-10, 500), method="bounded",
                                          options={"xatol": 1e-9})
                assert optimum.success
                np.testing.assert_allclose(th, optimum.x, atol=1e-4, rtol=1e-5)
                assert loss(th) <= optimum.fun + 1e-14
    print("PASS 24 exact low-rate and frailty grid cases")


def test_quiet_gap_iteration_limit(monkeypatch):
    gamma = 0.085 / 52
    weeks = np.arange(120)
    boundaries = np.arange(121)
    baseline = 0.002 * np.expm1(gamma * boundaries) / gamma
    total_exposure = baseline + 0.1 * np.clip((boundaries - 10) / 20, 0, 1)
    hazard = np.diff(np.log1p(20 * total_exposure) / 20)
    quiet = (weeks < 10) | ((30 <= weeks) & (weeks < 52))

    config = K.get_gompertz_theta_fit_config()
    assert config["max_iterations"] == 50
    (k, theta), diag = K._fit_fixed_rate_gamma(hazard, weeks, quiet, 4, gamma, account_entry=True)
    assert diag["success"], diag
    assert diag["status"] == "ok"
    assert 25 < diag["n_iter"] <= 50
    np.testing.assert_allclose(theta, 18.415877, atol=1e-5)

    monkeypatch.setattr(K, "get_gompertz_theta_fit_config",
                        lambda: dict(config, max_iterations=25))
    (_, _), limited = K._fit_fixed_rate_gamma(hazard, weeks, quiet, 4, gamma, account_entry=True)
    assert not limited["success"]
    assert limited["n_iter"] == 25
    assert limited["status"] == "iteration_limit"
    assert "25 iterations" in limited["message"]


if __name__=="__main__":test_scaled_proportional_solver()
