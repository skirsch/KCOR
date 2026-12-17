"""13.5: bounded profile search of the active nonlinear wave objective."""
from pathlib import Path
import os
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
os.environ.setdefault("DATASET", "Czech")
import KCOR as K
import kcor_survivor as survivor


def history():
    d = np.array([9,9,6,10,3,4,4,3,10,9,8,7,7,7,3,3,2,4,4,2,81,91,64,
                  70,53,3,5,4,5,4,3,6,4,10,8,10,9,7,12,1,0,1,0,0,1,0])
    n = 4800 - np.r_[0, d.cumsum()[:-1]]
    t = np.arange(d.size, dtype=float)
    q = np.ones(d.size, dtype=bool)
    for a, b in [(8,13),(20,24),(33,38)]:
        q[a:b+1] = False
    return -np.log1p(-d/n), t, q, d, n


def test_counterexample_lower_loss_basin():
    h,t,q,d,n = history()
    (k,theta),diag = K.fit_theta0_gompertz(
        h,t,q,4,.085/52,deaths_arr=d,risk_arr=n,wave=(8,13),alpha=1.18)
    assert diag["success"] and diag["profile_evaluations"] >= 102
    np.testing.assert_allclose(theta,75.262658,rtol=2e-5)
    loss = np.square(h[diag["fit_mask_theta"]]-diag["fitted_weekly_hazard"]).sum()
    assert loss < 9.55e-6
    dates=np.datetime64("2022-01-03")+np.arange(len(h))*np.timedelta64(7,"D")
    curve,_=K.apply_nph_correction_post_inversion(K.invert_gamma_frailty(h.cumsum(),theta),
        t,dates,theta,1.18,dates[8],dates[13],k,.085/52,t_rebased=t,observed_cumhaz=h.cumsum())
    np.testing.assert_allclose(curve[19]/curve[3],6.646477,rtol=2e-5)


def test_invalid_profile_is_not_success():
    h,t,q,d,n = history()
    with patch.object(survivor.Profile,"predict",side_effect=ArithmeticError("invalid")):
        (k,theta),diag = K.fit_theta0_gompertz(
            h,t,q,4,.085/52,deaths_arr=d,risk_arr=n,wave=(8,13),alpha=1.18)
    assert not diag["success"] and diag["status"]=="error"
    assert np.isnan(k) and np.isnan(theta)
