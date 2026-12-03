"""Exact-data regression for the proportional least-squares solver scale."""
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
                (kh,th),diag=K.fit_theta0_gompertz(h,t,np.ones(n,bool),4,gamma)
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
if __name__=="__main__":test_scaled_proportional_solver()
