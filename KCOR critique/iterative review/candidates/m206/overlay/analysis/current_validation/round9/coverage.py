"""Fixed size cohorts, correctly specified Gamma-Gompertz. Run with frozen edition as cwd."""
import os, pathlib, sys, concurrent.futures as cf
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
import numpy as np
from scipy.stats import binomtest
sys.path.insert(0, str(pathlib.Path.cwd()/"code"))
import kcor_early_fit as ef
g=.085/52
T=90
t=np.arange(T,dtype=float);Q=np.ones(T,bool)
# Open at rebased t=0, no administrative loss, no gap, fixed group sizes.
SPECS=[(50000,.0005,0.),(100000,.002,4.)]
F=np.expm1(g*np.arange(T+1))/g
probs=[]
for N,k,th in SPECS:
    surv=np.exp(-np.log1p(th*k*F)/th) if th else np.exp(-k*F)
    probs.append(np.r_[-np.diff(surv),surv[-1]])
def estimate(draw):
    Y=draw[::-1].cumsum()[::-1][:-1]
    d=draw[:-1]
    h=-np.log1p(-d/Y)
    (k,th),diag=ef.fit_proportional(h,t,Q,4,g,d,30,500.)
    assert diag["success"] and diag["status"]!="insufficient_deaths"
    H=ef.integrated_exposure(h.cumsum()[[3,-1]],th)
    return H[-1]/H[0], H[-1],th,diag["theta_hit_bound"]
def one(rep):
    rng=np.random.default_rng([325609,rep]); extra_rng=np.random.default_rng([325610,rep]); Nboot=199
    curves=[]
    for (N,*_),p in zip(SPECS,probs):
        D=rng.multinomial(N,p)
        draws=rng.multinomial(N,D/N,size=Nboot)
        extra=extra_rng.multinomial(N,D/N,size=800); curves.append(np.array([estimate(x) for x in [D,*draws,*extra]]))
    a,b=curves
    target=np.array([1.,SPECS[0][1]/SPECS[1][1]])
    v=a[:,:2]/b[:,:2]
    low,high=np.quantile(v[1:],[.025,.975],axis=0)
    return [rep,*v[0],*low,*high,*((low<=target)&(high>=target)).astype(int),*(a[0,2:]),*(b[0,2:]), (a[:,3]+b[:,3]).sum()]
if __name__=="__main__":
    with cf.ProcessPoolExecutor(5) as pool: rows=np.array(list(pool.map(one,range(120),chunksize=2)))
    np.savetxt(pathlib.Path(__file__).with_name("coverage_999.csv"),rows,delimiter=",",header="rep,anchored,unanchored,lower_a,lower_u,upper_a,upper_u,covered_a,covered_u,theta_num,bound_num,theta_den,bound_den,bound_total",comments="")
    for c,tar,start in [(7,1.,3),(8,.25,4)]:
        n=int(rows[:,c].sum()); print(n,binomtest(n,len(rows)).proportion_ci(),sum(rows[:,start]>tar),sum(rows[:,start+2]<tar))
    print("boundary upper hits",rows[:,-1].sum(),"means",rows[:,1:3].mean(axis=0))

