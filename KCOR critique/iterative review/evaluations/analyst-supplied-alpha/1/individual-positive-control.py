from pathlib import Path
import os,sys
os.environ.update(DATASET='Czech',KCOR_NPH_MODE='identified_only')
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'code'));import KCOR as K
import numpy as np
t=np.arange(121,dtype=float);gamma=.085/52;k=.002;inc=k*np.diff(np.expm1(gamma*np.arange(122))/gamma)
quiet=(t<18)|((t>=26)&(t<=47))
for mult in [.8,1,1.2]:
    outs=[]
    for i,theta in enumerate([.5,2.]):
        inj=np.ones(121)
        if i:inj[(t>=50)&(t<100)]=mult
        B=np.r_[0,np.cumsum(inc*inj)]; H=np.log1p(theta*B)/theta
        N=2.e6*np.exp(-H[:-1]); D=N*(-np.expm1(-np.diff(H)))
        (rate,theta_hat),diag=K.fit_theta0_gompertz(np.diff(H),t,quiet,4,gamma,deaths_arr=D,risk_arr=N)
        inv=K.invert_gamma_frailty(H[1:],theta_hat)
        outs.append((inv[99]/inv[3],B[100]/B[4],rate,theta_hat,diag['status']))
    print(mult,'truth',outs[1][1]/outs[0][1],'estimated',outs[1][0]/outs[0][0], 'params',outs,flush=True)

