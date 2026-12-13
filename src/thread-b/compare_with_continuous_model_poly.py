"""Degree-2 polynomial angles (the parametrisation of Ferreira da Silva & Wehner).
Usage: python compare_with_continuous_model_poly.py RESULTS.json (output of compare_with_continuous_model.py)
"""
import sys, json
import numpy as np
from scipy.optimize import minimize
lam=0.8; c1=lam/(2*(1-lam)); nq=60
x,wq=np.polynomial.laguerre.laggauss(nq); PXX=np.outer(wq,wq); W=c1*np.outer(x,x)+0.25*(x[:,None]+x[None,:])
def r_of(c):
    a=c[0]+c[1]*x+c[2]*x*x; b=c[3]+c[4]*x+c[5]*x*x
    return (1+np.cos(a[:,None]-b[None,:]))/2
rng=np.random.default_rng(1)
cl={r["p"]:r["Erw_classical"] for r in json.load(open(sys.argv[1]))["continuous_lam0.8"]}
for p in (0.15,0.20,0.25):
    best=-1
    for k in range(40):
        res=minimize(lambda c:-(PXX*r_of(c)*W).sum(), rng.normal(0,1,6)*np.array([3,1,.2,3,1,.2]), method="SLSQP",
            constraints=[{"type":"eq","fun":lambda c:(PXX*r_of(c)).sum()-p}],options={"maxiter":500,"ftol":1e-12})
        if abs((PXX*r_of(res.x)).sum()-p)<1e-7: best=max(best,-res.fun)
    print(p, round(best,4), "diff vs classical", round(best-cl[p],4))
