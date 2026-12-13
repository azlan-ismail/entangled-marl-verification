"""Compare the entangled-vs-classical benefit in the continuous-time model of
Ferreira da Silva & Wehner (Exp(1) service, Poisson pair arrivals) with our
discrete model, using their waiting-time formula (their Eq. A12):
  W_q = lam*(E[S^2] - 2E[r X1 X2])/(4(1-rho)) + E[(1-r) S]/4 = const - E[r w].
"""
import sys, os, math, json
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def continuous(lam, ps, nq=40, restarts=6, seed=1):
    rho = lam; c1 = lam/(2*(1-rho)); c2 = 0.25
    # classical: threshold rules, split iff (x1>a) == (x2>b); closed form for Exp(1)
    th = np.concatenate([[0.0], np.linspace(0.005, 14, 2800), [np.inf]])
    m0 = np.exp(-th); m1 = np.where(np.isinf(th), 0.0, (th+1)*np.exp(-th))
    M0a, M0b = m0[:, None], m0[None, :]; M1a, M1b = m1[:, None], m1[None, :]
    def val(A0, A1, B0, B1): return c1*A1*B1 + c2*(A1*B0 + A0*B1)
    hi = val(M0a, M1a, M0b, M1b); lo = val(1-M0a, 1-M1a, 1-M0b, 1-M1b)
    same_v = (hi+lo).ravel(); same_p = (M0a*M0b + (1-M0a)*(1-M0b)).ravel()
    Ew = c1 + 2*c2
    pts_p = np.concatenate([same_p, 1-same_p]); pts_v = np.concatenate([same_v, Ew-same_v])
    def envelope(p):  # best mixture of two deterministic rules with mean split rate p
        L = pts_p <= p; U = pts_p >= p
        # upper concave envelope via scan over a thinned candidate set
        order = np.argsort(pts_p); P_, V_ = pts_p[order], pts_v[order]
        # keep upper hull
        bins = np.minimum((P_*4000).astype(int), 4000); best = np.full(4001, -np.inf); bp = np.zeros(4001)
        for b in np.unique(bins):
            idx = np.where(bins == b)[0]; k = idx[np.argmax(V_[idx])]; best[b] = V_[k]; bp[b] = P_[k]
        ok = np.isfinite(best); hp, hv = bp[ok], best[ok]
        out = -np.inf
        l = hp <= p; u = hp >= p
        for pl, vl in zip(hp[l], hv[l]):
            w = np.where(hp[u] > pl, (p-pl)/np.maximum(hp[u]-pl, 1e-15), 1.0)
            out = max(out, np.max((1-w)*vl + w*hv[u]))
        return out
    # quantum: singlet, free angle per quadrature node per router
    x, wq = np.polynomial.laguerre.laggauss(nq)
    PXX = np.outer(wq, wq); W = c1*np.outer(x, x) + c2*(x[:, None] + x[None, :])
    r_of = lambda t: (1 + np.cos(t[:nq][:, None] - t[nq:][None, :]))/2
    rng = np.random.default_rng(seed); rows = []
    ES2 = 6.0; ES = 2.0
    for p in ps:
        best = -np.inf
        for k in range(restarts):
            t0 = rng.uniform(0, 2*math.pi, 2*nq)
            res = minimize(lambda t: -(PXX*r_of(t)*W).sum(), t0, method="SLSQP",
                           constraints=[{"type": "eq", "fun": lambda t: (PXX*r_of(t)).sum()-p}],
                           options={"maxiter": 600, "ftol": 1e-11})
            if abs((PXX*r_of(res.x)).sum()-p) < 1e-6: best = max(best, -res.fun)
        cl = envelope(p)
        const = lam*ES2/(4*(1-rho)) + ES/4
        rows.append(dict(p=p, Erw_classical=cl, Erw_quantum=best, Wq_classical=const-cl,
                         Wq_quantum=const-best, diff=best-cl, rel_pct=100*(best-cl)/(const-cl)))
    return rows

if __name__ == "__main__":
    out = {}
    out["continuous_lam0.8"] = continuous(0.8, [0.10, 0.15, 0.20, 0.25, 0.30])
    for r in out["continuous_lam0.8"]: print({k: round(v, 4) for k, v in r.items()}, flush=True)
    for lam in (0.6, 0.7, 0.9):
        out[f"continuous_lam{lam}"] = continuous(lam, [0.20])
        print(lam, {k: round(v, 4) for k, v in out[f"continuous_lam{lam}"][0].items()}, flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
