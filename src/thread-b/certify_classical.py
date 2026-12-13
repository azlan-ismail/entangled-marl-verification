"""Best classical (shared-randomness) routing on the TRUE queue, with lower bounds.

Classical policies with shared randomness induce exactly the split matrices in
the local polytope L = conv{ r_ab : r_ab[i, j] = [a_i != b_j], a, b in {0,1}^6 }
(2,048 distinct vertices). For a split rate p we solve

    min_{r in L, split_rate(r) = p}  f(r),   f = long-run mean wait  or  P1 overflow,

with multi-start Frank–Wolfe (exact gradients from queue_model.py,
golden-section line search, LP linear-minimisation oracle over the vertices).
Every iterate is an achievable classical policy, so the best value found is an
UPPER bound on the classical optimum. f is NOT convex on L (tested numerically
on random segments below), so Frank–Wolfe gaps are stationarity measures only
and no lower bound is claimed; the evidence for global optimality is that
independent random starts converge to the same value.

Usage:  python certify_classical.py OUT.json [RHO QO]
"""
import json
import math
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, ".")
import queue_model as QM  # noqa: E402

VERT = QM.local_vertices()
VRATE = np.array([QM.split_rate(v) for v in VERT])
MAX_IT, TOL = 120, 2e-5


def lmo(G, p):
    """argmin over L ∩ {split = p} of <G, s>: an LP over vertex weights."""
    c = np.tensordot(VERT, G, axes=([1, 2], [0, 1]))
    res = linprog(c, A_eq=np.vstack([VRATE, np.ones(len(VERT))]), b_eq=[p, 1.0],
                  bounds=(0, None), method="highs")
    return np.tensordot(res.x, VERT, axes=1)


def start_point(p):
    """A feasible mixture of two vertices with split rate p."""
    lo, hi = np.argmin(np.abs(VRATE - 0)), None
    above = np.where(VRATE >= p)[0]
    hi = above[np.argmin(VRATE[above])]
    lo_cands = np.where(VRATE <= p)[0]
    lo = lo_cands[np.argmax(VRATE[lo_cands])]
    if VRATE[hi] == VRATE[lo]:
        return VERT[lo].copy()
    t = (p - VRATE[lo]) / (VRATE[hi] - VRATE[lo])
    return (1 - t) * VERT[lo] + t * VERT[hi]


def golden(f, lo=0.0, hi=1.0, n=14):
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(n):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a); fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a); fd = f(d)
    return (c, fc) if fc < fd else (d, fd)


def frank_wolfe(model, objective, p, r0=None):
    if objective == "wait":
        val = lambda r: model.long_run(r)["mean_wait"]                      # noqa: E731
        vg = lambda r: (lambda o: (o["mean_wait"], o["grad_mean_wait"]))(  # noqa: E731
            model.long_run(r, grad=True))
    else:
        val = lambda r: model.overflow(r)["P1"]                             # noqa: E731
        vg = lambda r: (lambda o: (o["P1"], o["grad_P1"]))(               # noqa: E731
            model.overflow(r, grad=True))
    r = start_point(p) if r0 is None else r0.copy()
    hist = []
    for it in range(MAX_IT):
        f, G = vg(r)
        s = lmo(G, p)
        gap = float(np.sum(G * (r - s)))
        hist.append((it, f, gap))
        if gap <= TOL * max(1.0, abs(f)):
            break
        gam, fn = golden(lambda t: val(r + t * (s - r)))
        if fn >= f:
            gam = 2 / (it + 2)
        r = r + gam * (s - r)
    f = val(r)
    return {"value": f, "iterations": len(hist), "final_gap": hist[-1][2],
            "split_rate": QM.split_rate(r), "r": r}


def convexity_check(model, n_seg, seed):
    """Second differences of f along random segments inside L."""
    rng = np.random.default_rng(seed)
    worst = {"wait": 0.0, "P1": 0.0}
    for _ in range(n_seg):
        pts = []
        for _ in range(2):
            idx = rng.choice(len(VERT), 5, replace=False)
            w = rng.dirichlet(np.ones(5))
            pts.append(np.tensordot(w, VERT[idx], axes=1))
        ts = np.linspace(0, 1, 5)
        for name, fn in (("wait", lambda r: model.long_run(r)["mean_wait"]),
                         ("P1", lambda r: model.overflow(r)["P1"])):
            ys = np.array([fn(pts[0] + t * (pts[1] - pts[0])) for t in ts])
            sd = ys[:-2] - 2 * ys[1:-1] + ys[2:]
            scale = max(abs(ys).max(), 1e-12)
            worst[name] = min(worst[name], float(sd.min() / scale))
    return worst


def random_start(p, rng):
    lo = rng.choice(np.where(VRATE <= p)[0])
    hi = rng.choice(np.where(VRATE >= p)[0])
    t = 0.0 if VRATE[hi] == VRATE[lo] else (p - VRATE[lo]) / (VRATE[hi] - VRATE[lo])
    return (1 - t) * VERT[lo] + t * VERT[hi]


def multistart(model, objective, p, n_random, seed):
    rng = np.random.default_rng(seed)
    runs = [frank_wolfe(model, objective, p)]
    runs += [frank_wolfe(model, objective, p, random_start(p, rng)) for _ in range(n_random)]
    vals = np.array([x["value"] for x in runs])
    best = runs[int(vals.argmin())]
    return {"best": float(vals.min()), "worst_local": float(vals.max()),
            "starts": len(runs), "starts_within_1e-4_of_best": int((vals < vals.min() + 1e-4).sum()),
            "max_final_gap": float(max(x["final_gap"] for x in runs)),
            "best_r": best["r"].tolist()}


N_START = {"wait": 4, "P1": 39}


def job(args):
    p, rho, qo = args
    model = QM.QueueModel(rho=rho, qo=qo)
    seed = int(round(p * 1e6))
    return {"p": p, "wait": multistart(model, "wait", p, N_START["wait"], seed),
            "P1": multistart(model, "P1", p, N_START["P1"], seed + 1)}


def conv_job(args):
    rho, qo, n_seg, seed = args
    return convexity_check(QM.QueueModel(rho=rho, qo=qo), n_seg, seed)


def main(out, rho=0.8, qo=20, ps=None):
    if ps is None:
        ps = sorted(set([round(x, 3) for x in np.arange(0.10, 0.351, 0.025)] + [0.2]))
    with Pool(2) as pool:
        conv = pool.map(conv_job, [(rho, qo, 40, 1), (rho, qo, 40, 2)])
        rows = pool.map(job, [(float(p), rho, qo) for p in ps], chunksize=1)
    worst = {k: min(c[k] for c in conv) for k in ("wait", "P1")}
    json.dump({"rho": rho, "qo": qo, "convexity_worst_relative_second_difference": worst,
               "convexity_segments": 80, "rows": rows}, open(out, "w"), indent=1)
    print("convexity (min relative 2nd difference; >= -1e-9 means no violation):", worst)
    for r in rows:
        print(f"p={r['p']:.4f}  wait {r['wait']['best']:.5f} (spread {r['wait']['worst_local'] - r['wait']['best']:.1e}, "
              f"{r['wait']['starts_within_1e-4_of_best']}/{r['wait']['starts']})   P1 {r['P1']['best']:.5f} "
              f"(spread {r['P1']['worst_local'] - r['P1']['best']:.1e}, "
              f"{r['P1']['starts_within_1e-4_of_best']}/{r['P1']['starts']})", flush=True)


if __name__ == "__main__":
    a = sys.argv
    extra = json.loads(a[4]) if len(a) > 4 else None
    main(a[1], float(a[2]) if len(a) > 2 else 0.8, int(a[3]) if len(a) > 3 else 20, extra)
