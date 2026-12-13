"""Sweep server load and overflow threshold for the designed strategies.

For each load RHO and threshold QO, at split rate P = 0.20:
  * designed entangled strategy (singlet, SLSQP on the paper's surrogate w),
  * product-of-marginals model of that strategy (always r = 0.5),
  * best classical strategy found on the TRUE queue (multi-start Frank–Wolfe),
and the Werner-visibility threshold below which the entangled strategy loses its
verified advantage (classical re-optimised at the realised split rate).

Usage: python load_sweep.py OUT.json
"""
import itertools
import json
import math
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, ".")
import certify_classical as C  # noqa: E402
import queue_model as QM  # noqa: E402

P = 0.20
RHOS = [0.6, 0.7, 0.8, 0.9]
QOS = [15, 20, 25]
CAP = {0.6: 40, 0.7: 50, 0.8: 60, 0.9: 100}


def design_entangled(rho, p, restarts=30, seed=20261123):
    lam = rho / QM.MEAN_X
    W = lam / (2 * (1 - rho)) * np.outer(QM.SIZES, QM.SIZES) + \
        0.25 * (QM.SIZES[:, None] + QM.SIZES[None, :])
    n = QM.NS

    def r_of(t):
        return (1 + np.cos(t[:n][:, None] - t[n:][None, :])) / 2

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        res = minimize(lambda t: -(QM.PXX * r_of(t) * W).sum(),
                       rng.uniform(0, 2 * math.pi, 2 * n), method="SLSQP",
                       constraints=[{"type": "eq",
                                     "fun": lambda t: (QM.PXX * r_of(t)).sum() - p}],
                       options={"maxiter": 2000, "ftol": 1e-12})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    return r_of(best.x)


def classical_best(model, objective, p, n_random):
    return C.multistart(model, objective, p, n_random, int(p * 1e6))["best"]


def threshold(model, r_q, objective, n_random):
    """Smallest Werner visibility (0.01 grid) keeping the entangled advantage."""
    f = (lambda r: model.long_run(r)["mean_wait"]) if objective == "wait" else \
        (lambda r: model.overflow(r)["P1"])
    last_ok = None
    for v in np.round(np.arange(1.0, 0.699, -0.01), 2):
        rv = v * r_q + (1 - v) * 0.5
        pv = QM.split_rate(rv)
        if f(rv) < classical_best(model, objective, pv, n_random):
            last_ok = float(v)
        else:
            break
    return last_ok


def job(args):
    rho, qo = args
    model = QM.QueueModel(rho=rho, qo=qo, cap=CAP[rho])
    r_q = design_entangled(rho, P)
    half = np.full_like(r_q, 0.5)
    out = {"rho": rho, "qo": qo, "split_rate_entangled": QM.split_rate(r_q),
           "P1_entangled": model.overflow(r_q)["P1"],
           "P1_product": model.overflow(half)["P1"],
           "P1_classical_best": classical_best(model, "P1", P, 39),
           "P1_threshold_v": threshold(model, r_q, "P1", 9)}
    if qo == QOS[0]:   # wait does not depend on the overflow threshold
        lr_q, lr_h = model.long_run(r_q), model.long_run(half)
        out.update({"wait_entangled": lr_q["mean_wait"], "edge_mass": lr_q["edge_mass"],
                    "wait_product": lr_h["mean_wait"],
                    "wait_classical_best": classical_best(model, "wait", P, 2),
                    "wait_threshold_v": threshold(model, r_q, "wait", 1)})
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}),
          flush=True)
    return out


def main(out_path):
    jobs = sorted(itertools.product(RHOS, QOS), key=lambda x: (x[1] != QOS[0], -x[0]))
    with Pool(2) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    json.dump({"p": P, "rows": sorted(rows, key=lambda r: (r["rho"], r["qo"]))},
              open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
