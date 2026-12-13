"""Compare trained policies at each load with the best classical strategy at their own split rate.

Usage: python analyze_loads.py OUT.json RHO [RHO ...]   (reads ../../results/thread-b/trained_results_rhoRHO.json)
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, ".")
import certify_classical as C  # noqa: E402
import queue_model as QM  # noqa: E402
from train_loads import CAP  # noqa: E402

RES = "../../results/thread-b/"
_models = {}
C.MAX_IT = 25


def surrogate_classical(rho, p):
    """Classical strategy that is optimal for the design objective E[r w] at split rate p."""
    lam = rho / QM.MEAN_X
    w = lam / (2 * (1 - rho)) * np.outer(QM.SIZES, QM.SIZES) + 0.25 * (QM.SIZES[:, None] + QM.SIZES[None, :])
    c = -np.tensordot(C.VERT, QM.PXX * w, axes=([1, 2], [0, 1]))
    res = linprog(c, A_eq=np.vstack([C.VRATE, np.ones(len(C.VERT))]), b_eq=[p, 1.0],
                  bounds=(0, None), method="highs")
    return np.tensordot(res.x, C.VERT, axes=1)


def job(args):
    rho, cls, seed, p, wait, p1, prod_p1, prod_wait, mc = args
    if rho not in _models:
        _models[rho] = QM.QueueModel(rho=rho, qo=20, k=200, cap=CAP[rho])
    m = _models[rho]
    r0 = surrogate_classical(rho, p)
    w0, p0 = m.long_run(r0)["mean_wait"], m.overflow(r0)["P1"]
    # local search on the true objectives, started from the design-optimal classical strategy
    cw = C.frank_wolfe(m, "wait", p, r0)
    cp = C.frank_wolfe(m, "P1", p, r0)
    # one random start for the overflow objective (cheap) as a check against other local optima
    rng = np.random.default_rng(int(p * 1e6))
    cp2 = C.frank_wolfe(m, "P1", p, C.random_start(p, rng))
    return {"rho": rho, "class": cls, "seed": seed, "split_rate": p, "wait": wait, "P1": p1,
            "per_agent_P1": prod_p1, "per_agent_wait": prod_wait, "mc_wait": mc,
            "classical_wait": min(w0, cw["value"]), "classical_wait_improvement": w0 - min(w0, cw["value"]),
            "classical_P1": min(p0, cp["value"], cp2["value"]),
            "classical_P1_improvement": p0 - min(p0, cp["value"], cp2["value"]),
            "classical_P1_random_start_minus_best": cp2["value"] - min(p0, cp["value"], cp2["value"])}


def main(out, rhos):
    jobs = []
    for rho in rhos:
        for r in json.load(open(f"{RES}trained_results_rho{rho}.json"))["runs"]:
            e, pr = r["verified_exact"], r["verified_product"]
            jobs.append((rho, r["class"], r["seed"], e["split_rate"], e["mean_wait"], e["P1_overflow"],
                         pr["P1_overflow"], pr["mean_wait"], r["mc_frozen_mean_wait"]))
    with Pool(2) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    summary = {}
    for rho in rhos:
        for cls in ("entangled", "shared_rand"):
            rs = [x for x in rows if x["rho"] == rho and x["class"] == cls]
            dw = np.array([x["wait"] - x["classical_wait"] for x in rs])
            dp = np.array([x["P1"] - x["classical_P1"] for x in rs])
            err = np.array([x["per_agent_P1"] - x["P1"] for x in rs])
            summary[f"{rho}_{cls}"] = {
                "runs": len(rs),
                "split_rate_range": [min(x["split_rate"] for x in rs), max(x["split_rate"] for x in rs)],
                "wait_gap_range": [float(dw.min()), float(dw.max())], "wait_gap_median": float(np.median(dw)),
                "beats_classical_wait": int((dw < 0).sum()),
                "P1_gap_range": [float(dp.min()), float(dp.max())], "beats_classical_P1": int((dp < 0).sum()),
                "per_agent_P1_error_range": [float(err.min()), float(err.max())],
                "per_agent_P1_error_median": float(np.median(err)),
                "per_agent_understates": int((err < 0).sum()), "per_agent_overstates": int((err > 0).sum()),
                "max_mc_rel_err": float(max(abs(x["mc_wait"] / x["wait"] - 1) for x in rs)),
                "max_classical_improvement_over_design": float(max(max(x["classical_wait_improvement"], x["classical_P1_improvement"]) for x in rs)),
                "max_random_start_gap_P1": float(max(x["classical_P1_random_start_minus_best"] for x in rs)),
            }
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], [float(x) for x in sys.argv[2:]])
