"""Train entangled and shared-randomness routing policies at several loads, then verify them.

Reuses train_policies.train (same learner, budget and seeds as the load-0.8 study) with the
arrival rate, critic size and verifier set per load. Verification uses queue_model.QueueModel
(overflow within 200 slots at threshold 20, and long-run mean wait).

Usage: python train_loads.py OUT.json SEEDS RHO [RHO ...]
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, ".")
import queue_model as QM  # noqa: E402
import train_policies as T  # noqa: E402

CAP = {0.6: 40, 0.7: 50, 0.8: 60, 0.9: 100}
_models = {}


def job(args):
    cls, seed, rho = args
    T.V.LAM = rho / QM.MEAN_X            # arrival rate used by the training loop
    T.CAP = CAP[rho]                     # size of the critic table
    if rho not in _models:
        _models[rho] = QM.QueueModel(rho=rho, qo=20, k=200, cap=CAP[rho])
    model = _models[rho]

    def verify(r):
        lr = model.long_run(r)
        return {"split_rate": QM.split_rate(r), "P1_overflow": model.overflow(r)["P1"],
                "mean_wait": lr["mean_wait"], "truncation_edge_mass": lr["edge_mass"]}

    T.V.verify = verify
    res = T.train((cls, seed))
    res["rho"] = rho
    return res


def main(out, seeds, rhos):
    jobs = [(c, 1000 * k + s, rho) for rho in rhos
            for k, c in enumerate(["entangled", "shared_rand"]) for s in range(seeds)]
    with Pool(2) as pool:
        results = pool.map(job, jobs, chunksize=1)
    json.dump({"config": T.CFG, "p_budget": T.P_BUDGET, "runs": results}, open(out, "w"))
    for r in results:
        e, p = r["verified_exact"], r["verified_product"]
        print(f"rho {r['rho']} {r['class']:11s} seed {r['seed']:5d} split {e['split_rate']:.3f} "
              f"wait {e['mean_wait']:.3f} (MC {r['mc_frozen_mean_wait']:.3f}) "
              f"P1 {e['P1_overflow']:.4f} per-agent P1 {p['P1_overflow']:.4f} {r['train_time_s']:.0f}s",
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), [float(x) for x in sys.argv[3:]])
