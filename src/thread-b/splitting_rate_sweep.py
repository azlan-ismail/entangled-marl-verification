"""Open items: (1) noise threshold of the designed strategy at other splitting rates (load 0.8);
(2) dependence of the benefit on the splitting rate at the other loads. Mean wait only.
Usage: python splitting_rate_sweep.py OUTPUT.json"""
import sys, json, time
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import load_sweep as LS, queue_model as QM
from multiprocessing import Pool
CAP = {0.6: 40, 0.7: 50, 0.8: 60, 0.9: 100}

def job(a):
    kind, rho, p = a
    t = time.time()
    m = QM.QueueModel(rho=rho, qo=20, cap=CAP[rho])
    r = LS.design_entangled(rho, p)
    w = m.long_run(r)["mean_wait"]
    out = {"kind": kind, "rho": rho, "p": p, "wait_entangled": w}
    if kind == "benefit":
        c = LS.classical_best(m, "wait", p, 2)
        out.update(wait_classical_best=c, reduction_pct=100 * (c - w) / c)
    else:
        out["wait_threshold_v"] = LS.threshold(m, r, "wait", 1)
    out["seconds"] = round(time.time() - t, 1)
    print(json.dumps(out), flush=True)
    return out

if __name__ == "__main__":
    jobs = [("threshold", 0.8, p) for p in (0.10, 0.30, 0.35)] + \
           [("benefit", rho, p) for rho in (0.6, 0.7) for p in (0.10, 0.30, 0.35)] + \
           [("benefit", 0.9, p) for p in (0.10, 0.30, 0.35)]
    with Pool(2) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    json.dump(rows, open(sys.argv[1], "w"), indent=1)
