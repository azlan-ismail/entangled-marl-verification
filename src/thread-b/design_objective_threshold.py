"""One-shot (design-objective) visibility threshold for the queueing strategies at load 0.8.

For a one-shot game with a linear utility, an entangled strategy on a Werner state of visibility v keeps an
advantage iff v exceeds the ratio of the classical to the quantum bias (Li et al., arXiv:2604.07451; for CHSH
this ratio is 1/sqrt(2)). The queueing strategies are designed on the linear objective E[r w] under a
constraint on the splitting rate, and the noise also changes the splitting rate. The analogue computed here is
the smallest v at which the noisy split matrix  v r + (1 - v)/2  still has a larger design objective than the
classical design optimum at the splitting rate that the noisy policy realises. It is compared with the
system-level threshold obtained by verification (results/thread-b/splitting_rate_sweep.json).

Usage: python design_objective_threshold.py > ../../results/thread-b/design_objective_threshold.json
"""
import json
import numpy as np
from scipy.optimize import brentq
import queueing_verification as QV
import queue_model as QM
from load_sweep import design_entangled

RHO = 0.8
out = {"load": RHO, "rows": []}
u_half = float((QV.PXX * 0.5 * QV.W).sum())
for p in (0.10, 0.20, 0.30, 0.35):
    r = design_entangled(RHO, p)
    u_q = float((QV.PXX * r * QV.W).sum())
    u_c = QV.design_classical(p)[1]

    def margin(v):
        rv = v * r + (1 - v) * 0.5
        return float((QV.PXX * rv * QV.W).sum()) - QV.design_classical(QM.split_rate(rv))[1]

    v_star = brentq(margin, 0.5, 1.0, xtol=1e-6) if margin(0.5) < 0 < margin(1.0) else None
    grid = [float(v) for v in np.round(np.arange(1.0, 0.699, -0.01), 2)]
    v_grid = None
    for v in grid:
        if margin(v) > 0:
            v_grid = v
        else:
            break
    out["rows"].append({"splitting_rate": p, "objective_entangled": round(u_q, 5), "objective_classical": round(u_c, 5),
                        "objective_uncorrelated_r_half": round(u_half, 5),
                        "relative_margin_over_classical": round((u_q - u_c) / u_c, 5),
                        "threshold_design_objective": None if v_star is None else round(v_star, 4),
                        "threshold_design_objective_grid_0.01": v_grid})
try:
    sw = json.load(open("../../results/thread-b/splitting_rate_sweep.json"))
    out["verified_thresholds_source"] = "results/thread-b/splitting_rate_sweep.json"
    out["verified_raw_keys"] = list(sw.keys())[:8] if isinstance(sw, dict) else "list"
except Exception as e:
    out["verified_thresholds_source"] = "not read: %s" % e
print(json.dumps(out, indent=1))
