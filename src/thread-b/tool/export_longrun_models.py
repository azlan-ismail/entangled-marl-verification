"""Export long-run (mean wait) models of the two-router queue for PRISM and Storm.

The chain is the truncated queue used for the long-run analysis; each state carries the
expected customer wait incurred in one slot, scaled so that the long-run average reward
equals the mean wait per customer. Files are large (about 16 MB per model at load 0.8),
so they are generated when needed and not committed.

Writes, per model NAME in OUT_DIR:
  PRISM: NAME.tra  NAME.lab  NAME.srew         property file meanwait.props   (R=? [ S ])
  Storm: NAME.storm.tra  NAME.storm.lab  NAME.storm.rew
and longrun_manifest.json with the values of our solver.

Usage (from this folder): python export_longrun_models.py OUT_DIR
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "..")
import load_sweep
import queue_model as QM

MODELS = [("wait_load08_exact", 0.8, 60, "designed"), ("wait_load08_peragent", 0.8, 60, "half"),
          ("wait_load06_exact", 0.6, 40, "designed")]


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "meanwait.props"), "w").write("R=? [ S ]\n")
    manifest = []
    for name, rho, cap, kind in MODELS:
        model = QM.QueueModel(rho=rho, cap=cap)
        r = load_sweep.design_entangled(rho, 0.20) if kind == "designed" else np.full((6, 6), 0.5)
        P, cost = model._P_lr(r)
        reward = cost / (2 * model.lam)
        expected = model.long_run(r)["mean_wait"]
        P = P.tocoo()
        P.sum_duplicates()
        n = P.shape[0]
        order = np.lexsort((P.col, P.row))
        rows, cols, vals = P.row[order], P.col[order], P.data[order]
        base = os.path.join(out_dir, name)
        body = "".join(f"{s} {d} {v:.17g}\n" for s, d, v in zip(rows.tolist(), cols.tolist(), vals.tolist()))
        open(base + ".tra", "w").write(f"{n} {len(vals)}\n" + body)
        open(base + ".storm.tra", "w").write("dtmc\n" + body)
        open(base + ".lab", "w").write('0="init" 1="deadlock"\n0: 0\n')
        open(base + ".storm.lab", "w").write("#DECLARATION\ninit\n#END\n0 init\n")
        nz = [(i, x) for i, x in enumerate(reward.tolist()) if x != 0.0]
        open(base + ".srew", "w").write(f"{n} {len(nz)}\n" + "".join(f"{i} {x:.17g}\n" for i, x in nz))
        open(base + ".storm.rew", "w").write("".join(f"{i} {x:.17g}\n" for i, x in nz))
        manifest.append({"name": name, "states": n, "transitions": int(len(vals)), "load": rho,
                         "truncation": cap, "expected": expected})
        print(f"{name:22s} {n} states {len(vals)} transitions  expected mean wait {expected:.8f}")
    json.dump(manifest, open(os.path.join(out_dir, "longrun_manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
