"""Export verification models in Storm's explicit format, with the values our solver obtains.

Writes OUT_DIR/<name>.tra, <name>.lab and OUT_DIR/manifest.json.
Usage (from this folder): python export_models.py ../../../results/thread-b/storm_models
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, "..")
import envs
import qmav


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    manifest = []

    def add(name, env, pi, label, K, note):
        P, states, lab = qmav.build_dtmc(env, pi)
        lab.setdefault(label, [])            # declare the label even if unreachable
        n_states = qmav.export_storm(P, lab, os.path.join(out_dir, name))
        manifest.append({"name": name, "states": n_states,
                         "property": f'P=? [ F<={K} "{label}" ]',
                         "expected": qmav.bounded_reachability(P, lab[label], K), "note": note})

    for n in (2, 3, 4):
        env = envs.BacklogGame(n)
        meas = envs.game_measurements(n)
        for p in (0.0, 0.05):
            rho = qmav.local_depolarise(qmav.ghz_state(n), p)
            pi = qmav.extract_joint_policy(rho, meas, env.inputs)
            tag = f"game_n{n}_noise{int(100 * p):02d}"
            add(tag + "_exact", env, pi, "overload", 20, f"{n} agents, depolarising {p}, exact joint policy")
            add(tag + "_peragent", env, qmav.product_model(pi), "overload", 20,
                f"{n} agents, depolarising {p}, per-agent model")

    import queueing_verification as s2
    tha, thb, _ = s2.design_quantum(0.20, restarts=20)
    meas = [{i: qmav.bloch_measurement(tha[i]) for i in range(6)},
            {j: qmav.bloch_measurement(thb[j]) for j in range(6)}]
    pi = qmav.extract_joint_policy(envs.singlet(), meas, list(itertools.product(range(6), repeat=2)))
    qenv = envs.QueueEnv()
    add("queue_load08_exact", qenv, pi, "overflow", 200, "two-router queue, designed entangled, exact joint policy")
    add("queue_load08_peragent", qenv, qmav.product_model(pi), "overflow", 200,
        "two-router queue, designed entangled, per-agent model")

    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    for m in manifest:
        print(f"{m['name']:28s} {m['states']:4d} states  expected {m['expected']:.10f}")


if __name__ == "__main__":
    main(sys.argv[1])
