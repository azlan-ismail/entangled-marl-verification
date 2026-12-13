"""Export the verification models in PRISM's explicit format, with the values our solver obtains.

Writes OUT_DIR/<name>.tra, <name>.lab, the property files, manifest.json, run_all.sh and run_all.bat.
Usage (from this folder): python export_prism_models.py ../../../results/thread-b/prism_models
"""
import itertools
import json
import os
import sys

sys.path.insert(0, "..")
import envs
import qmav

PROPS = {"overload20.props": 'P=? [ F<=20 "overload" ]', "overflow200.props": 'P=? [ F<=200 "overflow" ]'}


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for fname, text in PROPS.items():
        open(os.path.join(out_dir, fname), "w").write(text + "\n")
    manifest = []

    def add(name, env, pi, label, K, props, note):
        P, _, lab = qmav.build_dtmc(env, pi)
        lab.setdefault(label, [])
        n_states = qmav.export_prism(P, lab, os.path.join(out_dir, name))
        manifest.append({"name": name, "states": n_states, "properties_file": props,
                         "property": PROPS[props],
                         "expected": qmav.bounded_reachability(P, lab[label], K), "note": note})

    for n in (2, 3, 4):
        env = envs.BacklogGame(n)
        meas = envs.game_measurements(n)
        for p in (0.0, 0.05):
            pi = qmav.extract_joint_policy(qmav.local_depolarise(qmav.ghz_state(n), p), meas, env.inputs)
            tag = f"game_n{n}_noise{int(100 * p):02d}"
            add(tag + "_exact", env, pi, "overload", 20, "overload20.props",
                f"{n} agents, depolarising {p}, exact joint policy")
            add(tag + "_peragent", env, qmav.product_model(pi), "overload", 20, "overload20.props",
                f"{n} agents, depolarising {p}, per-agent model")

    import queueing_verification as s2
    tha, thb, _ = s2.design_quantum(0.20, restarts=20)
    meas = [{i: qmav.bloch_measurement(tha[i]) for i in range(6)},
            {j: qmav.bloch_measurement(thb[j]) for j in range(6)}]
    pi = qmav.extract_joint_policy(envs.singlet(), meas, list(itertools.product(range(6), repeat=2)))
    qenv = envs.QueueEnv()
    add("queue_load08_exact", qenv, pi, "overflow", 200, "overflow200.props",
        "two-router queue, designed entangled, exact joint policy")
    add("queue_load08_peragent", qenv, qmav.product_model(pi), "overflow", 200, "overflow200.props",
        "two-router queue, designed entangled, per-agent model")
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)

    sh = ["#!/bin/sh", "# Runs PRISM on every model. Usage: sh run_all.sh   (set PRISM=/path/to/bin/prism if needed)",
          'PRISM="${PRISM:-prism}"', ""]
    bat = ["@echo off", "rem Runs PRISM on every model. Usage: run_all.bat",
           "rem If prism is not on the PATH, first run:  set PRISM=C:\\path\\to\\prism\\bin\\prism.bat",
           'if "%PRISM%"=="" set PRISM=prism', ""]
    for m in manifest:
        args = f"-importtrans {m['name']}.tra -importlabels {m['name']}.lab -dtmc {m['properties_file']}"
        sh += [f"echo \"{m['name']}  expected {m['expected']:.8f}\"", f"\"$PRISM\" {args} | grep '^Result'", "echo"]
        bat += [f"echo {m['name']}  expected {m['expected']:.8f}", f"call \"%PRISM%\" {args} | findstr /B \"Result\"", "echo."]
    open(os.path.join(out_dir, "run_all.sh"), "w").write("\n".join(sh) + "\n")
    open(os.path.join(out_dir, "run_all.bat"), "w", newline="\r\n").write("\n".join(bat) + "\n")
    for m in manifest:
        print(f"{m['name']:28s} {m['states']:4d} states  expected {m['expected']:.10f}")


if __name__ == "__main__":
    main(sys.argv[1])
