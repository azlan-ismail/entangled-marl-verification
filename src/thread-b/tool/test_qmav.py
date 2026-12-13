"""Regression tests: qmav must reproduce the values reported in the paper.
Run from this folder:  python test_qmav.py"""
import itertools
import math
import sys

import numpy as np

sys.path.insert(0, "..")
import envs
import qmav


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got:.6f} (expected {want:.6f})")
    return ok


def main():
    ok = True
    # Coordination game, n = 2 (Table 1 of the paper)
    env = envs.BacklogGame(2)
    pi = qmav.extract_joint_policy(qmav.ghz_state(2), envs.game_measurements(2), env.inputs)
    ok &= qmav.is_no_signalling(pi)
    ok &= check("CHSH win probability", envs.win_probability(env, pi), math.cos(math.pi / 8) ** 2, 1e-12)
    P, _, lab = qmav.build_dtmc(env, pi)
    ok &= check("overload, exact joint", qmav.bounded_reachability(P, lab["overload"], 20), 0.0529689278, 1e-9)
    Pp, _, labp = qmav.build_dtmc(env, qmav.product_model(pi))
    ok &= check("overload, per-agent", qmav.bounded_reachability(Pp, labp["overload"], 20), 0.8483943939, 1e-9)
    ok &= check("best classical win", envs.best_classical_win(env), 0.75, 1e-12)

    # Two-router queue, designed entangled strategy at split rate 0.20 (Table 2)
    import queueing_verification as s2
    import verifier as V
    tha, thb, pi_q = s2.design_quantum(0.20, restarts=20)
    meas = [{i: qmav.bloch_measurement(tha[i]) for i in range(6)},
            {j: qmav.bloch_measurement(thb[j]) for j in range(6)}]
    obs = list(itertools.product(range(6), repeat=2))
    pi = qmav.extract_joint_policy(envs.singlet(), meas, obs)
    r = np.array([[pi[(i, j)][0, 1] + pi[(i, j)][1, 0] for j in range(6)] for i in range(6)])
    ok &= check("split matrix vs step-2 extraction", float(np.abs(r - s2.split_prob(pi_q)).max()), 0.0, 1e-9)
    qenv = envs.QueueEnv()
    P, states, lab = qmav.build_dtmc(qenv, pi)
    ok &= check("queue overflow, exact joint", qmav.bounded_reachability(P, lab["overflow"], 200),
                V.p_overflow(s2.split_prob(pi_q)), 1e-10)
    Pp, _, labp = qmav.build_dtmc(qenv, qmav.product_model(pi))
    ok &= check("queue overflow, per-agent", qmav.bounded_reachability(Pp, labp["overflow"], 200), 0.4629, 1e-3)

    # Noise helpers
    rho = qmav.local_depolarise(qmav.ghz_state(3), 0.1)
    ok &= check("depolarised state has trace 1", float(np.real(np.trace(rho))), 1.0, 1e-12)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
