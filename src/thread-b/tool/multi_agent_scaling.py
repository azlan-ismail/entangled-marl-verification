"""Item 1: coordination game with 2 to 5 entangled agents, and cost of exact extraction.

For each n: exact joint policy (GHZ state, optimal measurements), per-agent model, and best
classical strategy; overload probability within K rounds; effect of per-qubit depolarising
noise; and the time and size of the exact extraction up to n = 10.

Usage: python multi_agent_scaling.py OUT.json
"""
import itertools
import json
import sys
import time

import numpy as np

import envs
import qmav

LIMIT, K = 3, 20


def overload(env, pi):
    P, _, lab = qmav.build_dtmc(env, pi)
    return qmav.bounded_reachability(P, lab.get("overload", []), K)


def overload_from_win(p_win):
    """Same chain, driven by a per-round success probability (for classical strategies)."""
    dist = np.zeros(LIMIT + 1); dist[0] = 1
    for _ in range(K):
        new = np.zeros_like(dist); new[LIMIT] = dist[LIMIT]
        for b in range(LIMIT):
            new[b + 1] += dist[b] * (1 - p_win)
            new[max(b - 1, 0)] += dist[b] * p_win
        dist = new
    return float(dist[LIMIT])


def study(n):
    env = envs.BacklogGame(n, LIMIT)
    meas = envs.game_measurements(n)
    classical = envs.best_classical_win(env)
    row = {"n": n, "inputs": len(env.inputs), "classical_win": classical,
           "classical_overload": overload_from_win(classical), "noise": []}
    for p in (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25):
        rho = qmav.local_depolarise(qmav.ghz_state(n), p)
        pi = qmav.extract_joint_policy(rho, meas, env.inputs)
        assert qmav.is_no_signalling(pi)
        prod = qmav.product_model(pi)
        row["noise"].append({"p": p, "win": envs.win_probability(env, pi),
                             "overload_exact": overload(env, pi),
                             "win_per_agent": envs.win_probability(env, prod),
                             "overload_per_agent": overload(env, prod)})
    # largest per-qubit noise at which the verified overload is still below classical
    lo, hi = 0.0, 0.6
    for _ in range(40):
        mid = (lo + hi) / 2
        pi = qmav.extract_joint_policy(qmav.local_depolarise(qmav.ghz_state(n), mid), meas, env.inputs)
        if overload(env, pi) < row["classical_overload"]:
            lo = mid
        else:
            hi = mid
    row["max_depolarising_with_advantage"] = lo
    return row


def extraction_cost(n):
    env = envs.BacklogGame(n, LIMIT)
    meas = envs.game_measurements(n)
    rho = qmav.local_depolarise(qmav.ghz_state(n), 0.05)
    t0 = time.perf_counter()
    pi = qmav.extract_joint_policy(rho, meas, env.inputs)
    t = time.perf_counter() - t0
    return {"n": n, "joint_observations": len(env.inputs), "joint_actions": 2 ** n,
            "table_entries": len(env.inputs) * 2 ** n, "per_agent_entries": n * 2 * 2,
            "density_matrix_entries": 4 ** n, "seconds": t,
            "win": envs.win_probability(env, pi)}


def main(out):
    res = {"limit": LIMIT, "K": K, "games": [study(n) for n in (2, 3, 4, 5)],
           "extraction": [extraction_cost(n) for n in range(2, 11)]}
    json.dump(res, open(out, "w"), indent=1)
    for g in res["games"]:
        z = g["noise"][0]
        print(f"n={g['n']}: win exact {z['win']:.3f} per-agent {z['win_per_agent']:.3f} classical {g['classical_win']:.3f} | "
              f"overload exact {z['overload_exact']:.4f} per-agent {z['overload_per_agent']:.4f} classical {g['classical_overload']:.4f} | "
              f"max depolarising {g['max_depolarising_with_advantage']:.3f}")
        print("   noise:", [(x["p"], round(x["win"], 3), round(x["overload_exact"], 3)) for x in g["noise"]])
    for e in res["extraction"]:
        print(f"n={e['n']}: {e['table_entries']} joint entries vs {e['per_agent_entries']} per-agent; "
              f"density matrix {e['density_matrix_entries']}; {e['seconds']:.3f}s")


if __name__ == "__main__":
    main(sys.argv[1])
