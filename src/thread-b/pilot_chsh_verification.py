"""Does dropping inter-agent correlation change verification verdicts?

Two routers (Alice, Bob) share an entangled pair. Each round each router sees a
private binary signal (x, y), measures its qubit in a signal-dependent basis and
dispatches to server a or b in {0, 1}. Coordination succeeds when a XOR b == x AND y
(the CHSH rule). Failures add one unit of backlog; successes drain one unit.

The joint action distribution is extracted from the density matrix (Born rule),
composed with the backlog dynamics into a DTMC, and two bounded properties are
computed exactly by dynamic programming:

  P1  overload:   P(backlog reaches T within K rounds)
  P2  collisions: P(at least m same-server dispatches within K rounds)

Models compared: exact joint (entangled), product of the same marginals,
best shared-randomness strategy, and the exact joint under Werner noise.
Cross-checks: brute-force path enumeration and Born-rule Monte Carlo sampling.

NOTE: the policy is the analytically optimal CHSH strategy, not a trained one.
"""
import itertools
import json
import math
import sys

import numpy as np

# ---------------------------------------------------------------- quantum part
I2 = np.eye(2)
Z = np.diag([1.0, -1.0])
X = np.array([[0.0, 1.0], [1.0, 0.0]])
PHI_PLUS = np.array([1, 0, 0, 1]) / math.sqrt(2)

ALICE_ANGLES = {0: 0.0, 1: math.pi / 2}
BOB_ANGLES = {0: math.pi / 4, 1: -math.pi / 4}


def projectors(theta):
    """Projectors onto outcomes 0/1 of observable cos(t)Z + sin(t)X."""
    obs = math.cos(theta) * Z + math.sin(theta) * X
    return [(I2 + obs) / 2, (I2 - obs) / 2]


def werner(v):
    return v * np.outer(PHI_PLUS, PHI_PLUS) + (1 - v) * np.eye(4) / 4


def joint_policy(rho):
    """pi[x, y, a, b] = tr(rho (M_a|x  (x)  M_b|y))."""
    pi = np.zeros((2, 2, 2, 2))
    for x, y in itertools.product((0, 1), repeat=2):
        pa, pb = projectors(ALICE_ANGLES[x]), projectors(BOB_ANGLES[y])
        for a, b in itertools.product((0, 1), repeat=2):
            pi[x, y, a, b] = np.real(np.trace(rho @ np.kron(pa[a], pb[b])))
    assert np.allclose(pi.sum(axis=(2, 3)), 1.0)
    return pi


def product_of_marginals(pi):
    """Keep each router's local marginal; discard the correlation."""
    pa = pi.sum(axis=3)  # [x, y, a]
    pb = pi.sum(axis=2)  # [x, y, b]
    # no-signalling: Alice's marginal must not depend on y, Bob's not on x
    assert np.allclose(pa[:, 0], pa[:, 1]) and np.allclose(pb[0], pb[1])
    return np.einsum("xya,xyb->xyab", pa, pb)


def best_shared_randomness():
    """Best classical correlated strategy = best deterministic local pair."""
    best, best_pi = -1, None
    for fa in itertools.product((0, 1), repeat=2):
        for fb in itertools.product((0, 1), repeat=2):
            pi = np.zeros((2, 2, 2, 2))
            for x, y in itertools.product((0, 1), repeat=2):
                pi[x, y, fa[x], fb[y]] = 1.0
            w = win_prob(pi)
            if w > best + 1e-12:
                best, best_pi = w, pi
    return best_pi


# ----------------------------------------------------------- per-round labels
def win_prob(pi):
    return sum(0.25 * pi[x, y, a, b]
               for x, y, a, b in itertools.product((0, 1), repeat=4)
               if (a ^ b) == (x & y))


def collision_prob(pi):
    return sum(0.25 * pi[x, y, a, a]
               for x, y, a in itertools.product((0, 1), repeat=3))


# ------------------------------------------------------------- DTMC checking
def p_overload(p_fail, T, K):
    """DP over backlog states 0..T (T absorbing)."""
    dist = np.zeros(T + 1)
    dist[0] = 1.0
    for _ in range(K):
        new = np.zeros_like(dist)
        new[T] += dist[T]
        for b in range(T):
            new[b + 1] += dist[b] * p_fail
            new[max(b - 1, 0)] += dist[b] * (1 - p_fail)
        dist = new
    return dist[T]


def p_collisions(p_col, m, K):
    """DP over collision counts 0..m (m absorbing)."""
    dist = np.zeros(m + 1)
    dist[0] = 1.0
    for _ in range(K):
        new = np.zeros_like(dist)
        new[m] += dist[m]
        for c in range(m):
            new[c + 1] += dist[c] * p_col
            new[c] += dist[c] * (1 - p_col)
        dist = new
    return dist[m]


def brute_force_overload(p_fail, T, K):
    total = 0.0
    for seq in itertools.product((0, 1), repeat=K):
        b, hit = 0, False
        for f in seq:
            b = b + 1 if f else max(b - 1, 0)
            if b >= T:
                hit = True
                break
        if hit:
            k = sum(seq)
            total += p_fail ** k * (1 - p_fail) ** (K - k)
    return total


def monte_carlo(rho, T, K, m, episodes, rng):
    """Sample actual measurement outcomes from the Born rule."""
    pi = joint_policy(rho)
    flat = pi.reshape(4, 4)  # row = 2x+y, column = 2a+b
    over = coll = 0
    for _ in range(episodes):
        xs = rng.integers(0, 2, K)
        ys = rng.integers(0, 2, K)
        b = c = 0
        hit = False
        for x, y in zip(xs, ys):
            ab = rng.choice(4, p=flat[2 * x + y])
            a, bb = divmod(ab, 2)
            c += a == bb
            fail = (a ^ bb) != (x & y)
            b = b + 1 if fail else max(b - 1, 0)
            hit = hit or b >= T
        over += hit
        coll += c >= m
    return over / episodes, coll / episodes


# ----------------------------------------------------------------------- main
def main(out_dir):
    T, K, m = 3, 20, 12
    exact = joint_policy(werner(1.0))
    models = {
        "exact_entangled": exact,
        "product_of_marginals": product_of_marginals(exact),
        "best_shared_randomness": best_shared_randomness(),
    }
    results = {"params": {"T": T, "K": K, "m": m}, "models": {}}
    for name, pi in models.items():
        pf, pc = 1 - win_prob(pi), collision_prob(pi)
        results["models"][name] = {
            "win_prob": win_prob(pi),
            "fail_prob_per_round": pf,
            "collision_prob_per_round": pc,
            "P1_overload": p_overload(pf, T, K),
            "P2_collisions": p_collisions(pc, m, K),
        }

    # Cross-checks on the exact model
    pf_exact = 1 - win_prob(exact)
    Kb = 14
    results["crosscheck"] = {
        "dp_vs_bruteforce_K14_abs_diff":
            abs(p_overload(pf_exact, T, Kb) - brute_force_overload(pf_exact, T, Kb)),
    }
    mc_over, mc_coll = monte_carlo(werner(1.0), T, K, m, 40000,
                                   np.random.default_rng(20261123))
    results["crosscheck"]["monte_carlo_40k"] = {"P1": mc_over, "P2": mc_coll}

    # Noise sweep: Werner visibility v
    classical_p1 = results["models"]["best_shared_randomness"]["P1_overload"]
    sweep = []
    for v in np.linspace(0.5, 1.0, 101):
        pi = joint_policy(werner(v))
        sweep.append({"v": float(v),
                      "P1_exact": p_overload(1 - win_prob(pi), T, K),
                      "P1_product": p_overload(
                          1 - win_prob(product_of_marginals(pi)), T, K)})
    above = [s["v"] for s in sweep if s["P1_exact"] < classical_p1]
    results["noise"] = {
        "classical_P1_bound": classical_p1,
        "min_visibility_beating_classical_on_grid": min(above) if above else None,
        "analytic_threshold_1_over_sqrt2": 1 / math.sqrt(2),
    }

    with open(f"{out_dir}/pilot_results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    plot(sweep, classical_p1, results, out_dir)
    print(json.dumps(results, indent=2))


def plot(sweep, classical_p1, results, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = [s["v"] for s in sweep]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(v, [s["P1_exact"] for s in sweep], color="#2a6f97", lw=2,
            label="Exact joint policy (entangled, Werner noise)")
    ax.plot(v, [s["P1_product"] for s in sweep], color="#c44536", lw=2,
            ls="--", label="Product of marginals (correlation dropped)")
    ax.axhline(classical_p1, color="#6c757d", lw=1.2, ls=":",
               label="Best shared-randomness strategy")
    ax.axvline(1 / math.sqrt(2), color="#adb5bd", lw=0.8)
    ax.text(1 / math.sqrt(2) + 0.005, 0.05, "v = 1/√2", color="#6c757d",
            fontsize=8)
    p = results["params"]
    ax.set_xlabel("Werner visibility v of the shared pair (1 = noiseless)")
    ax.set_ylabel(f"P(backlog reaches {p['T']} within {p['K']} rounds)")
    ax.set_ylim(0, 1)
    ax.set_xlim(0.5, 1.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center left")
    ax.set_title("Overload probability by model of the joint policy",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/pilot_overload_vs_noise.png", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
