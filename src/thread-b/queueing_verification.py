"""Verify entanglement-coordinated routing on a queueing DTMC.

Discrete-time version of the da Silva & Wehner (Phys. Rev. A 113, 062611, 2026)
two-router / two-server problem, used by Gardiner et al. (arXiv 2602.08965).

  * Each slot a customer pair arrives with probability LAM (one customer per router).
  * Job sizes are i.i.d. on {1..6} work units (truncated geometric, mean ~1.9).
  * Router A sees only x1, router B only x2. Each outputs o in {0,1}.
    o_A != o_B  -> pair is SPLIT across the two servers;
    o_A == o_B  -> pair is BUNCHED on one server.
    A uniform server relabelling (part of the environment) picks which server.
  * Each server holds its remaining work q and serves 1 unit per slot (FCFS).
  * A customer waits for the work already ahead of it on its server.

Strategies are DESIGNED on the paper's splitting-benefit surrogate
w(x1,x2) = c1*x1*x2 + c2*(x1+x2) at a fixed splitting rate p, then VERIFIED on
the actual queue DTMC. The joint policy enters the dynamics only through
r(x1,x2) = P(split | x1, x2), extracted from the density matrix.

Models of the deployed joint policy that are verified:
  exact_entangled        Born-rule joint distribution (singlet, Werner noise v)
  product_of_marginals   same local marginals, correlation dropped
  best_classical         optimal shared-randomness strategy at the same p (LP)
  classical_product      product of the classical strategy's marginals
  centralised            full-information optimum at the same p (upper reference)

Properties:
  P1  P(some server's backlog reaches QO within K slots), from empty
  P2  long-run mean customer wait (stationary distribution)
"""
import itertools
import json
import math
import sys

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve

SIZES = np.arange(1, 7)
PX = 0.5 ** SIZES / (0.5 ** SIZES).sum()
MEAN_X = float((SIZES * PX).sum())
RHO = 0.8
LAM = RHO / MEAN_X                   # per-server load = LAM * E[X] = RHO
C1, C2 = LAM / (2 * (1 - RHO)), 0.25
W = C1 * np.outer(SIZES, SIZES) + C2 * (SIZES[:, None] + SIZES[None, :])
PXX = np.outer(PX, PX)
P_TARGET = 0.20
QO, K = 20, 200                       # overflow threshold and horizon (slots)
QCAP = 60                             # truncation for the long-run analysis

# ------------------------------------------------------------ quantum policy
I2 = np.eye(2)
Z = np.diag([1.0, -1.0])
X = np.array([[0.0, 1.0], [1.0, 0.0]])
PSI_MINUS = np.array([0, 1, -1, 0]) / math.sqrt(2)


def proj(theta):
    obs = math.cos(theta) * Z + math.sin(theta) * X
    return [(I2 + obs) / 2, (I2 - obs) / 2]


def rho_werner(v):
    return v * np.outer(PSI_MINUS, PSI_MINUS) + (1 - v) * np.eye(4) / 4


def joint_from_state(rho, tha, thb):
    """pi[x1, x2, oA, oB] = tr(rho M_oA|x1 (x) M_oB|x2)."""
    n = len(SIZES)
    pi = np.zeros((n, n, 2, 2))
    for i, j in itertools.product(range(n), repeat=2):
        pa, pb = proj(tha[i]), proj(thb[j])
        for a, b in itertools.product((0, 1), repeat=2):
            pi[i, j, a, b] = np.real(np.trace(rho @ np.kron(pa[a], pb[b])))
    return pi


def split_prob(pi):
    return pi[:, :, 0, 1] + pi[:, :, 1, 0]


def product_split(pi):
    ma = pi.sum(axis=3)[:, 0, 0]       # P(oA=0 | x1)  (no-signalling)
    mb = pi.sum(axis=2)[0, :, 0]       # P(oB=0 | x2)
    assert np.allclose(pi.sum(axis=3)[:, :, 0], ma[:, None])
    assert np.allclose(pi.sum(axis=2)[:, :, 0], mb[None, :])
    return ma[:, None] * (1 - mb[None, :]) + (1 - ma[:, None]) * mb[None, :]


def design_quantum(p, restarts=40, seed=20261123):
    """Maximise E[r w] s.t. E[r] = p over measurement angles (singlet)."""
    rng = np.random.default_rng(seed)
    n = len(SIZES)

    def r_of(t):
        d = t[:n][:, None] - t[n:][None, :]
        return (1 + np.cos(d)) / 2        # singlet: P(oA != oB)

    best = None
    for _ in range(restarts):
        res = minimize(lambda t: -(PXX * r_of(t) * W).sum(),
                       rng.uniform(0, 2 * math.pi, 2 * n), method="SLSQP",
                       constraints=[{"type": "eq",
                                     "fun": lambda t: (PXX * r_of(t)).sum() - p}],
                       options={"maxiter": 2000, "ftol": 1e-12})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    t = best.x
    pi = joint_from_state(rho_werner(1.0), t[:n], t[n:])
    assert np.allclose(split_prob(pi), r_of(t), atol=1e-9)
    return t[:n], t[n:], pi


# ----------------------------------------------------------- classical policy
def design_classical(p):
    """Optimal shared-randomness mixture of deterministic local strategies."""
    n = len(SIZES)
    strategies = list(itertools.product((0, 1), repeat=n))
    pairs, vals, rates = [], [], []
    for fa in strategies:
        for fb in strategies:
            r = (np.array(fa)[:, None] != np.array(fb)[None, :]).astype(float)
            pairs.append((fa, fb))
            vals.append((PXX * r * W).sum())
            rates.append((PXX * r).sum())
    res = linprog(-np.array(vals), A_eq=np.vstack([rates, np.ones(len(vals))]),
                  b_eq=[p, 1.0], bounds=(0, None), method="highs")
    pi = np.zeros((n, n, 2, 2))
    for mu, (fa, fb) in zip(res.x, pairs):
        if mu > 1e-12:
            for i, j in itertools.product(range(n), repeat=2):
                pi[i, j, fa[i], fb[j]] += mu
    return pi, -res.fun


def design_centralised(p):
    res = linprog(-(PXX * W).ravel(), A_eq=[PXX.ravel()], b_eq=[p],
                  bounds=(0, 1), method="highs")
    return res.x.reshape(W.shape), -res.fun


# ------------------------------------------------------------ DTMC transitions
def step_outcomes(r):
    """List of (prob, add_to_server0, add_to_server1, wait_fn) per slot."""
    out = [(1 - LAM, None)]
    for i, j in itertools.product(range(len(SIZES)), repeat=2):
        x1, x2, base = SIZES[i], SIZES[j], LAM * PXX[i, j]
        s = r[i, j]
        if s > 0:
            out += [(base * s / 2, ("split", x1, x2)),
                    (base * s / 2, ("split", x2, x1))]
        if s < 1:
            out += [(base * (1 - s) / 2, ("bunch0", x1, x2)),
                    (base * (1 - s) / 2, ("bunch1", x1, x2))]
    return out


def apply(q0, q1, ev):
    """Return (q0', q1' after arrivals, total wait incurred)."""
    if ev is None:
        return q0, q1, 0.0
    kind, a, b = ev
    if kind == "split":
        return q0 + a, q1 + b, q0 + q1
    if kind == "bunch0":
        return q0 + a + b, q1, 2 * q0 + (a + b) / 2
    return q0, q1 + a + b, 2 * q1 + (a + b) / 2


def serve(q):
    return max(q - 1, 0)


def p_overflow(r):
    """P(max backlog >= QO within K slots), DP over capped states."""
    outs = step_outcomes(r)
    n = QO + 1
    absorb = n * n                    # extra absorbing index
    dist = np.zeros(n * n + 1)
    dist[0] = 1.0
    rows, cols, vals = [], [], []
    for q0, q1 in itertools.product(range(QO), repeat=2):
        s = q0 * n + q1
        for pr, ev in outs:
            a0, a1, _ = apply(q0, q1, ev)
            if a0 >= QO or a1 >= QO:
                d = absorb
            else:
                d = serve(a0) * n + serve(a1)
            rows.append(s); cols.append(d); vals.append(pr)
    rows.append(absorb); cols.append(absorb); vals.append(1.0)
    P = csr_matrix((vals, (rows, cols)), shape=(n * n + 1, n * n + 1))
    for _ in range(K):
        dist = P.T @ dist
    return float(dist[absorb]), P


def long_run(r):
    """Stationary mean wait per customer and server-idle fraction."""
    outs = step_outcomes(r)
    n = QCAP + 1
    rows, cols, vals = [], [], []
    wait = np.zeros(n * n)
    idle = np.zeros(n * n)
    clipped = 0.0
    for q0, q1 in itertools.product(range(n), repeat=2):
        s = q0 * n + q1
        idle[s] = (q0 == 0) + (q1 == 0)
        for pr, ev in outs:
            a0, a1, wt = apply(q0, q1, ev)
            wait[s] += pr * wt
            d = min(serve(a0), QCAP) * n + min(serve(a1), QCAP)
            rows.append(s); cols.append(d); vals.append(pr)
    P = csr_matrix((vals, (rows, cols)), shape=(n * n, n * n))
    A = (P.T - identity(n * n)).tolil()
    A[0, :] = 1.0
    b = np.zeros(n * n); b[0] = 1.0
    pi = spsolve(A.tocsr(), b)
    edge = sum(pi[q0 * n + q1] for q0, q1 in itertools.product(range(n), repeat=2)
               if max(q0, q1) >= QCAP - 6)
    return {"mean_wait": float(pi @ wait / (2 * LAM)),
            "idle_fraction": float(pi @ idle / 2),
            "truncation_edge_mass": float(edge)}


def simulate(pi_joint, episodes, rng):
    """Born-rule Monte Carlo of the full process, sampling outcomes o_A, o_B."""
    n = len(SIZES)
    flat = pi_joint.reshape(n * n, 4)
    hits = 0
    for _ in range(episodes):
        q = [0, 0]
        for _ in range(K):
            if rng.random() < LAM:
                i, j = rng.choice(n, p=PX), rng.choice(n, p=PX)
                ab = rng.choice(4, p=flat[i * n + j])
                oa, ob = divmod(ab, 2)
                c = rng.integers(0, 2)
                sa, sb = oa ^ c, ob ^ c
                q[sa] += SIZES[i]; q[sb] += SIZES[j]
                if max(q) >= QO:
                    hits += 1
                    break
            q = [serve(q[0]), serve(q[1])]
    return hits / episodes


def export_storm(P, out_dir):
    """Explicit-format DTMC for Storm: storm --explicit model.tra model.lab."""
    P = P.tocoo()
    with open(f"{out_dir}/overflow_model.tra", "w") as fh:
        fh.write("dtmc\n")
        for s, d, v in sorted(zip(P.row, P.col, P.data)):
            fh.write(f"{s} {d} {v:.17g}\n")
    absorb = P.shape[0] - 1
    with open(f"{out_dir}/overflow_model.lab", "w") as fh:
        fh.write('#DECLARATION\ninit overflow\n#END\n0 init\n'
                 f"{absorb} overflow\n")


# ----------------------------------------------------------------------- main
def main(out_dir):
    tha, thb, pi_q = design_quantum(P_TARGET)
    pi_c, val_c = design_classical(P_TARGET)
    r_cent, val_cent = design_centralised(P_TARGET)
    r_q = split_prob(pi_q)
    val_q = float((PXX * r_q * W).sum())

    models = {
        "exact_entangled": r_q,
        "product_of_marginals": product_split(pi_q),
        "best_classical": split_prob(pi_c),
        "classical_product": product_split(pi_c),
        "centralised": r_cent,
    }
    out = {"params": {"rho": RHO, "lambda_pair_per_slot": LAM, "mean_size": MEAN_X,
                      "p_target": P_TARGET, "QO": QO, "K": K, "QCAP": QCAP},
           "design_objective_E_rw": {"quantum": val_q, "classical": val_c,
                                     "centralised": val_cent},
           "models": {}}
    P_exact = None
    for name, r in models.items():
        p1, P = p_overflow(r)
        if name == "exact_entangled":
            P_exact = P
        out["models"][name] = {"split_rate": float((PXX * r).sum()),
                               "P1_overflow": p1, **long_run(r)}

    rng = np.random.default_rng(7)
    out["crosscheck_monte_carlo_P1_exact_20k"] = simulate(pi_q, 20000, rng)
    export_storm(P_exact, out_dir)

    # Noise sweep: deployed angles fixed, shared state degrades (Werner v).
    sweep = []
    for v in np.round(np.linspace(0.0, 1.0, 41), 4):
        r_v = split_prob(joint_from_state(rho_werner(v), tha, thb))
        p_v = float((PXX * r_v).sum())
        pi_cv, _ = design_classical(p_v)
        lr_q, lr_c = long_run(r_v), long_run(split_prob(pi_cv))
        sweep.append({"v": float(v), "split_rate": p_v,
                      "wait_entangled": lr_q["mean_wait"],
                      "wait_best_classical_same_rate": lr_c["mean_wait"],
                      "P1_entangled": p_overflow(r_v)[0],
                      "P1_best_classical_same_rate": p_overflow(split_prob(pi_cv))[0]})
    out["noise_sweep"] = sweep
    adv = [s["v"] for s in sweep
           if s["wait_entangled"] < s["wait_best_classical_same_rate"] - 1e-9]
    out["min_visibility_with_wait_advantage"] = min(adv) if adv else None

    with open(f"{out_dir}/queueing_results.json", "w") as fh:
        json.dump(out, fh, indent=2)
    summary = {k: v for k, v in out.items() if k != "noise_sweep"}
    print(json.dumps(summary, indent=2))
    plot(out, out_dir)


def plot(out, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = out["noise_sweep"]
    v = [x["v"] for x in s]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ax[0].plot(v, [x["wait_entangled"] for x in s], color="#2a6f97", lw=2,
               label="Entangled routers (exact joint)")
    ax[0].plot(v, [x["wait_best_classical_same_rate"] for x in s], color="#6c757d",
               lw=1.5, ls=":", label="Best classical at same split rate")
    ax[0].set_xlabel("Werner visibility v of the shared pair")
    ax[0].set_ylabel("Long-run mean wait (slots)")
    ax[0].legend(frameon=False, fontsize=8)
    names = {"exact_entangled": "Exact entangled",
             "product_of_marginals": "Product of marginals",
             "best_classical": "Best classical",
             "classical_product": "Classical, product",
             "centralised": "Centralised optimum"}
    m = out["models"]
    keys = list(names)
    ax[1].barh([names[k] for k in keys], [m[k]["P1_overflow"] for k in keys],
               color=["#2a6f97", "#c44536", "#6c757d", "#e09f3e", "#adb5bd"])
    ax[1].invert_yaxis()
    ax[1].set_xlabel(f"P(backlog ≥ {out['params']['QO']} within "
                     f"{out['params']['K']} slots)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_title("Verified wait under noise", fontsize=10, loc="left")
    ax[1].set_title("Verified overflow risk, noiseless", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/queueing_verification.png", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
