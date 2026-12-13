"""Train routing policies by RL, then verify the frozen policies.

Training (centralised training, decentralised execution, as in Gardiner et al.):
  * average-cost actor-critic with a tabular centralised critic on the
    post-decision (afterstate) queue, and an all-action policy gradient:
    grad = dP(split|x)/dtheta * (Q(split) - Q(bunch)), with
    Q(.) = immediate cost + V(afterstate); the critic sees (q0, q1) only in training;
  * cost per slot = customer wait incurred + lambda * split indicator;
  * Lagrange multiplier lambda updated by dual ascent so the split rate <= P_BUDGET
    (the throughput budget of the da Silva & Wehner trade-off).
Each router observes only its own job size; the critic is used only in training.

Policy classes (identical algorithm and budget):
  entangled   singlet shared per pair; router k measures along a trainable Bloch
              direction n_k(x). P(split | x1, x2) = (1 + nA.nB) / 2.
  shared_rand trainable shared random variable (L = 4 values) + local stochastic
              policies sigmoid(alpha[l, x]).
  independent local stochastic policies only (L = 1).

Verification of each frozen policy uses the exact joint action distribution,
extracted independently (density matrix for entangled; exact mixture sum for
classical), then the step-2 DTMC (verifier.py).
"""
import itertools
import json
import math
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, ".")
import verifier as V  # noqa: E402

P_BUDGET = 0.20
CAP = 60
N = len(V.SIZES)
CFG = {"slots": 1_500_000, "alpha_v": 0.05, "alpha_eta": 2e-4, "alpha_pi": 1e-2,
       "alpha_pi_final": 1e-3, "alpha_dual": 5e-4, "grad_clip": 5.0, "L": 4,
       "eval_slots": 400_000}


# --------------------------------------------------------------- policies
def bloch(th):
    t, p = th[..., 0], th[..., 1]
    return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)


def dbloch(th):
    t, p = th[0], th[1]
    return (np.array([np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t)]),
            np.array([-np.sin(t) * np.sin(p), np.sin(t) * np.cos(p), 0.0]))


class Entangled:
    name = "entangled"

    def __init__(self, rng):
        self.th = {"A": rng.uniform([0, 0], [math.pi, 2 * math.pi], (N, 2)),
                   "B": rng.uniform([0, 0], [math.pi, 2 * math.pi], (N, 2))}

    def act(self, i, j, rng):
        na, nb = bloch(self.th["A"][i]), bloch(self.th["B"][j])
        c = float(na @ nb)
        split = rng.random() < (1 + c) / 2
        coef = 1 / max(1 + c, 1e-6) if split else -1 / max(1 - c, 1e-6)
        da, db = dbloch(self.th["A"][i]), dbloch(self.th["B"][j])
        grad = {"A": (i, coef * np.array([da[0] @ nb, da[1] @ nb])),
                "B": (j, coef * np.array([db[0] @ na, db[1] @ na]))}
        return split, grad

    def step(self, grad, scale):
        for k in ("A", "B"):
            idx, g = grad[k]
            self.th[k][idx] -= scale * g

    def grad_norm(self, grad):
        return math.sqrt(sum(float(g @ g) for _, g in grad.values()))

    def dsplit(self, i, j):
        """Gradient of P(split | i, j) = (1 + nA.nB)/2 wrt the two directions."""
        na, nb = bloch(self.th["A"][i]), bloch(self.th["B"][j])
        da, db = dbloch(self.th["A"][i]), dbloch(self.th["B"][j])
        return {"A": (i, 0.5 * np.array([da[0] @ nb, da[1] @ nb])),
                "B": (j, 0.5 * np.array([db[0] @ na, db[1] @ na]))}

    step_full = step

    def r_matrix(self):
        """Independent extraction: Born rule on the singlet density matrix."""
        sig = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
               np.diag([1.0, -1.0])]
        psi = np.array([0, 1, -1, 0]) / math.sqrt(2)
        rho = np.outer(psi, psi.conj())
        r = np.zeros((N, N))
        for i, j in itertools.product(range(N), repeat=2):
            ma = [(np.eye(2) + s * sum(n * p for n, p in zip(bloch(self.th["A"][i]), sig))) / 2
                  for s in (1, -1)]
            mb = [(np.eye(2) + s * sum(n * p for n, p in zip(bloch(self.th["B"][j]), sig))) / 2
                  for s in (1, -1)]
            r[i, j] = sum(np.real(np.trace(rho @ np.kron(ma[a], mb[b])))
                          for a, b in ((0, 1), (1, 0)))
        return r

    def product_r(self):
        return np.full((N, N), 0.5)   # singlet marginals are uniform


class SharedRandom:
    def __init__(self, rng, L):
        self.name = "shared_rand" if L > 1 else "independent"
        self.L = L
        self.w = rng.normal(0, 0.1, L)
        self.a = rng.normal(0, 0.5, (L, N))
        self.b = rng.normal(0, 0.5, (L, N))

    def act(self, i, j, rng):
        q = np.exp(self.w - self.w.max()); q /= q.sum()
        l = rng.choice(self.L, p=q)
        pa, pb = 1 / (1 + np.exp(-self.a[l, i])), 1 / (1 + np.exp(-self.b[l, j]))
        oa, ob = rng.random() < pa, rng.random() < pb
        gw = -q.copy(); gw[l] += 1
        grad = (l, i, j, gw, float(oa) - pa, float(ob) - pb)
        return oa != ob, grad

    def step(self, grad, scale):
        l, i, j, gw, ga, gb = grad
        if self.L > 1:
            self.w -= scale * gw
        self.a[l, i] -= scale * ga
        self.b[l, j] -= scale * gb

    def grad_norm(self, grad):
        gw, ga, gb = grad[3], grad[4], grad[5]
        return math.sqrt(float(gw @ gw) * (self.L > 1) + float(np.sum(ga * ga))
                         + float(np.sum(gb * gb)))

    def dsplit(self, i, j):
        """Exact gradient of P(split | i, j) = sum_l q_l s_l(i, j)."""
        q, pa, pb = self.marginals()
        A, B = pa[:, i], pb[:, j]
        s_l = A * (1 - B) + (1 - A) * B
        P = q @ s_l
        gw = q * (s_l - P)
        ga = q * A * (1 - A) * (1 - 2 * B)
        gb = q * B * (1 - B) * (1 - 2 * A)
        return (None, i, j, gw, ga, gb)

    def step_full(self, grad, scale):
        _, i, j, gw, ga, gb = grad
        if self.L > 1:
            self.w -= scale * gw
        self.a[:, i] -= scale * ga
        self.b[:, j] -= scale * gb

    def marginals(self):
        q = np.exp(self.w - self.w.max()); q /= q.sum()
        pa, pb = 1 / (1 + np.exp(-self.a)), 1 / (1 + np.exp(-self.b))
        return q, pa, pb

    def r_matrix(self):
        q, pa, pb = self.marginals()
        return np.einsum("l,li,lj->ij", q, pa, 1 - pb) + \
            np.einsum("l,li,lj->ij", q, 1 - pa, pb)

    def product_r(self):
        q, pa, pb = self.marginals()
        ma, mb = q @ pa, q @ pb
        return ma[:, None] * (1 - mb[None, :]) + (1 - ma[:, None]) * mb[None, :]


# -------------------------------------------------------------- environment
def arrive(q0, q1, split, x1, x2, rng):
    if split:
        if rng.random() < 0.5:
            return q0 + x1, q1 + x2, q0 + q1
        return q0 + x2, q1 + x1, q0 + q1
    if rng.random() < 0.5:
        return q0 + x1 + x2, q1, 2 * q0 + (x1 + x2) / 2
    return q0, q1 + x1 + x2, 2 * q1 + (x1 + x2) / 2


def assign(q0, q1, split, x1, x2):
    """Expected (cost, afterstates) of an action, averaged over the relabelling coin."""
    if split:
        return q0 + q1, [(q0 + x1, q1 + x2), (q0 + x2, q1 + x1)]
    w0, w1 = 2 * q0 + (x1 + x2) / 2, 2 * q1 + (x1 + x2) / 2
    return (w0 + w1) / 2, [(q0 + x1 + x2, q1), (q0, q1 + x1 + x2)]


def train(args):
    cls, seed = args
    rng = np.random.default_rng(seed)
    pol = Entangled(rng) if cls == "entangled" else \
        SharedRandom(rng, CFG["L"] if cls == "shared_rand" else 1)
    VC = CAP + 12
    Vt = np.zeros((VC + 1, VC + 1))           # afterstate values
    cl = lambda u: (min(u[0], VC), min(u[1], VC))  # noqa: E731
    eta, dual = 0.0, 0.0
    q0 = q1 = 0
    prev_u, T = (0, 0), CFG["slots"]
    log = []
    win = {"wait": 0.0, "cust": 0, "split": 0, "pairs": 0}
    t0 = time.time()
    for t in range(T):
        frac = t / T
        a_pi = CFG["alpha_pi"] * (1 - frac) + CFG["alpha_pi_final"] * frac
        cost = 0.0
        if rng.random() < V.LAM:
            i, j = rng.choice(N, p=V.PX), rng.choice(N, p=V.PX)
            x1, x2 = V.SIZES[i], V.SIZES[j]
            # all-action policy gradient from the centralised afterstate critic
            cs, us = assign(q0, q1, True, x1, x2)
            cb, ub = assign(q0, q1, False, x1, x2)
            Qs = cs + dual + 0.5 * (Vt[cl(us[0])] + Vt[cl(us[1])])
            Qb = cb + 0.5 * (Vt[cl(ub[0])] + Vt[cl(ub[1])])
            g = pol.dsplit(i, j)
            gn = pol.grad_norm(g) * abs(Qs - Qb)
            clip = min(1.0, CFG["grad_clip"] / (gn + 1e-12))
            pol.step_full(g, a_pi * (Qs - Qb) * clip)
            # act (sampled, decentralised) and move the real system
            split, _ = pol.act(i, j, rng)
            q0, q1, wt = arrive(q0, q1, split, x1, x2, rng)
            cost = wt + dual * split
            dual = max(0.0, dual + CFG["alpha_dual"] * (split - P_BUDGET))
            win["wait"] += wt; win["cust"] += 2
            win["split"] += split; win["pairs"] += 1
        u = (q0, q1)                           # afterstate (post-decision)
        delta = cost - eta + Vt[cl(u)] - Vt[cl(prev_u)]
        Vt[cl(prev_u)] += CFG["alpha_v"] * delta
        eta += CFG["alpha_eta"] * (cost - eta)
        prev_u = u
        q0, q1 = max(q0 - 1, 0), max(q1 - 1, 0)
        if (t + 1) % 100_000 == 0:
            log.append({"slot": t + 1, "mean_wait": win["wait"] / max(win["cust"], 1),
                        "split_rate": win["split"] / max(win["pairs"], 1),
                        "dual": dual})
            win = {"wait": 0.0, "cust": 0, "split": 0, "pairs": 0}
    train_time = time.time() - t0

    # Frozen-policy Monte Carlo (sampled actions, no learning) as a cross-check.
    erng = np.random.default_rng(seed + 10_000)
    q0 = q1 = 0
    w_tot, cust = 0.0, 0
    for _ in range(CFG["eval_slots"]):
        if erng.random() < V.LAM:
            i, j = erng.choice(N, p=V.PX), erng.choice(N, p=V.PX)
            split, _ = pol.act(i, j, erng)
            q0, q1, wt = arrive(q0, q1, split, V.SIZES[i], V.SIZES[j], erng)
            w_tot += wt; cust += 2
        q0, q1 = max(q0 - 1, 0), max(q1 - 1, 0)

    r, r_prod = pol.r_matrix(), pol.product_r()
    res = {"class": cls, "seed": seed, "train_time_s": train_time,
           "final_dual": dual, "training_log": log,
           "mc_frozen_mean_wait": w_tot / cust,
           "verified_exact": V.verify(r), "verified_product": V.verify(r_prod),
           "r_matrix": r.tolist()}
    if cls == "entangled":
        na, nb = bloch(pol.th["A"]), bloch(pol.th["B"])
        r_formula = (1 + na @ nb.T) / 2
        res["extraction_check_max_abs_diff"] = float(np.abs(r_formula - r).max())
    return res


def main(out_path, seeds):
    jobs = [(c, 1000 * k + s) for k, c in enumerate(["entangled", "shared_rand",
                                                      "independent"])
            for s in range(seeds)]
    with Pool(2) as pool:
        results = pool.map(train, jobs, chunksize=1)
    with open(out_path, "w") as fh:
        json.dump({"config": CFG, "p_budget": P_BUDGET, "runs": results}, fh)
    for r in results:
        e = r["verified_exact"]
        print(f"{r['class']:12s} seed {r['seed']:5d}  split {e['split_rate']:.3f}  "
              f"wait {e['mean_wait']:.3f} (MC {r['mc_frozen_mean_wait']:.3f})  "
              f"P1 {e['P1_overflow']:.3f}  {r['train_time_s']:.0f}s")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        CFG["slots"], CFG["eval_slots"] = 200_000, 50_000
        for c in ("entangled", "shared_rand", "independent"):
            r = train((c, 1))
            print(c, json.dumps({k: r[k] for k in ("verified_exact", "mc_frozen_mean_wait",
                                                    "train_time_s", "final_dual")}),
                  r["training_log"][-1], r.get("extraction_check_max_abs_diff"))
    else:
        main(sys.argv[1], int(sys.argv[2]))
