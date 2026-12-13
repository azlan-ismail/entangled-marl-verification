"""Numerical sanity checks for the soundness results in
the paper (random small systems).

  P2  additively separable transitions  -> product model has the same chain
  P3  factorised dynamics + local observations + no-signalling policy
      -> properties of ONE agent's component agree; joint properties need not
  T4  two-direction witness (anti-correlated routers)
  P5  |Pr_pi - Pr_prod| <= K * eps  for bounded reachability
  T6  separating environment for a nonlocal policy (CHSH)
"""
import itertools
import math

import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(20261123)
I2, Z, X = np.eye(2), np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [1.0, 0.0]])


def proj(t):
    o = math.cos(t) * Z + math.sin(t) * X
    return [(I2 + o) / 2, (I2 - o) / 2]


def entangled_policy(theta, ang_a, ang_b):
    """pi[oa, ob, a, b] from cos(theta)|00> + sin(theta)|11> (non-uniform marginals)."""
    psi = np.array([math.cos(theta), 0, 0, math.sin(theta)])
    rho = np.outer(psi, psi)
    pi = np.zeros((len(ang_a), len(ang_b), 2, 2))
    for i, j in itertools.product(range(len(ang_a)), range(len(ang_b))):
        for a, b in itertools.product((0, 1), repeat=2):
            pi[i, j, a, b] = np.trace(rho @ np.kron(proj(ang_a[i])[a], proj(ang_b[j])[b]))
    return pi


def product(pi):
    ma, mb = pi.sum(3), pi.sum(2)
    assert np.allclose(ma[:, 0], ma[:, 1]) and np.allclose(mb[0], mb[1])  # no-signalling
    return np.einsum("xya,xyb->xyab", ma, mb)


def stoch(*shape):
    m = rng.random(shape)
    return m / m.sum(-1, keepdims=True)


def reach(P, target, K, init=0):
    P = P.copy()
    P[target] = 0
    P[target, target] = 1
    d = np.zeros(len(P)); d[init] = 1
    for _ in range(K):
        d = d @ P
    return d[target].sum()


def check_p2(trials=200):
    worst = 0.0
    for _ in range(trials):
        nS = 4
        pi = entangled_policy(rng.uniform(0.2, 1.2), rng.uniform(0, 6, 2), rng.uniform(0, 6, 2))
        obs = rng.integers(0, 2, (nS, 2))                       # o_i = g_i(s)
        f1, f2 = stoch(nS, 2, nS), stoch(nS, 2, nS)             # f_i(s'|s,a_i)
        Ps = []
        for p in (pi, product(pi)):
            P = np.zeros((nS, nS))
            for s in range(nS):
                for a, b in itertools.product((0, 1), repeat=2):
                    P[s] += p[obs[s, 0], obs[s, 1], a, b] * 0.5 * (f1[s, a] + f2[s, b])
            Ps.append(P)
        worst = max(worst, np.abs(Ps[0] - Ps[1]).max())
    return worst


def factorised_chain(p, T1, T2, O1, O2):
    n = T1.shape[0]
    P = np.zeros((n * n, n * n))
    for s1, s2 in itertools.product(range(n), repeat=2):
        for o1, o2, a, b in itertools.product((0, 1), repeat=4):
            w = O1[s1, o1] * O2[s2, o2] * p[o1, o2, a, b]
            P[s1 * n + s2] += w * np.kron(T1[s1, a], T2[s2, b])
    return P


def check_p3_p5(trials=200, K=12):
    n = 3
    local, joint, bound_ok, tight, tight_sharp, sharp_ok = 0.0, 0.0, True, 0.0, 0.0, True
    for _ in range(trials):
        pi = entangled_policy(rng.uniform(0.2, 1.2), rng.uniform(0, 6, 2), rng.uniform(0, 6, 2))
        T1, T2, O1, O2 = stoch(n, 2, n), stoch(n, 2, n), stoch(n, 2), stoch(n, 2)
        Pe, Pp = factorised_chain(pi, T1, T2, O1, O2), factorised_chain(product(pi), T1, T2, O1, O2)
        loc = np.array([s1 == 2 for s1, s2 in itertools.product(range(n), repeat=2)])
        both = np.array([s1 == 2 and s2 == 2 for s1, s2 in itertools.product(range(n), repeat=2)])
        local = max(local, abs(reach(Pe, loc, K) - reach(Pp, loc, K)))
        dj = abs(reach(Pe, both, K) - reach(Pp, both, K))
        joint = max(joint, dj)
        eps = 0.5 * np.abs(Pe - Pp)[~both].sum(1).max()
        bound_ok &= dj <= K * eps + 1e-12
        tight = max(tight, dj / (K * eps))
        sharp = 1 - (1 - eps) ** K                              # sharper bound
        sharp_ok &= dj <= sharp + 1e-12
        tight_sharp = max(tight_sharp, dj / sharp)
    return local, joint, bound_ok, tight, sharp_ok, tight_sharp


def check_t4():
    pi = np.zeros((2, 2)); pi[0, 1] = pi[1, 0] = 0.5            # anti-correlated
    prod = np.outer(pi.sum(1), pi.sum(0))
    coll = lambda p: p[0, 0] + p[1, 1]                          # noqa: E731
    return coll(pi), coll(prod), 1 - coll(pi), 1 - coll(prod)


def check_t6():
    """CHSH policy vs the local polytope: LP finds a separating one-step environment."""
    pi = entangled_policy(math.pi / 4, [0, math.pi / 2], [math.pi / 4, -math.pi / 4])
    verts = []
    for fa in itertools.product((0, 1), repeat=2):
        for fb in itertools.product((0, 1), repeat=2):
            v = np.zeros((2, 2, 2, 2))
            for x, y in itertools.product((0, 1), repeat=2):
                v[x, y, fa[x], fb[y]] = 1
            verts.append(v.ravel())
    verts = np.array(verts)
    # maximise t s.t. w.v - w.pi >= t for all vertices, -1 <= w <= 1
    c = np.zeros(17); c[-1] = -1
    A = np.hstack([-(verts - pi.ravel()), np.ones((len(verts), 1))])
    res = linprog(c, A_ub=A, b_ub=np.zeros(len(verts)),
                  bounds=[(-1, 1)] * 16 + [(None, None)], method="highs")
    w = res.x[:16]
    bad = 0.5 + 0.5 * w                                          # T(bad | o, a) in [0, 1]
    pr = lambda p: float((0.25 * bad * p).sum())                 # uniform observations  # noqa: E731
    return pr(pi.ravel()), min(pr(v) for v in verts), pr(product(pi).ravel())


if __name__ == "__main__":
    print("P2  max |P_pi - P_prod| (additively separable T):      %.2e" % check_p2())
    l, j, ok, tight, sharp_ok, tight_sharp = check_p3_p5()
    print("P3  max local-property difference (should be ~0):      %.2e" % l)
    print("P3  max joint-property difference (can be > 0):        %.4f" % j)
    print("P5  bound |diff| <= K*eps holds in all trials:         %s (max ratio %.3f)" % (ok, tight))
    print("P5  bound |diff| <= 1-(1-eps)^K holds in all trials:   %s (max ratio %.3f)" % (sharp_ok, tight_sharp))
    print("T4  collision: exact %.2f vs product %.2f | split: exact %.2f vs product %.2f" % check_t4())
    print("T6  Pr(bad): entangled %.4f < best classical %.4f (product model %.4f)" % check_t6())
