import numpy as np
from fractions import Fraction as F
rng = np.random.default_rng(31122026)
# replay the random stream of check_point2.py up to the attack, so that the same search is examined
def row(n, sharp=1.0): return rng.dirichlet(np.ones(n) * sharp)
def reach_all(P, B, K):
    n = len(P); a = np.zeros((K + 1, n)); a[0, B] = 1
    for k in range(1, K + 1):
        a[k] = P @ a[k - 1]; a[k, B] = 1
    return a
for trial in range(4000):
    n = int(rng.integers(2, 7)); K = int(rng.integers(1, 61)); sharp = float(rng.choice([0.2, 1.0, 5.0]))
    P1 = np.array([row(n, sharp) for _ in range(n)]); mix = rng.uniform(0, 1) ** 2
    P2 = (1 - mix) * P1 + mix * np.array([row(n, sharp) for _ in range(n)])
    B = [int(x) for x in rng.choice(n, size=int(rng.integers(1, n)), replace=False)]

def exact(X, n, K):
    """Exact rational arithmetic: rows normalised exactly, exact reach probabilities and exact distance."""
    Q = [[[F(float(v)) for v in r] for r in M] for M in X]
    P = [[[v / sum(r) for v in r] for r in M] for M in Q]
    def reach(Pm):
        a = [F(0)] * (n - 1) + [F(1)]
        for _ in range(K):
            a = [sum(Pm[s][t] * a[t] for t in range(n)) for s in range(n - 1)] + [F(1)]
        return a[0]
    eps = max(sum(abs(P[0][s][t] - P[1][s][t]) for t in range(n)) / 2 for s in range(n - 1))
    gap = abs(reach(P[0]) - reach(P[1])); bound = 1 - (1 - eps) ** K
    return eps, gap, bound

worst = None
for start in range(60):
    n = int(rng.integers(2, 5)); K = int(rng.integers(2, 12))
    X = rng.random((2, n, n)) + 0.05
    def ratio(X):
        P1 = X[0] / X[0].sum(1, keepdims=True); P2 = X[1] / X[1].sum(1, keepdims=True)
        eps = max(0.5 * np.abs(P1[s] - P2[s]).sum() for s in range(n - 1))
        if eps < 1e-9: return 0.0
        g = abs(reach_all(P1, [n - 1], K)[K, 0] - reach_all(P2, [n - 1], K)[K, 0])
        return g / (1 - (1 - eps) ** K)
    cur = ratio(X)
    for it in range(1500):
        Y = np.clip(X + rng.normal(scale=0.08, size=X.shape) * (rng.random(X.shape) < 0.3), 1e-9, None)
        r = ratio(Y)
        if r >= cur: X, cur = Y, r
    if worst is None or cur > worst[0]: worst = (cur, X.copy(), n, K)
    if cur > 1 - 1e-6:
        eps, gap, bound = exact(X, n, K)
        print('start %2d  n=%d K=%2d  float ratio %.12f | exact: eps=%.3e gap=%.6e bound=%.6e  bound-gap=%.3e  exact ratio=%.15f  violates: %s'
              % (start, n, K, cur, float(eps), float(gap), float(bound), float(bound - gap), float(gap / bound), gap > bound))
cur, X, n, K = worst
eps, gap, bound = exact(X, n, K)
print('WORST float ratio %.12f, n=%d, K=%d; exact eps=%.6e gap=%.12e bound=%.12e; exact violation: %s; exact ratio %.15f' % (cur, n, K, float(eps), float(gap), float(bound), gap > bound, float(gap / bound)))
