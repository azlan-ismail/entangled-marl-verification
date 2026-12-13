"""Counter-check of Proposition 5, Equations (20), (22) and (23), written separately from the earlier tests."""
import numpy as np
rng = np.random.default_rng(31122026)

def row(n, sharp=1.0):
    return rng.dirichlet(np.ones(n) * sharp)

def reach_all(P, B, K):
    """alpha_k(s) for k = 0..K: probability of reaching B from s within k steps."""
    n = len(P); a = np.zeros((K + 1, n)); a[0, B] = 1
    for k in range(1, K + 1):
        a[k] = P @ a[k - 1]; a[k, B] = 1
    return a

res = dict(identity22=0.0, first_sum_viol=0, other_sums_viol=0, eq23_viol=0, recursion_viol=0, bound20_viol=0,
           bernoulli_viol=0, max_ratio=0.0, cases=0)
for trial in range(4000):
    n = int(rng.integers(2, 7)); K = int(rng.integers(1, 61))
    sharp = float(rng.choice([0.2, 1.0, 5.0]))
    P1 = np.array([row(n, sharp) for _ in range(n)])
    mix = rng.uniform(0, 1) ** 2
    P2 = (1 - mix) * P1 + mix * np.array([row(n, sharp) for _ in range(n)])
    B = [int(x) for x in rng.choice(n, size=int(rng.integers(1, n)), replace=False)]
    notB = [s for s in range(n) if s not in B]
    eps = max(0.5 * np.abs(P1[s] - P2[s]).sum() for s in notB)
    a, b = reach_all(P1, B, K), reach_all(P2, B, K)
    delta = np.abs(a - b).max(axis=1)                       # delta_k
    for k in range(1, K + 1):
        for s in notB:
            nu, nu2 = P1[s], P2[s]; m = np.minimum(nu, nu2); theta = 0.5 * np.abs(nu - nu2).sum()
            first = m @ (a[k - 1] - b[k - 1]); second = (nu - m) @ a[k - 1]; third = (nu2 - m) @ b[k - 1]
            res['identity22'] = max(res['identity22'], abs((a[k, s] - b[k, s]) - (first + second - third)))
            res['first_sum_viol'] += int(abs(first) > (1 - theta) * delta[k - 1] + 1e-12)
            res['other_sums_viol'] += int(not (-1e-12 <= second <= theta + 1e-12 and -1e-12 <= third <= theta + 1e-12))
            res['eq23_viol'] += int(abs(a[k, s] - b[k, s]) > (1 - eps) * delta[k - 1] + eps + 1e-12)
        res['recursion_viol'] += int(1 - delta[k] < (1 - eps) * (1 - delta[k - 1]) - 1e-12)
    s0 = notB[0]
    gap = abs(a[K, s0] - b[K, s0]); bound = 1 - (1 - eps) ** K
    res['bound20_viol'] += int(gap > bound + 1e-12)
    res['bernoulli_viol'] += int(bound > K * eps + 1e-12)
    if bound > 0: res['max_ratio'] = max(res['max_ratio'], gap / bound)
    res['cases'] += 1

# an attempt to break the bound: hill-climbing on small pairs of chains to maximise error / bound
best = 0.0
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
    best = max(best, cur)
res['attack_best_ratio_in_floating_point'] = float(best)   # can exceed 1 by about 1e-7 when eps is near 1e-9: rounding only,
                                                            # see check_proposition5_search_exact.py for the exact recomputation
res['identity22'] = float('%.2e' % res['identity22']); res['max_ratio'] = float('%.4f' % res['max_ratio'])
print(res)
