"""Counter-check of Proposition 5, Equation (21): eps <= max_s sum_o O(o|s) TV(pi(.|o), pi_prod(.|o))."""
import itertools, sys
import numpy as np
rng = np.random.default_rng(4122026)
tv = lambda p, q: 0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum()
res = dict(cases=0, eq21_viol=0, triangle_viol=0, kernel_viol=0, smallest_slack=1.0, largest_ratio=0.0)
for trial in range(3000):
    n_s, n_o, n_a1, n_a2 = int(rng.integers(2, 6)), int(rng.integers(1, 5)), int(rng.integers(2, 4)), int(rng.integers(2, 4))
    n_a = n_a1 * n_a2
    O = rng.dirichlet(np.ones(n_o), size=n_s)                      # O(o | s)
    T = rng.dirichlet(np.ones(n_s) * rng.choice([0.3, 1, 4]), size=(n_s, n_o, n_a))   # T(s' | s, o, a)
    pi = rng.dirichlet(np.ones(n_a) * rng.choice([0.3, 1, 4]), size=n_o)              # any joint policy pi(a | o)
    prod = np.array([np.outer(p.reshape(n_a1, n_a2).sum(1), p.reshape(n_a1, n_a2).sum(0)).ravel() for p in pi])
    P1 = np.einsum('so,oa,soat->st', O, pi, T); P2 = np.einsum('so,oa,soat->st', O, prod, T)
    B = [int(x) for x in rng.choice(n_s, size=int(rng.integers(1, n_s)), replace=False)]
    notB = [s for s in range(n_s) if s not in B]
    eps = max(tv(P1[s], P2[s]) for s in notB)
    rhs = max(sum(O[s, o] * tv(pi[o], prod[o]) for o in range(n_o)) for s in notB)
    res['eq21_viol'] += int(eps > rhs + 1e-12)
    for s in notB:
        mid = sum(O[s, o] * tv(pi[o] @ T[s, o], prod[o] @ T[s, o]) for o in range(n_o))
        res['triangle_viol'] += int(tv(P1[s], P2[s]) > mid + 1e-12)                    # step 1: weighted sum
        for o in range(n_o):
            res['kernel_viol'] += int(tv(pi[o] @ T[s, o], prod[o] @ T[s, o]) > tv(pi[o], prod[o]) + 1e-12)   # step 2
    res['smallest_slack'] = min(res['smallest_slack'], rhs - eps)
    if rhs > 0: res['largest_ratio'] = max(res['largest_ratio'], eps / rhs)
    res['cases'] += 1
print({k: (float('%.4g' % v) if isinstance(v, float) else v) for k, v in res.items()})

# the queueing system: right-hand side of (21) from the policy alone, against eps from the two chains
sys.path.insert(0, sys.argv[1])
import queue_model as QM
from load_sweep import design_entangled
for rho in (0.6, 0.8):
    model = QM.QueueModel(rho, 20, 200, 60)
    r = design_entangled(rho, 0.20)
    P1 = model._P_of(r).toarray(); P2 = model._P_of(np.full((QM.NS, QM.NS), 0.5)).toarray()
    eps = max(tv(P1[s], P2[s]) for s in range(P1.shape[0] - 1))
    # observation = job-size pair (i, j) with probability lam * PXX[i, j]; no arrival otherwise (no decision, distance 0)
    # decisions: split one way, split the other way, both to server 0, both to server 1
    rhs = 0.0
    for i in range(QM.NS):
        for j in range(QM.NS):
            true = [r[i, j] / 2, r[i, j] / 2, (1 - r[i, j]) / 2, (1 - r[i, j]) / 2]
            rhs += model.lam * QM.PXX[i, j] * tv(true, [0.25] * 4)
    print('queue, load %.1f: eps from the chains = %.4f, right-hand side of (21) from the policy = %.4f, holds: %s, arrival probability %.3f, split rate %.3f'
          % (rho, eps, rhs, eps <= rhs + 1e-12, model.lam, float((QM.PXX * r).sum())))
