"""Independent numerical check of Definition 1 nesting facts, Propositions 3 and 4 and Remark 1.
Written from the statements in the manuscript, without using the project code."""
import itertools, numpy as np
rng = np.random.default_rng(20261201)

def rand_dist(shape):
    x = rng.random(shape) + 0.05
    return x / x.sum(axis=-1, keepdims=True)

def random_entangled_policy(n, n_obs):
    """n qubits, random pure state, random projective measurement per (agent, observation); outcome = action."""
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n); psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    def proj():
        v = rng.normal(size=2) + 1j * rng.normal(size=2); v /= np.linalg.norm(v)
        P0 = np.outer(v, v.conj()); return [P0, np.eye(2) - P0]
    M = [[proj() for _ in range(n_obs)] for _ in range(n)]
    obs = list(itertools.product(range(n_obs), repeat=n)); acts = list(itertools.product(range(2), repeat=n))
    pi = {}
    for o in obs:
        p = []
        for a in acts:
            op = np.array([[1.0]])
            for i in range(n): op = np.kron(op, M[i][o[i]][a[i]])
            p.append(np.real(np.trace(rho @ op)))
        pi[o] = np.array(p)
    return obs, acts, pi

def marginals(n, obs, acts, pi):
    return {o: [np.array([sum(pi[o][k] for k, a in enumerate(acts) if a[i] == v) for v in range(2)]) for i in range(n)] for o in obs}

def product_model(n, obs, acts, pi):
    m = marginals(n, obs, acts, pi)
    return {o: np.array([np.prod([m[o][i][a[i]] for i in range(n)]) for a in acts]) for o in obs}

def chain(states, obs, acts, O, T, pi):
    P = np.zeros((len(states), len(states)))
    for si, s in enumerate(states):
        for oi, o in enumerate(obs):
            for ai, a in enumerate(acts):
                P[si] += O[si, oi] * pi[o][ai] * T[si, oi, ai]
    return P

res = dict(ns_single=0.0, ns_subset=0.0, prop3=0.0, prop4_pi=0.0, prop4_prod=0.0, prop4_joint_gap=0.0, rem1_viol=0, rem1_ratio=0.0, rows=0.0)
N = 150
for trial in range(N):
    n = 2 + trial % 2; n_obs = 2
    obs, acts, pi = random_entangled_policy(n, n_obs)
    m = marginals(n, obs, acts, pi)
    # Definition 1(d): an entangled policy is no-signalling (single-agent form and subset form)
    for i in range(n):
        for o in obs:
            for o2 in obs:
                if o[i] == o2[i]: res['ns_single'] = max(res['ns_single'], abs(m[o][i] - m[o2][i]).max())
    for sub in itertools.combinations(range(n), max(1, n - 1)):
        def sub_marg(o):
            d = {}
            for k, a in enumerate(acts): d[tuple(a[i] for i in sub)] = d.get(tuple(a[i] for i in sub), 0) + pi[o][k]
            return np.array([d[key] for key in sorted(d)])
        for o in obs:
            for o2 in obs:
                if all(o[i] == o2[i] for i in sub): res['ns_subset'] = max(res['ns_subset'], abs(sub_marg(o) - sub_marg(o2)).max())
    prod = product_model(n, obs, acts, pi)
    # ---- Proposition 3: additive dynamics, arbitrary (also signalling) policy
    states = list(range(4))
    O = rand_dist((len(states), len(obs)))
    w = rand_dist((n,))
    Ti = [rand_dist((len(states), len(obs), 2, len(states))) for _ in range(n)]
    T = np.zeros((len(states), len(obs), len(acts), len(states)))
    for ai, a in enumerate(acts):
        for i in range(n): T[:, :, ai, :] += w[i] * Ti[i][:, :, a[i], :]
    sig = {o: rand_dist((len(acts),)) for o in obs}                       # arbitrary policy, may be signalling
    for pol in (pi, sig):
        res['prop3'] = max(res['prop3'], abs(chain(states, obs, acts, O, T, pol) - chain(states, obs, acts, O, T, product_model(n, obs, acts, pol))).max())
    # ---- Proposition 4: product state space, factorised T, local observation marginals (correlated observations allowed)
    comp = [range(2)] * n; pstates = list(itertools.product(*comp))
    C = 2; wc = rand_dist((C,)); Oi = [[rand_dist((2, n_obs)) for _ in range(n)] for _ in range(C)]
    Op = np.zeros((len(pstates), len(obs)))
    for si, s in enumerate(pstates):
        for oi, o in enumerate(obs):
            Op[si, oi] = sum(wc[c] * np.prod([Oi[c][i][s[i], o[i]] for i in range(n)]) for c in range(C))
    Tloc = [rand_dist((2, 2, 2)) for _ in range(n)]                         # T_i(s_i' | s_i, a_i)
    Tp = np.zeros((len(pstates), len(obs), len(acts), len(pstates)))
    for si, s in enumerate(pstates):
        for ai, a in enumerate(acts):
            for ti, t in enumerate(pstates):
                Tp[si, :, ai, ti] = np.prod([Tloc[i][s[i], a[i], t[i]] for i in range(n)])
    Pj = chain(pstates, obs, acts, Op, Tp, pi); Pq = chain(pstates, obs, acts, Op, Tp, prod)
    res['rows'] = max(res['rows'], abs(Pj.sum(1) - 1).max(), abs(Pq.sum(1) - 1).max())
    for i in range(n):
        Oi_marg = sum(wc[c] * Oi[c][i] for c in range(C))                 # O_i(o_i | s_i)
        Pi = np.zeros((2, 2))
        for si_ in range(2):
            for oi_ in range(n_obs):
                o_full = next(o for o in obs if o[i] == oi_)
                for ai_ in range(2): Pi[si_] += Oi_marg[si_, oi_] * m[o_full][i][ai_] * Tloc[i][si_, ai_]
        for P, key in ((Pj, 'prop4_pi'), (Pq, 'prop4_prod')):
            for si, s in enumerate(pstates):
                lumped = np.array([sum(P[si, ti] for ti, t in enumerate(pstates) if t[i] == v) for v in range(2)])
                res[key] = max(res[key], abs(lumped - Pi[s[i]]).max())
    res['prop4_joint_gap'] = max(res['prop4_joint_gap'], abs(Pj - Pq).max())
    # ---- Remark 1: K-step bound with a general T that depends on o and on the joint action
    Tg = rand_dist((len(states), len(obs), len(acts), len(states)))
    P1 = chain(states, obs, acts, O, Tg, pi); P2 = chain(states, obs, acts, O, Tg, prod)
    B = [3]; K = 12
    eps = max(0.5 * abs(P1[s] - P2[s]).sum() for s in states if s not in B)
    eps2 = max(sum(O[s, oi] * 0.5 * abs(pi[o] - prod[o]).sum() for oi, o in enumerate(obs)) for s in states)
    def reach(P):
        Q = P.copy(); Q[B] = 0; Q[B, B] = 1; d = np.zeros(len(states)); d[0] = 1
        for _ in range(K): d = d @ Q
        return d[B].sum()
    gap = abs(reach(P1) - reach(P2))
    if gap > K * eps + 1e-12 or eps > eps2 + 1e-12: res['rem1_viol'] += 1
    if eps > 0: res['rem1_ratio'] = max(res['rem1_ratio'], gap / (K * eps))
print({k: (float('%.3g' % v) if isinstance(v, float) else v) for k, v in res.items()}, 'trials', N)

# ---- the single-agent no-signalling condition is weaker than the standard one for three agents
obs3 = list(itertools.product(range(2), repeat=3)); acts3 = list(itertools.product(range(2), repeat=3))
pi3 = {o: np.array([0.25 if a[1] == (a[0] ^ o[2]) else 0.0 for a in acts3]) for o in obs3}   # a1 uniform, a2 = a1 xor o3, a3 uniform
m3 = marginals(3, obs3, acts3, pi3)
single = max(abs(m3[o][i] - m3[o2][i]).max() for i in range(3) for o in obs3 for o2 in obs3 if o[i] == o2[i])
pair = lambda o: np.array([sum(pi3[o][k] for k, a in enumerate(acts3) if (a[0], a[1]) == ab) for ab in itertools.product(range(2), repeat=2)])
subset = max(abs(pair(o) - pair(o2)).max() for o in obs3 for o2 in obs3 if o[:2] == o2[:2])
print('three agents: single-agent condition violated by', single, '| pair marginal depends on the third observation by', subset)
