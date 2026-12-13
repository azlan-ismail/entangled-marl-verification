"""Numerical check of the strengthened soundness results.

  T2   every joint policy that is not a product is mis-verified in both directions by a one-step system
  L    a function on a product set is additively separable iff all pairwise mixed differences vanish
  P3b  converse of the additive-separability condition, with a general, a two-agent local and an
       observation-independent local witness; three-agent example where the condition is not necessary
  P5   error bound 1-(1-eps)^K <= K*eps for bounded reachability, and examples that attain it for every eps in (0, 1)
  LR   the versions of Theorem 2 and Propositions 3 and 4 for the long-run average cost, and an example
       with no bound on the long-run average in terms of the one-step distance alone

Written from the statements alone; it does not import the project code, except for the last block,
which evaluates the bound on the queueing system (queue_model.py and load_sweep.py in this folder).

Run:  python3 check_strengthened_soundness_results.py > ../../results/thread-b/strengthened_soundness_results.json
"""
import itertools, json, sys
import numpy as np

rng = np.random.default_rng(2026120139)


def dist(shape):
    x = rng.random(shape) + 0.05
    return x / x.sum(axis=-1, keepdims=True)


def joint_sets(n, n_obs, n_act):
    return (list(itertools.product(range(n_obs), repeat=n)), list(itertools.product(range(n_act), repeat=n)))


def entangled(n, n_obs):
    """Random pure state on n qubits and random projective measurements; the outcome is the action."""
    psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())

    def proj():
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        v /= np.linalg.norm(v)
        p0 = np.outer(v, v.conj())
        return [p0, np.eye(2) - p0]
    M = [[proj() for _ in range(n_obs)] for _ in range(n)]
    obs, acts = joint_sets(n, n_obs, 2)
    pi = {}
    for o in obs:
        row = []
        for a in acts:
            op = np.array([[1.0]])
            for i in range(n):
                op = np.kron(op, M[i][o[i]][a[i]])
            row.append(np.real(np.trace(rho @ op)))
        pi[o] = np.array(row)
    return obs, acts, pi


def local_policy(n, n_obs, n_act, n_z=3):
    """Equation (2) literally: shared value z with distribution mu and local rules eta_i(a_i | o_i, z)."""
    obs, acts = joint_sets(n, n_obs, n_act)
    mu = dist((n_z,))
    eta = [dist((n_obs, n_z, n_act)) for _ in range(n)]
    pi = {o: np.array([sum(mu[z] * np.prod([eta[i][o[i], z, a[i]] for i in range(n)]) for z in range(n_z))
                       for a in acts]) for o in obs}
    return obs, acts, pi


def from_rules(n, obs, acts, mu, rule):
    """Local policy from deterministic rules: rule(i, o_i, z) -> action of agent i."""
    return {o: np.array([sum(mu[z] for z in range(len(mu)) if all(rule(i, o[i], z) == a[i] for i in range(n)))
                         for a in acts]) for o in obs}


def marginal(pi_o, acts, i, n_act):
    return np.array([sum(p for p, a in zip(pi_o, acts) if a[i] == v) for v in range(n_act)])


def per_agent(n, obs, acts, pi, n_act):
    out = {}
    for o in obs:
        m = [marginal(pi[o], acts, i, n_act) for i in range(n)]
        out[o] = np.array([np.prod([m[i][a[i]] for i in range(n)]) for a in acts])
    return out


def chain(n_states, obs, acts, O, T, pi):
    """Equation (5): P(s, s') = sum_o O(o|s) sum_a pi(a|o) T(s'|s, o, a)."""
    P = np.zeros((n_states, n_states))
    for s in range(n_states):
        for oi, o in enumerate(obs):
            for ai in range(len(acts)):
                P[s] += O[s, oi] * pi[o][ai] * T[s, oi, ai]
    return P


def reach(P, B, K, init=0):
    Q = P.copy()
    Q[B] = 0
    Q[B, B] = 1
    d = np.zeros(len(P))
    d[init] = 1
    for _ in range(K):
        d = d @ Q
    return d[B].sum()


out = {}

# ------------------------------------------------------------------ Theorem 2
t2 = dict(cases=0, min_margin_over=1.0, min_margin_under=1.0, failures=0, product_case_max_diff=0.0)
for trial in range(300):
    kind = trial % 3
    n = 2 + (trial // 3) % 2
    if kind == 0:
        obs, acts, pi = entangled(n, 2); n_act = 2
    elif kind == 1:
        n_act = 2 + trial % 2
        obs, acts, pi = local_policy(n, 2, n_act)
    else:
        n_act = 2
        obs, acts = joint_sets(n, 2, n_act)
        pi = {o: dist((len(acts),)) for o in obs}                    # arbitrary, possibly signalling
    prod = per_agent(n, obs, acts, pi, n_act)
    o_star = max(obs, key=lambda o: np.abs(pi[o] - prod[o]).max())
    gap = pi[o_star] - prod[o_star]
    if np.abs(gap).max() < 1e-9:
        continue                                                      # pi is a product: nothing to show
    a_minus, a_plus = int(np.argmin(gap)), int(np.argmax(gap))
    # system: s0 -> u if a = a_minus, v if a = a_plus, w otherwise; u, v, w absorbing; O(o_star | s0) = 1
    S = 4
    O = np.zeros((S, len(obs))); O[:, obs.index(o_star)] = 1
    T = np.zeros((S, len(obs), len(acts), S))
    for oi in range(len(obs)):
        for ai in range(len(acts)):
            T[0, oi, ai, 1 if ai == a_minus else 2 if ai == a_plus else 3] = 1
            for s in (1, 2, 3):
                T[s, oi, ai, s] = 1
    P1, P2 = chain(S, obs, acts, O, T, pi), chain(S, obs, acts, O, T, prod)
    over = reach(P2, [1], 5) - reach(P1, [1], 5)                      # per-agent model overstates Pr(reach u)
    under = reach(P1, [2], 5) - reach(P2, [2], 5)                     # per-agent model understates Pr(reach v)
    t2['cases'] += 1
    t2['min_margin_over'] = min(t2['min_margin_over'], over)
    t2['min_margin_under'] = min(t2['min_margin_under'], under)
    if not (over > 0 and under > 0):
        t2['failures'] += 1
# (a) a product policy equals its per-agent model
for trial in range(100):
    n = 2 + trial % 2
    obs, acts = joint_sets(n, 2, 2)
    loc = [dist((2, 2)) for _ in range(n)]
    pi = {o: np.array([np.prod([loc[i][o[i], a[i]] for i in range(n)]) for a in acts]) for o in obs}
    prod = per_agent(n, obs, acts, pi, 2)
    t2['product_case_max_diff'] = max(t2['product_case_max_diff'], max(np.abs(pi[o] - prod[o]).max() for o in obs))
# n agents that all select the same action through one shared bit: Pr(all equal) = 1 against 2^(1-n)
t2['all_equal'] = {}
for n in (2, 3, 5, 8):
    obs, acts = joint_sets(n, 1, 2)
    pi = from_rules(n, obs, acts, [0.5, 0.5], lambda i, o, z: z)
    prod = per_agent(n, obs, acts, pi, 2)
    eq = [k for k, a in enumerate(acts) if len(set(a)) == 1]
    t2['all_equal'][n] = (float(pi[obs[0]][eq].sum()), float(prod[obs[0]][eq].sum()), 2.0 ** (1 - n))
out['theorem2'] = t2

# ------------------------------------------------------------------ Lemma on additive separability
def mixed_max(f, sizes):
    """Largest |f(ai,aj,c) + f(bi,bj,c) - f(ai,bj,c) - f(bi,aj,c)| over pairs of agents; returns value and witness."""
    n = len(sizes)
    best, arg = 0.0, None
    for i, j in itertools.combinations(range(n), 2):
        for c in itertools.product(*[range(k) for k in sizes]):
            for bi in range(sizes[i]):
                for bj in range(sizes[j]):
                    b = list(c); b[i] = bi; b[j] = bj
                    x = list(c); x[j] = bj
                    y = list(c); y[i] = bi
                    d = f[c] + f[tuple(b)] - f[tuple(x)] - f[tuple(y)]
                    if abs(d) > best:
                        best, arg = abs(d), (i, j, c, tuple(b), d)
    return best, arg


def reconstruct(f, sizes):
    """g(a) = f(b) + sum_i [f(a_i, b_-i) - f(b)] with the reference point b = (0, ..., 0)."""
    n = len(sizes)
    b = (0,) * n
    g = np.zeros(sizes)
    for a in itertools.product(*[range(k) for k in sizes]):
        g[a] = f[b] + sum(f[tuple(a[i] if k == i else 0 for k in range(n))] - f[b] for i in range(n))
    return g


lem = dict(separable_max_mixed=0.0, separable_max_recon_err=0.0, generic_min_mixed=1.0, max_ratio=0.0, cases=0)
for trial in range(400):
    n = 2 + trial % 3
    sizes = tuple(int(rng.integers(2, 4)) for _ in range(n))
    parts = [rng.normal(size=k) for k in sizes]
    sep = np.zeros(sizes)
    for a in itertools.product(*[range(k) for k in sizes]):
        sep[a] = sum(parts[i][a[i]] for i in range(n))
    lem['separable_max_mixed'] = max(lem['separable_max_mixed'], mixed_max(sep, sizes)[0])
    lem['separable_max_recon_err'] = max(lem['separable_max_recon_err'], np.abs(sep - reconstruct(sep, sizes)).max())
    f = sep + rng.uniform(1e-3, 1.0) * rng.normal(size=sizes)          # generic, not separable
    D = mixed_max(f, sizes)[0]
    E = np.abs(f - reconstruct(f, sizes)).max()
    lem['generic_min_mixed'] = min(lem['generic_min_mixed'], D)
    lem['max_ratio'] = max(lem['max_ratio'], E / (n * (n - 1) / 2 * D))  # proof gives E <= n(n-1)/2 * D
    lem['cases'] += 1
out['lemma'] = lem

# ------------------------------------------------------------------ Proposition 3, converse
p3 = dict(general_max_err=0.0, general_min_gap=1.0, local2_max_err=0.0, local2_min_gap=1.0,
          local_noobs_max_err=0.0, local_noobs_min_gap=1.0, cases=0)
for trial in range(150):
    n = 2 + trial % 2
    n_obs, n_act, S = 2, 2 + trial % 2, 3
    obs, acts = joint_sets(n, n_obs, n_act)
    sizes = (n_act,) * n
    O = dist((S, len(obs)))
    T = dist((S, len(obs), len(acts), S))                              # generic: not additively separable
    # most violated (s, o*, s')
    best = (0.0, None)
    for s in range(S):
        for oi in range(len(obs)):
            for s2 in range(S):
                D, arg = mixed_max(T[s, oi, :, s2].reshape(sizes), sizes)
                if O[s, oi] * D > best[0]:
                    best = (O[s, oi] * D, (s, oi, s2, arg))
    s, oi, s2, (i, j, a_prof, b_prof, delta) = best[1]
    ka, kb = acts.index(a_prof), acts.index(b_prof)
    # general witness: mix the two profiles at o*, fixed profile elsewhere
    pi = {o: np.eye(len(acts))[0] for o in obs}
    pi[obs[oi]] = 0.5 * np.eye(len(acts))[ka] + 0.5 * np.eye(len(acts))[kb]
    d = (chain(S, obs, acts, O, T, pi) - chain(S, obs, acts, O, T, per_agent(n, obs, acts, pi, n_act)))[s, s2]
    p3['general_max_err'] = max(p3['general_max_err'], abs(d - O[s, oi] * delta / 4))
    p3['general_min_gap'] = min(p3['general_min_gap'], abs(d))
    if n == 2:
        # local witness: one shared bit; agent k uses it only when its own observation equals o*_k
        o_star = obs[oi]
        rule = lambda k, ok, z: (a_prof[k] if z == 0 else b_prof[k]) if ok == o_star[k] else a_prof[k]
        pl = from_rules(n, obs, acts, [0.5, 0.5], rule)
        d = (chain(S, obs, acts, O, T, pl) - chain(S, obs, acts, O, T, per_agent(n, obs, acts, pl, n_act)))[s, s2]
        p3['local2_max_err'] = max(p3['local2_max_err'], abs(d - O[s, oi] * delta / 4))
        p3['local2_min_gap'] = min(p3['local2_min_gap'], abs(d))
    # T that does not depend on o: local witness that ignores the observations, any number of agents
    T0 = dist((S, len(acts), S))
    Tn = np.repeat(T0[:, None, :, :], len(obs), axis=1)
    best = (0.0, None)
    for s in range(S):
        for s2 in range(S):
            D, arg = mixed_max(T0[s, :, s2].reshape(sizes), sizes)
            if D > best[0]:
                best = (D, (s, s2, arg))
    s, s2, (i, j, a_prof, b_prof, delta) = best[1]
    pl = from_rules(n, obs, acts, [0.5, 0.5], lambda k, ok, z: a_prof[k] if z == 0 else b_prof[k])
    d = (chain(S, obs, acts, O, Tn, pl) - chain(S, obs, acts, O, Tn, per_agent(n, obs, acts, pl, n_act)))[s, s2]
    p3['local_noobs_max_err'] = max(p3['local_noobs_max_err'], abs(d - delta / 4))
    p3['local_noobs_min_gap'] = min(p3['local_noobs_min_gap'], abs(d))
    p3['cases'] += 1

# three agents: T is not separable for any o, but the chains agree for every no-signalling policy
obs3 = [(0, 0, o3) for o3 in (0, 1)]                                   # agents 1, 2: one observation; agent 3: two
acts3 = [(a1, a2, 0) for a1 in (0, 1) for a2 in (0, 1)]                # agent 3 has one action
h = lambda a: 1.0 if a[0] == a[1] else -1.0
T3 = np.zeros((2, 2, 4, 2)); O3 = np.full((2, 2), 0.5)
for s in range(2):
    for oi, o in enumerate(obs3):
        for ai, a in enumerate(acts3):
            sign = 1.0 if o[2] == 0 else -1.0
            T3[s, oi, ai] = [0.5 + 0.25 * sign * h(a), 0.5 - 0.25 * sign * h(a)]
ex = dict(mixed_difference_per_obs=float(mixed_max(T3[0, 0, :, 0].reshape(2, 2), (2, 2))[0]), ns_max_diff=0.0)
for trial in range(100):
    _, _, p2 = entangled(2, 1)                                         # joint behaviour of agents 1, 2 (cannot depend on o3)
    q = p2[(0, 0)]
    pi3 = {o: q.copy() for o in obs3}
    pr3 = per_agent(3, obs3, acts3, pi3, 2)
    ex['ns_max_diff'] = max(ex['ns_max_diff'], np.abs(chain(2, obs3, acts3, O3, T3, pi3) - chain(2, obs3, acts3, O3, T3, pr3)).max())
# a policy that satisfies only the single-agent condition (4): agents 1, 2 agree if o3 = 0 and disagree if o3 = 1
pi4 = {obs3[0]: np.array([0.5, 0, 0, 0.5]), obs3[1]: np.array([0, 0.5, 0.5, 0])}
pr4 = per_agent(3, obs3, acts3, pi4, 2)
ex['single_agent_marginals_uniform'] = bool(all(np.allclose(marginal(pi4[o], acts3, i, 2), 0.5) for o in obs3 for i in (0, 1)))
ex['eq4_only_diff'] = float(np.abs(chain(2, obs3, acts3, O3, T3, pi4) - chain(2, obs3, acts3, O3, T3, pr4)).max())
p3['three_agent_example'] = ex
out['proposition3_converse'] = p3

# ------------------------------------------------------------------ Proposition 5 (error bound)
p5 = dict(cases=0, violations_new=0, violations_chain=0, max_ratio_new=0.0, max_ratio_linear=0.0,
          second_ineq_violations=0, chain_pairs=0, max_ratio_chain_pairs=0.0)
for trial in range(300):
    n = 2 + trial % 2
    obs, acts, pi = entangled(n, 2)
    prod = per_agent(n, obs, acts, pi, 2)
    S = 5
    O = dist((S, len(obs))); T = dist((S, len(obs), len(acts), S))
    P1, P2 = chain(S, obs, acts, O, T, pi), chain(S, obs, acts, O, T, prod)
    B = [int(x) for x in rng.choice(np.arange(1, S), size=int(rng.integers(1, 3)), replace=False)]
    K = int(rng.integers(1, 31))
    notB = [s for s in range(S) if s not in B]
    eps = max(0.5 * np.abs(P1[s] - P2[s]).sum() for s in notB)
    eps2 = max(sum(O[s, oi] * 0.5 * np.abs(pi[o] - prod[o]).sum() for oi, o in enumerate(obs)) for s in notB)
    gap = abs(reach(P1, B, K) - reach(P2, B, K))
    new, lin = 1 - (1 - eps) ** K, K * eps
    p5['cases'] += 1
    p5['violations_new'] += int(gap > new + 1e-12 or new > lin + 1e-12)
    p5['second_ineq_violations'] += int(eps > eps2 + 1e-12)
    p5['max_ratio_new'] = max(p5['max_ratio_new'], gap / new)
    p5['max_ratio_linear'] = max(p5['max_ratio_linear'], gap / lin)
# the bound as a statement on two arbitrary chains that are close row by row
for trial in range(2000):
    S = int(rng.integers(2, 6))
    P1 = dist((S, S))
    P2 = (1 - rng.uniform(0, 0.3)) * P1 + rng.uniform(0, 0.3) * dist((S, S)); P2 /= P2.sum(1, keepdims=True)
    B = [S - 1]; K = int(rng.integers(1, 41))
    eps = max(0.5 * np.abs(P1[s] - P2[s]).sum() for s in range(S - 1))
    gap = abs(reach(P1, B, K) - reach(P2, B, K)); new = 1 - (1 - eps) ** K
    p5['chain_pairs'] += 1
    p5['violations_chain'] += int(gap > new + 1e-12)
    p5['max_ratio_chain_pairs'] = max(p5['max_ratio_chain_pairs'], gap / new)
# example that attains the bound: two agents, anti-correlated by a shared bit; a collision moves to B with probability q
att = []
obs1, acts1 = joint_sets(2, 1, 2)
pa = from_rules(2, obs1, acts1, [0.5, 0.5], lambda i, o, z: z if i == 0 else 1 - z)
pp = per_agent(2, obs1, acts1, pa, 2)
for q in (1.0, 0.5, 0.2):
    O = np.ones((2, 1)); T = np.zeros((2, 1, 4, 2))
    for ai, a in enumerate(acts1):
        T[0, 0, ai] = [1 - q, q] if a[0] == a[1] else [1, 0]
        T[1, 0, ai] = [0, 1]
    P1, P2 = chain(2, obs1, acts1, O, T, pa), chain(2, obs1, acts1, O, T, pp)
    eps = 0.5 * np.abs(P1[0] - P2[0]).sum()
    for K in (1, 5, 50):
        gap = abs(reach(P1, [1], K) - reach(P2, [1], K))
        att.append(dict(q=q, K=K, eps=float(eps), gap=float(gap), bound=float(1 - (1 - eps) ** K),
                        attained=bool(abs(gap - (1 - (1 - eps) ** K)) < 1e-12)))
p5['attaining_example'] = att
# general version: n agents select a common action through one shared bit; a step without a common action moves to B
# with probability q = eps / (1 - 2^(1-n)), so that every eps in (0, 1) is covered
att_n = []
for eps_target, n in ((0.3, 2), (0.5, 2), (0.7, 3), (0.9, 5), (0.99, 8)):
    obs_n, acts_n = joint_sets(n, 1, 2)
    pc = from_rules(n, obs_n, acts_n, [0.5, 0.5], lambda i, o, z: z)
    pq = per_agent(n, obs_n, acts_n, pc, 2)
    q = eps_target / (1 - 2.0 ** (1 - n))
    O = np.ones((2, 1)); T = np.zeros((2, 1, len(acts_n), 2))
    for ai, a in enumerate(acts_n):
        T[0, 0, ai] = [1, 0] if len(set(a)) == 1 else [1 - q, q]
        T[1, 0, ai] = [0, 1]
    P1, P2 = chain(2, obs_n, acts_n, O, T, pc), chain(2, obs_n, acts_n, O, T, pq)
    eps = 0.5 * np.abs(P1[0] - P2[0]).sum()
    for K in (1, 4, 20):
        gap = abs(reach(P1, [1], K) - reach(P2, [1], K))
        att_n.append(dict(n=n, eps_target=eps_target, q=float(q), K=K, eps=float(eps), gap=float(gap),
                          bound=float(1 - (1 - eps) ** K), attained=bool(abs(gap - (1 - (1 - eps) ** K)) < 1e-12 and abs(eps - eps_target) < 1e-12 and q <= 1)))
p5['attaining_example_n_agents'] = att_n
out['proposition5'] = p5

# ------------------------------------------------------------------ long-run average cost (manuscript version 40)
def stationary(P):
    n = len(P)
    A = np.vstack([P.T - np.eye(n), np.ones((1, n))])
    return np.linalg.lstsq(A, np.concatenate([np.zeros(n), [1.0]]), rcond=None)[0]


def expected_cost(n_states, obs, acts, O, c, pi):
    """Equation for C_pi: C(s) = sum_o O(o|s) sum_a pi(a|o) c(s, o, a)."""
    return np.array([sum(O[s, oi] * pi[o][ai] * c[s, oi, ai] for oi, o in enumerate(obs) for ai in range(len(acts)))
                     for s in range(n_states)])


def long_run(n_states, obs, acts, O, T, c, pi):
    return float(stationary(chain(n_states, obs, acts, O, T, pi)) @ expected_cost(n_states, obs, acts, O, c, pi))


lr = dict(t2_cases=0, t2_failures=0, p3_additive_cost_max_diff=0.0, p3_chain_max_diff=0.0, p3_general_cost_min_diff=1.0,
          p3_general_cost_max_diff=0.0, p4_component_cost_max_diff=0.0, p4_joint_chain_max_diff=0.0, cases=0)
for trial in range(150):
    n = 2 + trial % 2
    obs, acts, pi = entangled(n, 2)
    prod = per_agent(n, obs, acts, pi, 2)
    # Theorem 2 for the long-run average: one state, observation o*, cost = indicator of one joint action
    o_star = max(obs, key=lambda o: np.abs(pi[o] - prod[o]).max())
    gap = pi[o_star] - prod[o_star]
    a_minus, a_plus = int(np.argmin(gap)), int(np.argmax(gap))
    O1 = np.zeros((1, len(obs))); O1[0, obs.index(o_star)] = 1
    T1 = np.ones((1, len(obs), len(acts), 1))
    c_minus = np.zeros((1, len(obs), len(acts))); c_minus[0, :, a_minus] = 1
    c_plus = np.zeros((1, len(obs), len(acts))); c_plus[0, :, a_plus] = 1
    under = long_run(1, obs, acts, O1, T1, c_minus, prod) - long_run(1, obs, acts, O1, T1, c_minus, pi)
    over = long_run(1, obs, acts, O1, T1, c_plus, pi) - long_run(1, obs, acts, O1, T1, c_plus, prod)
    lr['t2_cases'] += 1
    lr['t2_failures'] += int(not (under > 0 and over > 0))
    # Proposition 3 with a cost: additive dynamics; additive cost against a general cost
    S = 4
    O = dist((S, len(obs))); w = dist((n,))
    Ti = [dist((S, len(obs), 2, S)) for _ in range(n)]
    T = np.zeros((S, len(obs), len(acts), S)); c_add = np.zeros((S, len(obs), len(acts)))
    ci = [rng.random((S, len(obs), 2)) for _ in range(n)]
    for ai, a in enumerate(acts):
        for i in range(n):
            T[:, :, ai, :] += w[i] * Ti[i][:, :, a[i], :]
            c_add[:, :, ai] += ci[i][:, :, a[i]]
    c_gen = rng.random((S, len(obs), len(acts)))
    lr['p3_chain_max_diff'] = max(lr['p3_chain_max_diff'], np.abs(chain(S, obs, acts, O, T, pi) - chain(S, obs, acts, O, T, prod)).max())
    lr['p3_additive_cost_max_diff'] = max(lr['p3_additive_cost_max_diff'], abs(long_run(S, obs, acts, O, T, c_add, pi) - long_run(S, obs, acts, O, T, c_add, prod)))
    dgen = abs(long_run(S, obs, acts, O, T, c_gen, pi) - long_run(S, obs, acts, O, T, c_gen, prod))
    lr['p3_general_cost_min_diff'] = min(lr['p3_general_cost_min_diff'], dgen)
    lr['p3_general_cost_max_diff'] = max(lr['p3_general_cost_max_diff'], dgen)
    # Proposition 4 with a cost of one component: product state space, factorised T, correlated observations
    pstates = list(itertools.product(range(2), repeat=n))
    wc = dist((2,)); Oi = [[dist((2, 2)) for _ in range(n)] for _ in range(2)]
    Op = np.array([[sum(wc[k] * np.prod([Oi[k][i][st[i], o[i]] for i in range(n)]) for k in range(2)) for o in obs] for st in pstates])
    Tloc = [dist((2, 2, 2)) for _ in range(n)]
    Tp = np.zeros((len(pstates), len(obs), len(acts), len(pstates)))
    for si, st in enumerate(pstates):
        for ai, a in enumerate(acts):
            for ti, t in enumerate(pstates):
                Tp[si, :, ai, ti] = np.prod([Tloc[i][st[i], a[i], t[i]] for i in range(n)])
    c0 = rng.random((2, 2, 2))                                        # c_1(s_1, o_1, a_1): cost of the first agent only
    cp = np.array([[[c0[st[0], o[0], a[0]] for a in acts] for o in obs] for st in pstates])
    lr['p4_component_cost_max_diff'] = max(lr['p4_component_cost_max_diff'],
        abs(long_run(len(pstates), obs, acts, Op, Tp, cp, pi) - long_run(len(pstates), obs, acts, Op, Tp, cp, prod)))
    lr['p4_joint_chain_max_diff'] = max(lr['p4_joint_chain_max_diff'],
        np.abs(chain(len(pstates), obs, acts, Op, Tp, pi) - chain(len(pstates), obs, acts, Op, Tp, prod)).max())
    lr['cases'] += 1
# no bound in terms of the one-step distance alone: eps -> 0 while the long-run averages differ by 1/6
nb = []
for dlt in (1e-1, 1e-2, 1e-4):
    T2 = np.zeros((2, 1, 4, 2))
    for ai, a in enumerate(acts1):
        same = 1.0 if a[0] == a[1] else 0.0
        T2[0, 0, ai] = [1 - dlt * (1 + same), dlt * (1 + same)]
        T2[1, 0, ai] = [dlt * (2 - same), 1 - dlt * (2 - same)]
    O2 = np.ones((2, 1)); c2 = np.zeros((2, 1, 4)); c2[1] = 1.0       # cost one in the second state
    P1, P2 = chain(2, obs1, acts1, O2, T2, pa), chain(2, obs1, acts1, O2, T2, pp)
    nb.append(dict(delta=dlt, eps=float(0.5 * np.abs(P1 - P2).sum(1).max()),
                   J_exact=long_run(2, obs1, acts1, O2, T2, c2, pa), J_per_agent=long_run(2, obs1, acts1, O2, T2, c2, pp)))
lr['no_bound_in_eps_alone'] = nb
out['long_run_average'] = lr

# ------------------------------------------------------------------ the bound on the queueing system (project code)
import os
here = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(here, 'queue_model.py')):
    sys.path.insert(0, here)
    import queue_model as QM
    from load_sweep import design_entangled
    qres = {}
    for rho in (0.6, 0.8):
        model = QM.QueueModel(rho, 20, 200, 60)
        r = design_entangled(rho, 0.20)
        P1, P2 = model._P_of(r), model._P_of(np.full((QM.NS, QM.NS), 0.5))   # per-agent model: split rate 0.5
        D = abs(P1 - P2)
        eps = float(0.5 * D.sum(axis=1).max())
        exact, prod = model.overflow(r)['P1'], model.overflow(np.full((QM.NS, QM.NS), 0.5))['P1']
        qres[str(rho)] = dict(eps=eps, K=200, bound_new=1 - (1 - eps) ** 200, bound_linear=200 * eps,
                              exact=exact, per_agent=prod, gap=abs(exact - prod))
    out['queue_bound'] = qres


def rnd(x):
    if isinstance(x, dict):
        return {str(k): rnd(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v) for v in x]
    if isinstance(x, float):
        return float('%.4g' % x)
    return x


print(json.dumps(rnd(out), indent=1))
