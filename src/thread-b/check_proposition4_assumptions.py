"""Proposition 4: what happens to a single-agent quantity when one assumption is removed.

Two agents, each with its own state component in {0,1}, observations {0,1} and actions {0,1}.
Quantity compared: the distribution of agent 1's own component at steps 1 to 6, under the joint
policy and under the per-agent model. Largest difference over 200 random systems per case.
"""
import itertools, json
import numpy as np
rng = np.random.default_rng(20261203)
OBS = list(itertools.product((0, 1), repeat=2)); ACT = OBS; ST = OBS


def dist(shape):
    x = rng.random(shape) + 0.05
    return x / x.sum(axis=-1, keepdims=True)


def policy(signalling):
    """Random two-qubit pure state with projective measurements. If signalling is True, the measurement
    of agent 1 is chosen from both observations, so that its own behaviour depends on o_2."""
    psi = rng.normal(size=4) + 1j * rng.normal(size=4); psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    def proj():
        v = rng.normal(size=2) + 1j * rng.normal(size=2); v /= np.linalg.norm(v)
        p0 = np.outer(v, v.conj()); return [p0, np.eye(2) - p0]
    M1 = {o: proj() for o in OBS} if signalling else None
    m1 = [proj() for _ in range(2)]; m2 = [proj() for _ in range(2)]
    pi = {}
    for o in OBS:
        A = M1[o] if signalling else m1[o[0]]
        pi[o] = np.array([np.real(np.trace(rho @ np.kron(A[a[0]], m2[o[1]][a[1]]))) for a in ACT])
    return pi


def per_agent(pi):
    out = {}
    for o in OBS:
        p1 = [sum(p for p, a in zip(pi[o], ACT) if a[0] == x) for x in (0, 1)]
        p2 = [sum(p for p, a in zip(pi[o], ACT) if a[1] == y) for y in (0, 1)]
        out[o] = np.array([p1[a[0]] * p2[a[1]] for a in ACT])
    return out


def system(case):
    O1 = dist((2, 2)); O2 = dist((2, 2))          # O_i(o_i | s_i)
    O1x = dist((2, 2, 2))                         # O_1(o_1 | s_1, s_2)
    T1 = dist((2, 2, 2)); T2 = dist((2, 2, 2))    # T_i(s_i' | s_i, a_i)
    T1a = dist((2, 2, 2, 2))                      # T_1(s_1' | s_1, a_1, a_2)
    T1o = dist((2, 2, 2, 2))                      # T_1(s_1' | s_1, a_1, o_2)
    O = np.zeros((4, 4)); T = np.zeros((4, 4, 4, 4))
    for si, s in enumerate(ST):
        for oi, o in enumerate(OBS):
            O[si, oi] = (O1x[s[0], s[1], o[0]] if case == 'obs_depends_on_other_state' else O1[s[0], o[0]]) * O2[s[1], o[1]]
            for ai, a in enumerate(ACT):
                for ti, t in enumerate(ST):
                    if case == 'T_depends_on_other_action':
                        p1 = T1a[s[0], a[0], a[1], t[0]]
                    elif case == 'T_depends_on_observation':
                        p1 = T1o[s[0], a[0], o[1], t[0]]
                    else:
                        p1 = T1[s[0], a[0], t[0]]
                    T[si, oi, ai, ti] = p1 * T2[s[1], a[1], t[1]]
    return O, T


def chain(O, T, pi):
    P = np.zeros((4, 4))
    for si in range(4):
        for oi, o in enumerate(OBS):
            for ai in range(4):
                P[si] += O[si, oi] * pi[o][ai] * T[si, oi, ai]
    return P


def own_component(P, steps=6):
    d = np.zeros(4); d[0] = 1; out = []
    for _ in range(steps):
        d = d @ P
        out.append(sum(d[k] for k, s in enumerate(ST) if s[0] == 1))   # Pr(component of agent 1 = 1)
    return np.array(out)


res = {}
for case in ('all_assumptions_hold', 'T_depends_on_other_action', 'T_depends_on_observation',
             'obs_depends_on_other_state', 'policy_signals'):
    worst_own, worst_joint, one_step = 0.0, 0.0, 0.0
    for _ in range(200):
        pi = policy(signalling=(case == 'policy_signals')); pp = per_agent(pi)
        O, T = system(case)
        P1, P2 = chain(O, T, pi), chain(O, T, pp)
        a, b = own_component(P1), own_component(P2)
        worst_own = max(worst_own, np.abs(a - b).max())
        one_step = max(one_step, abs(a[0] - b[0]))
        worst_joint = max(worst_joint, np.abs(P1 - P2).max())
    res[case] = dict(own_component_max_diff=float('%.3g' % worst_own), own_component_first_step_diff=float('%.3g' % one_step),
                     joint_chain_max_diff=float('%.3g' % worst_joint))
print(json.dumps(res, indent=1))
