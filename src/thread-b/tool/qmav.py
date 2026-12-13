"""qmav: correlation-preserving verification of entanglement-coordinated multi-agent policies.

Pipeline
  1. extract_joint_policy  : joint action distribution pi(a | o) from the shared density
                             matrix and the agents' local measurements (Born rule), n agents
  2. build_dtmc            : compose a joint policy with an environment into a DTMC
  3. bounded_reachability  : P(reach target within K steps)
     export_prism          : write the DTMC in PRISM's explicit format (.tra / .lab)
     export_storm          : write the DTMC in Storm's explicit format (.tra / .lab)

Also: product_model (the per-agent abstraction), GHZ / Bell states, Werner and per-qubit
depolarising noise.

Assumption (Proposition 1 of the paper): a fresh copy of the shared state is consumed at
every step and agents keep no memory between steps.

Dependencies: numpy, scipy.
"""
import itertools
import math

import numpy as np
from scipy.sparse import csr_matrix

# --------------------------------------------------------------------- states
def ghz_state(n):
    """Density matrix of (|0..0> + |1..1>)/sqrt(2) on n qubits (n = 2 gives a Bell pair)."""
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = psi[-1] = 1 / math.sqrt(2)
    return np.outer(psi, psi.conj())


def werner(rho, v):
    """Global white noise: v * rho + (1 - v) * I / d."""
    d = rho.shape[0]
    return v * rho + (1 - v) * np.eye(d) / d


def local_depolarise(rho, p):
    """Depolarising channel with strength p on every qubit: rho -> (1-p) rho + p (I/2 (x) tr_i rho)."""
    n = int(round(math.log2(rho.shape[0])))
    t = rho.reshape((2,) * (2 * n))
    for i in range(n):
        reduced = np.trace(t, axis1=i, axis2=n + i)                 # trace out qubit i
        mixed = np.multiply.outer(reduced, np.eye(2) / 2)            # new axes at the end
        mixed = np.moveaxis(mixed, [-2, -1], [i, n + i])
        t = (1 - p) * t + p * mixed
    return t.reshape(rho.shape)


# --------------------------------------------------------------- measurements
def bloch_measurement(theta, phi=0.0):
    """2x2 unitary whose ROWS are the bras of outcomes 0 and 1 for a projective measurement
    along the Bloch direction (sin t cos p, sin t sin p, cos t)."""
    v0 = np.array([math.cos(theta / 2), np.exp(1j * phi) * math.sin(theta / 2)])
    v1 = np.array([-np.exp(-1j * phi) * math.sin(theta / 2), math.cos(theta / 2)])
    return np.array([v0.conj(), v1.conj()])


def _apply_local(t, u, i, n):
    """rho -> U_i rho U_i^dagger on qubit i, with rho stored as a rank-2n tensor."""
    t = np.moveaxis(np.tensordot(u, t, axes=([1], [i])), 0, i)
    t = np.moveaxis(np.tensordot(u.conj(), t, axes=([1], [n + i])), 0, n + i)
    return t


def extract_joint_policy(rho, measurements, observations):
    """Joint action distribution of n agents from the shared state.

    rho           2^n x 2^n density matrix (agent i holds qubit i)
    measurements  measurements[i][o_i] -> 2x2 unitary from bloch_measurement
    observations  iterable of joint observations (tuples of length n)
    returns       dict: joint observation -> array of shape (2,)*n with pi(a | o)
    """
    n = len(measurements)
    base = rho.reshape((2,) * (2 * n))
    pi = {}
    for o in observations:
        t = base
        for i in range(n):
            t = _apply_local(t, measurements[i][o[i]], i, n)
        probs = np.real(np.diagonal(t.reshape(2 ** n, 2 ** n))).reshape((2,) * n)
        probs = np.where(probs < 1e-14, 0.0, probs)      # remove rounding noise
        pi[tuple(o)] = probs / probs.sum()
    return pi


def marginals(dist):
    """Per-agent marginals of one joint action distribution (array of shape (2,)*n)."""
    n = dist.ndim
    return [dist.sum(axis=tuple(j for j in range(n) if j != i)) for i in range(n)]


def product_model(pi):
    """Per-agent abstraction: replace every pi(. | o) by the product of its marginals."""
    out = {}
    for o, dist in pi.items():
        prod = np.array(1.0)
        for m in marginals(dist):
            prod = np.multiply.outer(prod, m)
        out[o] = prod
    return out


def is_no_signalling(pi, tol=1e-9):
    """Check that agent i's marginal depends only on its own observation."""
    n = len(next(iter(pi)))
    for i in range(n):
        seen = {}
        for o, dist in pi.items():
            m = marginals(dist)[i]
            if o[i] in seen and not np.allclose(seen[o[i]], m, atol=tol):
                return False
            seen.setdefault(o[i], m)
    return True


# ----------------------------------------------------------------------- DTMC
class Environment:
    """Interface. States and observations must be hashable.

    initial_state()                     -> state
    observation_dist(state)             -> list of (probability, observation)
    transition(state, obs, actions)     -> list of (probability, next_state)
    labels(state)                       -> set of label names
    An observation of None means 'no decision this step'; transition is then called
    with actions = None.
    """


def build_dtmc(env, pi):
    """Explore from the initial state and return (P, states, labels)."""
    index, states, frontier = {}, [], []
    s0 = env.initial_state()
    index[s0] = 0
    states.append(s0)
    frontier.append(s0)
    rows, cols, vals = [], [], []
    while frontier:
        s = frontier.pop()
        acc = {}
        for p_o, o in env.observation_dist(s):
            if o is None:
                for p_t, s2 in env.transition(s, None, None):
                    acc[s2] = acc.get(s2, 0.0) + p_o * p_t
                continue
            dist = pi[o]
            for a in itertools.product((0, 1), repeat=dist.ndim):
                p_a = dist[a]
                if p_a <= 0:
                    continue
                for p_t, s2 in env.transition(s, o, a):
                    acc[s2] = acc.get(s2, 0.0) + p_o * p_a * p_t
        for s2, p in acc.items():
            if s2 not in index:
                index[s2] = len(states)
                states.append(s2)
                frontier.append(s2)
            rows.append(index[s]); cols.append(index[s2]); vals.append(p)
    n = len(states)
    P = csr_matrix((vals, (rows, cols)), shape=(n, n))
    assert np.allclose(np.asarray(P.sum(axis=1)).ravel(), 1.0), "rows must sum to 1"
    labels = {}
    for i, s in enumerate(states):
        for lab in env.labels(s):
            labels.setdefault(lab, []).append(i)
    return P, states, labels


def bounded_reachability(P, target, K, init=0):
    """P(reach a state in `target` within K steps) from state `init`."""
    target = np.asarray(sorted(target), dtype=int)
    P = P.tolil(copy=True)
    for t in target:
        P.rows[t], P.data[t] = [t], [1.0]
    PT = P.tocsr().T.tocsr()
    dist = np.zeros(P.shape[0])
    dist[init] = 1.0
    for _ in range(K):
        dist = PT @ dist
    return float(dist[target].sum())


def export_storm(P, labels, basename, absorbing=None):
    """Write basename.tra / basename.lab (Storm explicit format). State 0 is initial.

    absorbing: optional label name whose states are made absorbing before export, so that
    bounded reachability of that label can be checked directly.
    """
    P = P.tolil(copy=True)
    if absorbing is not None:
        for t in labels.get(absorbing, []):
            P.rows[t], P.data[t] = [t], [1.0]
    P = P.tocoo()
    with open(basename + ".tra", "w") as fh:
        fh.write("dtmc\n")
        for s, d, v in sorted(zip(P.row.tolist(), P.col.tolist(), P.data.tolist())):
            fh.write(f"{s} {d} {v:.17g}\n")
    names = sorted(labels)
    with open(basename + ".lab", "w") as fh:
        fh.write("#DECLARATION\ninit " + " ".join(names) + "\n#END\n")
        per_state = {0: ["init"]}
        for name in names:
            for i in labels[name]:
                per_state.setdefault(i, []).append(name)
        for i in sorted(per_state):
            fh.write(f"{i} " + " ".join(per_state[i]) + "\n")
    return P.shape[0]


def export_prism(P, labels, basename):
    """Write basename.tra / basename.lab in PRISM's explicit format. State 0 is initial.

    .tra: first line "n m" (states, transitions), then "i j p" per transition.
    .lab: first line 0="init" 1="deadlock" 2="<label>" ..., then "state: label indices".
    Import with:  prism -importtrans X.tra -importlabels X.lab -dtmc PROPERTIES.props
    """
    P = P.tocoo()
    entries = sorted(zip(P.row.tolist(), P.col.tolist(), P.data.tolist()))
    n_states = P.shape[0]
    if n_states == 1:
        # PRISM cannot import a one-state model ("Invalid range (0-0)"): add one unreachable
        # absorbing state. It carries no label and does not change any result.
        entries.append((1, 1, 1.0))
        n_states = 2
    with open(basename + ".tra", "w") as fh:
        fh.write(f"{n_states} {len(entries)}\n")
        for s, d, v in entries:
            fh.write(f"{s} {d} {v:.17g}\n")
    names = ["init", "deadlock"] + sorted(labels)
    per_state = {0: [0]}
    for k, name in enumerate(names[2:], start=2):
        for i in labels[name]:
            per_state.setdefault(i, []).append(k)
    with open(basename + ".lab", "w") as fh:
        fh.write(" ".join(f'{k}="{name}"' for k, name in enumerate(names)) + "\n")
        for i in sorted(per_state):
            fh.write(f"{i}: " + " ".join(str(k) for k in per_state[i]) + "\n")
    return n_states
