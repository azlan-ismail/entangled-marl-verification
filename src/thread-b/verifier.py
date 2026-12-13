"""Vectorised verifier for the two-router queueing DTMC (same model as step 2).

Input: r[i, j] = P(split | x1 = SIZES[i], x2 = SIZES[j]) of a frozen joint policy.
Output: P1 = P(max backlog >= QO within K slots) and long-run mean wait.
"""
import numpy as np
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve

SIZES = np.arange(1, 7)
PX = 0.5 ** SIZES / (0.5 ** SIZES).sum()
MEAN_X = float((SIZES * PX).sum())
RHO = 0.8
LAM = RHO / MEAN_X
C1, C2 = LAM / (2 * (1 - RHO)), 0.25
W = C1 * np.outer(SIZES, SIZES) + C2 * (SIZES[:, None] + SIZES[None, :])
PXX = np.outer(PX, PX)
QO, K, QCAP = 20, 200, 60


def _events(r):
    """(prob, kind, a, b): kind 0 none, 1 split (a->srv0, b->srv1), 2/3 bunch."""
    ev = [(1 - LAM, 0, 0, 0)]
    for i in range(len(SIZES)):
        for j in range(len(SIZES)):
            base, s = LAM * PXX[i, j], r[i, j]
            x1, x2 = SIZES[i], SIZES[j]
            ev += [(base * s / 2, 1, x1, x2), (base * s / 2, 1, x2, x1),
                   (base * (1 - s) / 2, 2, x1, x2), (base * (1 - s) / 2, 3, x1, x2)]
    return [e for e in ev if e[0] > 0]


def _apply(q0, q1, kind, a, b):
    if kind == 0:
        return q0, q1, np.zeros_like(q0, dtype=float)
    if kind == 1:
        return q0 + a, q1 + b, (q0 + q1).astype(float)
    if kind == 2:
        return q0 + a + b, q1, 2.0 * q0 + (a + b) / 2
    return q0, q1 + a + b, 2.0 * q1 + (a + b) / 2


def p_overflow(r, qo=QO, k=K, return_matrix=False):
    n = qo
    q0, q1 = np.divmod(np.arange(n * n), n)
    absorb = n * n
    rows, cols, vals = [], [], []
    for pr, kind, a, b in _events(r):
        a0, a1, _ = _apply(q0, q1, kind, a, b)
        over = (a0 >= qo) | (a1 >= qo)
        d = np.where(over, absorb,
                     np.maximum(a0 - 1, 0) * n + np.maximum(a1 - 1, 0))
        rows.append(np.arange(n * n)); cols.append(d); vals.append(np.full(n * n, pr))
    rows.append([absorb]); cols.append([absorb]); vals.append([1.0])
    P = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n * n + 1, n * n + 1))
    dist = np.zeros(n * n + 1)
    dist[0] = 1.0
    PT = P.T.tocsr()
    for _ in range(k):
        dist = PT @ dist
    return (float(dist[absorb]), P) if return_matrix else float(dist[absorb])


def long_run(r, cap=QCAP):
    n = cap + 1
    q0, q1 = np.divmod(np.arange(n * n), n)
    rows, cols, vals = [], [], []
    wait = np.zeros(n * n)
    for pr, kind, a, b in _events(r):
        a0, a1, wt = _apply(q0, q1, kind, a, b)
        wait += pr * wt
        d = np.minimum(np.maximum(a0 - 1, 0), cap) * n + \
            np.minimum(np.maximum(a1 - 1, 0), cap)
        rows.append(np.arange(n * n)); cols.append(d); vals.append(np.full(n * n, pr))
    P = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n * n, n * n))
    A = (P.T - identity(n * n)).tolil()
    A[0, :] = 1.0
    rhs = np.zeros(n * n)
    rhs[0] = 1.0
    pi = spsolve(A.tocsr(), rhs)
    idle = ((q0 == 0).astype(float) + (q1 == 0)) / 2
    edge = pi[np.maximum(q0, q1) >= cap - 6].sum()
    return {"mean_wait": float(pi @ wait / (2 * LAM)),
            "idle_fraction": float(pi @ idle),
            "truncation_edge_mass": float(edge)}


def split_rate(r):
    return float((PXX * r).sum())


def verify(r):
    return {"split_rate": split_rate(r), "P1_overflow": p_overflow(r), **long_run(r)}
