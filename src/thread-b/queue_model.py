"""Parametrised two-router queueing DTMC with exact gradients in the split matrix r.

Same dynamics as verifier.py (step 2/3), but with load RHO and overflow threshold
QO as parameters, and with exact derivatives of
  * the long-run mean wait  J(r)   (via stationary distribution and bias vector), and
  * the bounded overflow probability P1(r) = P(max backlog >= QO within K slots)
    (via forward/backward recursions),
with respect to every entry r[i, j] = P(split | x1 = i, x2 = j).
Both P and the per-slot cost are affine in r, which makes these derivatives exact.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

SIZES = np.arange(1, 7)
PX = 0.5 ** SIZES / (0.5 ** SIZES).sum()
MEAN_X = float((SIZES * PX).sum())
PXX = np.outer(PX, PX)
NS = len(SIZES)


class QueueModel:
    def __init__(self, rho=0.8, qo=20, k=200, cap=60):
        self.rho, self.qo, self.k, self.cap = rho, qo, k, cap
        self.lam = rho / MEAN_X
        self._build_longrun()
        self._build_overflow()

    # ------------------------------------------------------------ structure
    @staticmethod
    def _apply(q0, q1, kind, a, b):
        if kind == "s1":
            return q0 + a, q1 + b, (q0 + q1).astype(float)
        if kind == "s2":
            return q0 + b, q1 + a, (q0 + q1).astype(float)
        if kind == "b0":
            return q0 + a + b, q1, 2.0 * q0 + (a + b) / 2
        return q0, q1 + a + b, 2.0 * q1 + (a + b) / 2

    def _build_longrun(self):
        n = self.cap + 1
        self.n_lr = n * n
        q0, q1 = np.divmod(np.arange(n * n), n)
        dest = lambda a0, a1: (np.minimum(np.maximum(a0 - 1, 0), self.cap) * n +  # noqa: E731
                               np.minimum(np.maximum(a1 - 1, 0), self.cap))
        self.lr_none = dest(q0, q1)
        self.lr_dest, self.lr_wait = {}, {}
        for i in range(NS):
            for j in range(NS):
                for kind in ("s1", "s2", "b0", "b1"):
                    a0, a1, wt = self._apply(q0, q1, kind, SIZES[i], SIZES[j])
                    self.lr_dest[i, j, kind] = dest(a0, a1)
                    self.lr_wait[i, j, kind] = wt
        self.lr_q = (q0, q1)

    def _build_overflow(self):
        n = self.qo
        self.n_of = n * n + 1
        absorb = n * n
        q0, q1 = np.divmod(np.arange(n * n), n)
        self.of_none = np.maximum(q0 - 1, 0) * n + np.maximum(q1 - 1, 0)
        self.of_dest = {}
        for i in range(NS):
            for j in range(NS):
                for kind in ("s1", "s2", "b0", "b1"):
                    a0, a1, _ = self._apply(q0, q1, kind, SIZES[i], SIZES[j])
                    over = (a0 >= n) | (a1 >= n)
                    self.of_dest[i, j, kind] = np.where(
                        over, absorb, np.maximum(a0 - 1, 0) * n + np.maximum(a1 - 1, 0))

    def _weights(self, r):
        """Probability of each (i, j, kind) event per slot."""
        w = {}
        for i in range(NS):
            for j in range(NS):
                base = self.lam * PXX[i, j]
                w[i, j, "s1"] = w[i, j, "s2"] = base * r[i, j] / 2
                w[i, j, "b0"] = w[i, j, "b1"] = base * (1 - r[i, j]) / 2
        return w

    # -------------------------------------------------------------- long run
    def _P_lr(self, r):
        m = self.n_lr
        rows = [np.arange(m)]
        cols = [self.lr_none]
        vals = [np.full(m, 1 - self.lam)]
        cost = np.zeros(m)
        for key, p in self._weights(r).items():
            if p <= 0:
                continue
            rows.append(np.arange(m)); cols.append(self.lr_dest[key])
            vals.append(np.full(m, p))
            cost += p * self.lr_wait[key]
        P = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(m, m))
        return P, cost

    def long_run(self, r, grad=False):
        P, c = self._P_lr(r)
        m = self.n_lr
        A = (P.T - _eye(m)).tolil()
        A[0, :] = 1.0
        rhs = np.zeros(m); rhs[0] = 1.0
        pi = spsolve(A.tocsr(), rhs)
        g = float(pi @ c)
        out = {"mean_wait": g / (2 * self.lam),
               "edge_mass": float(pi[np.maximum(*self.lr_q) >= self.cap - 6].sum())}
        if not grad:
            return out
        # bias vector: (I - P) h = c - g, h[0] = 0
        M = (_eye(m) - P).tocsr()[1:, 1:]
        h = np.zeros(m)
        h[1:] = spsolve(M.tocsc(), (c - g)[1:])
        G = np.zeros((NS, NS))
        for i in range(NS):
            for j in range(NS):
                base = self.lam * PXX[i, j] / 2
                d = self.lr_dest
                dh = h[d[i, j, "s1"]] + h[d[i, j, "s2"]] - h[d[i, j, "b0"]] - h[d[i, j, "b1"]]
                wv = self.lr_wait
                dc = wv[i, j, "s1"] + wv[i, j, "s2"] - wv[i, j, "b0"] - wv[i, j, "b1"]
                G[i, j] = base * float(pi @ (dc + dh))
        out["grad_mean_wait"] = G / (2 * self.lam)
        return out

    # ---------------------------------------------------------------- overflow
    def _P_of(self, r):
        m = self.n_of
        absorb = m - 1
        rows = [np.arange(absorb)]
        cols = [self.of_none]
        vals = [np.full(absorb, 1 - self.lam)]
        for key, p in self._weights(r).items():
            if p <= 0:
                continue
            rows.append(np.arange(absorb)); cols.append(self.of_dest[key])
            vals.append(np.full(absorb, p))
        rows.append([absorb]); cols.append([absorb]); vals.append([1.0])
        return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(m, m))

    def overflow(self, r, grad=False):
        P = self._P_of(r)
        PT = P.T.tocsr()
        m = self.n_of
        alpha = np.zeros((self.k + 1, m))
        alpha[0, 0] = 1.0
        for t in range(self.k):
            alpha[t + 1] = PT @ alpha[t]
        out = {"P1": float(alpha[self.k, m - 1])}
        if not grad:
            return out
        beta = np.zeros((self.k + 1, m))
        beta[0, m - 1] = 1.0
        for t in range(self.k):
            beta[t + 1] = P @ beta[t]
        # dP1/dr_ij = sum_t alpha_t D_ij beta_{K-1-t}; D_ij only acts on non-absorbing rows
        A = alpha[:self.k, :m - 1]            # t = 0..K-1
        Bk = beta[self.k - 1::-1]             # beta_{K-1-t}
        G = np.zeros((NS, NS))
        d = self.of_dest
        for i in range(NS):
            for j in range(NS):
                base = self.lam * PXX[i, j] / 2
                diff = (Bk[:, d[i, j, "s1"]] + Bk[:, d[i, j, "s2"]]
                        - Bk[:, d[i, j, "b0"]] - Bk[:, d[i, j, "b1"]])
                G[i, j] = base * float(np.sum(A * diff))
        out["grad_P1"] = G
        return out


def _eye(m):
    from scipy.sparse import identity
    return identity(m, format="csr")


def split_rate(r):
    return float((PXX * r).sum())


def local_vertices():
    """All distinct deterministic local strategy pairs as split matrices."""
    seen, out = set(), []
    for a in range(2 ** NS):
        av = np.array([(a >> k) & 1 for k in range(NS)])
        for b in range(2 ** NS):
            bv = np.array([(b >> k) & 1 for k in range(NS)])
            r = (av[:, None] != bv[None, :]).astype(float)
            key = r.tobytes()
            if key not in seen:
                seen.add(key)
                out.append(r)
    return np.array(out)
