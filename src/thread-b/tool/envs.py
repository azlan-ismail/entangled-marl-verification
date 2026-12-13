"""Environments for qmav: the backlog coordination game (n agents) and the two-router queue."""
import itertools
import math

import numpy as np

import qmav


# ------------------------------------------------------------ coordination game
class BacklogGame(qmav.Environment):
    """Each round the agents receive private bits; a failed round adds one unit of backlog,
    a successful round removes one. Label 'overload' when the backlog reaches `limit`.

    n = 2 : CHSH rule      win iff a1 xor a2 == x1 and x2          (all four inputs)
    n >= 3: parity rule    inputs have an even number of ones;
                           win iff xor(a) == (sum(x) / 2) mod 2
    """

    def __init__(self, n, limit=3):
        self.n, self.limit = n, limit
        if n == 2:
            self.inputs = list(itertools.product((0, 1), repeat=2))
        else:
            self.inputs = [x for x in itertools.product((0, 1), repeat=n) if sum(x) % 2 == 0]

    def win(self, x, a):
        parity = sum(a) % 2
        return parity == (x[0] & x[1]) if self.n == 2 else parity == (sum(x) // 2) % 2

    def initial_state(self):
        return 0

    def observation_dist(self, s):
        if s >= self.limit:
            return [(1.0, None)]
        return [(1.0 / len(self.inputs), x) for x in self.inputs]

    def transition(self, s, o, a):
        if o is None:
            return [(1.0, s)]
        return [(1.0, max(s - 1, 0) if self.win(o, a) else s + 1)]

    def labels(self, s):
        return {"overload"} if s >= self.limit else set()


def game_measurements(n):
    """Optimal quantum strategy on the n-qubit GHZ state."""
    if n == 2:
        return [{0: qmav.bloch_measurement(0.0), 1: qmav.bloch_measurement(math.pi / 2)},
                {0: qmav.bloch_measurement(math.pi / 4), 1: qmav.bloch_measurement(-math.pi / 4)}]
    x_basis = qmav.bloch_measurement(math.pi / 2, 0.0)
    y_basis = qmav.bloch_measurement(math.pi / 2, math.pi / 2)
    return [{0: x_basis, 1: y_basis} for _ in range(n)]


def win_probability(env, pi):
    return sum(pi[x][a] for x in env.inputs for a in itertools.product((0, 1), repeat=env.n)
               if env.win(x, a)) / len(env.inputs)


def best_classical_win(env):
    """Exact optimum over deterministic local strategies (shared randomness cannot beat it)."""
    n, best = env.n, 0.0
    for strat in itertools.product(range(4), repeat=n):      # each agent: (a if x=0, a if x=1)
        wins = sum(env.win(x, tuple((strat[i] >> x[i]) & 1 for i in range(n))) for x in env.inputs)
        best = max(best, wins / len(env.inputs))
    return best


# -------------------------------------------------------------- two-router queue
class QueueEnv(qmav.Environment):
    """Discrete-time two-router / two-server queue of the paper (overflow property)."""

    SIZES = np.arange(1, 7)
    PX = 0.5 ** SIZES / (0.5 ** SIZES).sum()

    def __init__(self, rho=0.8, limit=20):
        self.limit = limit
        self.lam = rho / float((self.SIZES * self.PX).sum())

    def initial_state(self):
        return (0, 0)

    def observation_dist(self, s):
        if s == "over":
            return [(1.0, None)]
        out = [(1 - self.lam, None)]
        for i, j in itertools.product(range(6), repeat=2):
            out.append((self.lam * self.PX[i] * self.PX[j], (i, j)))
        return out

    def _settle(self, q0, q1):
        if max(q0, q1) >= self.limit:
            return "over"
        return (max(q0 - 1, 0), max(q1 - 1, 0))

    def transition(self, s, o, a):
        if s == "over":
            return [(1.0, "over")]
        q0, q1 = s
        if o is None:
            return [(1.0, self._settle(q0, q1))]
        x1, x2 = int(self.SIZES[o[0]]), int(self.SIZES[o[1]])
        if a[0] != a[1]:                                   # split, uniform relabelling
            return [(0.5, self._settle(q0 + x1, q1 + x2)), (0.5, self._settle(q0 + x2, q1 + x1))]
        return [(0.5, self._settle(q0 + x1 + x2, q1)), (0.5, self._settle(q0, q1 + x1 + x2))]

    def labels(self, s):
        return {"overflow"} if s == "over" else set()


def singlet():
    psi = np.array([0, 1, -1, 0], dtype=complex) / math.sqrt(2)
    return np.outer(psi, psi.conj())
