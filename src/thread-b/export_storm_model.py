"""Export the step-2 overflow DTMC (designed entangled policy, p = 0.20) for Storm.

Writes a compact explicit-format model in which every state has outgoing
transitions (backlogs 0..QO-1 per server plus one absorbing 'overflow' state).

    storm --explicit overflow_model.tra overflow_model.lab \
          --prop 'P=? [F<=200 "overflow"]'

The expected value is printed by this script (0.484 for the default model).
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import queueing_verification as s2  # noqa: E402
import verifier as V  # noqa: E402


def main(out_dir):
    _, _, pi_q = s2.design_quantum(0.20)
    p1, P = V.p_overflow(s2.split_prob(pi_q), return_matrix=True)
    P = P.tocoo()
    n_states = P.shape[0]
    assert len(set(P.row.tolist())) == n_states, "every state needs a transition"
    sums = np.asarray(P.tocsr().sum(axis=1)).ravel()
    assert np.allclose(sums, 1.0), "rows must be stochastic"
    with open(f"{out_dir}/overflow_model.tra", "w") as fh:
        fh.write("dtmc\n")
        for s, d, v in sorted(zip(P.row.tolist(), P.col.tolist(), P.data.tolist())):
            fh.write(f"{s} {d} {v:.17g}\n")
    with open(f"{out_dir}/overflow_model.lab", "w") as fh:
        fh.write("#DECLARATION\ninit overflow\n#END\n0 init\n"
                 f"{n_states - 1} overflow\n")

    # Independent re-check: re-read the written file and recompute P(F<=K overflow).
    rows = [l.split() for l in open(f"{out_dir}/overflow_model.tra").read().split("\n")[1:] if l]
    M = np.zeros((n_states, n_states))
    for s, d, v in rows:
        M[int(s), int(d)] += float(v)
    dist = np.zeros(n_states)
    dist[0] = 1.0
    for _ in range(V.K):
        dist = dist @ M
    print(f"states={n_states}  P1(verifier)={p1:.12f}  P1(from file)={dist[-1]:.12f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
