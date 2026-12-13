"""Verified wait/overflow frontiers of DESIGNED strategies across split rates.

For each split rate p: design the best classical shared-randomness strategy
(exact LP over all deterministic local strategy pairs) and the entangled
strategy (singlet, SLSQP over measurement angles) on the surrogate objective,
then verify both on the queue DTMC. Trained policies are compared against these
curves at their own realised split rate.
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import queueing_verification as s2  # noqa: E402
import verifier as V  # noqa: E402


def main(out_path):
    rows = []
    for p in np.round(np.arange(0.05, 0.501, 0.025), 3):
        pi_c, _ = s2.design_classical(p)
        _, _, pi_q = s2.design_quantum(p, restarts=20)
        r_c, r_q = s2.split_prob(pi_c), s2.split_prob(pi_q)
        rows.append({"p": float(p),
                     "classical": V.verify(r_c), "entangled": V.verify(r_q)})
        print(p, round(rows[-1]["classical"]["mean_wait"], 4),
              round(rows[-1]["entangled"]["mean_wait"], 4), flush=True)
    with open(out_path, "w") as fh:
        json.dump(rows, fh, indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
