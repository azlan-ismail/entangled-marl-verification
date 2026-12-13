"""Analyse verified trained policies against the designed frontiers."""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import verifier as V  # noqa: E402


def interp(front, key, metric, p):
    ps = [f["p"] for f in front]
    return float(np.interp(p, ps, [f[key][metric] for f in front]))


def noise_threshold(r, front):
    """Smallest Werner visibility v at which the noisy entangled policy still
    has a lower verified wait than the classical frontier at its realised rate."""
    best = None
    for v in np.round(np.arange(1.0, 0.749, -0.01), 2):
        rv = v * r + (1 - v) * 0.5
        pv = V.split_rate(rv)
        if V.long_run(rv)["mean_wait"] < interp(front, "classical", "mean_wait", pv):
            best = float(v)
        else:
            break
    return best


def main():
    runs = json.load(open("trained_results.json"))["runs"]
    front = json.load(open("frontier.json"))
    rows = []
    for r in runs:
        e, pr = r["verified_exact"], r["verified_product"]
        p = e["split_rate"]
        row = {"class": r["class"], "seed": r["seed"], "split_rate": p,
               "wait": e["mean_wait"], "P1": e["P1_overflow"],
               "wait_minus_classical_frontier": e["mean_wait"] - interp(front, "classical", "mean_wait", p),
               "wait_minus_entangled_frontier": e["mean_wait"] - interp(front, "entangled", "mean_wait", p),
               "P1_minus_classical_frontier": e["P1_overflow"] - interp(front, "classical", "P1_overflow", p),
               "product_split_rate": pr["split_rate"], "product_wait": pr["mean_wait"],
               "product_P1": pr["P1_overflow"],
               "mc_rel_err": r["mc_frozen_mean_wait"] / e["mean_wait"] - 1,
               "extraction_check": r.get("extraction_check_max_abs_diff")}
        if r["class"] == "entangled":
            row["noise_threshold_v"] = noise_threshold(np.array(r["r_matrix"]), front)
        rows.append(row)

    summary = {}
    for c in ("entangled", "shared_rand", "independent"):
        rs = [x for x in rows if x["class"] == c]
        g = np.array([x["wait_minus_classical_frontier"] for x in rs])
        summary[c] = {
            "runs": len(rs),
            "split_rate_range": [min(x["split_rate"] for x in rs), max(x["split_rate"] for x in rs)],
            "wait_gap_vs_classical_frontier_median": float(np.median(g)),
            "wait_gap_vs_classical_frontier_range": [float(g.min()), float(g.max())],
            "runs_beating_classical_frontier_wait": int((g < 0).sum()),
            "runs_beating_classical_frontier_P1": int(sum(x["P1_minus_classical_frontier"] < 0 for x in rs)),
            "median_abs_P1_error_of_product_model": float(np.median([abs(x["product_P1"] - x["P1"]) for x in rs])),
            "runs_where_product_understates_P1": int(sum(x["product_P1"] < x["P1"] for x in rs)),
            "max_abs_mc_rel_err": float(max(abs(x["mc_rel_err"]) for x in rs)),
        }
        if c == "entangled":
            th = [x["noise_threshold_v"] for x in rs]
            summary[c]["noise_threshold_v"] = th
            summary[c]["max_extraction_diff"] = max(x["extraction_check"] for x in rs)
    json.dump({"summary": summary, "rows": rows}, open("trained_analysis.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    plot(rows, front)


def plot(rows, front):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"entangled": ("#2a6f97", "o", "Trained entangled"),
             "shared_rand": ("#6c757d", "s", "Trained shared randomness"),
             "independent": ("#e09f3e", "^", "Trained independent")}
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ps = [f["p"] for f in front]
    ax[0].plot(ps, [f["classical"]["mean_wait"] for f in front], color="#6c757d",
               ls=":", lw=1.5, label="Designed best classical")
    ax[0].plot(ps, [f["entangled"]["mean_wait"] for f in front], color="#2a6f97",
               lw=1.5, label="Designed entangled")
    for c, (col, mk, lab) in style.items():
        rs = [x for x in rows if x["class"] == c]
        ax[0].scatter([x["split_rate"] for x in rs], [x["wait"] for x in rs],
                      color=col, marker=mk, s=28, label=lab, zorder=3,
                      edgecolor="white", linewidth=0.5)
    ax[0].set_xlim(0.08, 0.36)
    ax[0].set_ylim(5.2, 7.1)
    ax[0].set_xlabel("Split rate (share of pairs split across servers)")
    ax[0].set_ylabel("Verified long-run mean wait (slots)")
    ax[0].legend(frameon=False, fontsize=7.5)
    ax[0].set_title("Trained policies vs designed frontiers", fontsize=10, loc="left")

    order = sorted(rows, key=lambda x: (x["class"], x["P1"]))
    y = np.arange(len(order))
    for k, x in enumerate(order):
        col = style[x["class"]][0]
        ax[1].plot([x["P1"], x["product_P1"]], [k, k], color="#ced4da", lw=1, zorder=1)
        ax[1].scatter(x["P1"], k, color=col, s=18, zorder=2)
        ax[1].scatter(x["product_P1"], k, color="#c44536", marker="x", s=18, zorder=2)
    ax[1].set_yticks([])
    ax[1].set_xlabel("P(backlog ≥ 20 within 200 slots)")
    for c, (col, _, lab) in style.items():
        ax[1].scatter([], [], color=col, s=18, label=f"Exact joint: {lab[8:]}")
    ax[1].scatter([], [], color="#c44536", marker="x", s=18, label="Product of marginals")
    ax[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    ax[1].set_title("Overflow risk per trained policy", fontsize=10, loc="left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("trained_verification.png", dpi=200)


if __name__ == "__main__":
    main()
