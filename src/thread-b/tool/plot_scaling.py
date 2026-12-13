"""Figure for the multi-agent study. Usage: python plot_scaling.py RESULTS.json OUT_BASENAME"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLS = {2: "#2a78d6", 3: "#eb6834", 4: "#1baf7a", 5: "#eda100"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.titlesize": 8.5, "pdf.fonttype": 42})


def main(res_path, out):
    res = json.load(open(res_path))
    fig, ax = plt.subplots(1, 2, figsize=(5.15, 2.5))
    for g in res["games"]:
        n = g["n"]
        ax[0].plot([x["p"] for x in g["noise"]], [x["overload_exact"] for x in g["noise"]],
                   color=COLS[n], lw=1.8, marker="o", ms=3.5, label=f"{n} agents")
    ax[0].axhline(res["games"][0]["noise"][0]["overload_per_agent"], color=INK, lw=1.2, ls="--")
    ax[0].text(0.002, 0.862, "Per-agent model, any number of agents", fontsize=7, color=MUTED, va="bottom")
    ax[0].set_ylim(0, 1)
    ax[0].set_xlabel(r"Depolarising strength per qubit $\gamma$")
    ax[0].set_ylabel("Overload probability")
    ax[0].legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.6))
    ax[0].set_title("(a)", loc="left")
    e = res["extraction"]
    ax[1].plot([x["n"] for x in e], [x["seconds"] for x in e], color=COLS[2], lw=1.8, marker="o", ms=3.5)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Number of agents")
    ax[1].set_ylabel("Extraction time (s)")
    ax[1].set_title("(b)", loc="left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color=GRID, lw=0.5)
        a.set_axisbelow(True)
        a.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
