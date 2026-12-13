"""Vector figures for the manuscript, drawn from the result files in results/thread-b."""
import json, math, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC, RES = sys.argv[1], sys.argv[2]
sys.path.insert(0, SRC)
import pilot_chsh_verification as pl

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8.5,
                     "pdf.fonttype": 42})
W = 5.15


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)


# Fig 1: CHSH pilot noise sweep
T, K = 3, 20
vs = np.linspace(0.5, 1, 101)
ex, pr = [], []
for v in vs:
    pi = pl.joint_policy(pl.werner(v))
    ex.append(pl.p_overload(1 - pl.win_prob(pi), T, K))
    pr.append(pl.p_overload(1 - pl.win_prob(pl.product_of_marginals(pi)), T, K))
cl = pl.p_overload(0.25, T, K)
fig, ax = plt.subplots(figsize=(W * 0.72, 2.5))
ax.plot(vs, ex, color=BLUE, lw=2, label="Exact joint policy")
ax.plot(vs, pr, color=ORANGE, lw=2, ls="--", label="Per-agent model")
ax.axhline(cl, color=MUTED, lw=1.5, ls=":", label="Classical optimum")
ax.axvline(1 / math.sqrt(2), color=GRID, lw=0.8)
ax.text(1 / math.sqrt(2) - 0.006, 0.05, r"$v = 1/\sqrt{2}$", color=MUTED, fontsize=7, ha="right")
ax.set_xlim(0.5, 1); ax.set_ylim(0, 1)
ax.set_xlabel("Werner visibility $v$"); ax.set_ylabel("Overload probability")
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.56))
style(ax); fig.tight_layout(); fig.savefig("figures/fig1_chsh_noise.pdf"); plt.close(fig)

# Fig 2: queueing, wait under noise (designed, load 0.8)
q = json.load(open(RES + "/queueing_results.json"))["noise_sweep"]
fig, ax = plt.subplots(figsize=(W * 0.72, 2.5))
ax.plot([s["v"] for s in q], [s["wait_entangled"] for s in q], color=BLUE, lw=2, label="Entangled (exact joint)")
ax.plot([s["v"] for s in q], [s["wait_best_classical_same_rate"] for s in q], color=MUTED, lw=1.5, ls=":",
        label="Best classical found at the same splitting rate")
ax.set_xlabel("Werner visibility $v$"); ax.set_ylabel("Long-run mean wait (slots)")
ax.legend(frameon=False); style(ax); fig.tight_layout(); fig.savefig("figures/fig2_queue_noise.pdf"); plt.close(fig)

# Fig 3: trained policies
cert = sorted(json.load(open(RES + "/classical_true_queue_rho0.8.json"))["rows"], key=lambda c: c["p"])
front = json.load(open(RES + "/frontier.json"))
tr = json.load(open(RES + "/trained_analysis.json"))["rows"]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
ax[0].plot([c["p"] for c in cert], [c["wait"]["best"] for c in cert], color=MUTED, lw=1.8, label="Best classical found")
ax[0].plot([f["p"] for f in front], [f["entangled"]["mean_wait"] for f in front], color=BLUE, lw=1.8, ls="--",
           label="Designed entangled")
cls = (("entangled", BLUE, "o", "Trained entangled"), ("shared_rand", ORANGE, "s", "Trained shared rand."),
       ("independent", AQUA, "^", "Trained independent"))
for c, col, mk, lab in cls:
    rs = [r for r in tr if r["class"] == c]
    ax[0].scatter([r["split_rate"] for r in rs], [r["wait"] for r in rs], color=col, marker=mk, s=22,
                  edgecolor="white", linewidth=0.8, zorder=3, label=lab)
ax[0].set_xlim(0.09, 0.27); ax[0].set_ylim(5.75, 7.05)
ax[0].set_xlabel("Splitting rate"); ax[0].set_ylabel("Long-run mean wait (slots)")
ax[0].set_xticks([0.10, 0.15, 0.20, 0.25, 0.30]); ax[0].set_xlim(0.09, 0.31); ax[0].set_ylim(5.45, 7.05)
ax[0].legend(frameon=False, loc="upper right"); ax[0].set_title("(a)", loc="left")
order = sorted(tr, key=lambda x: ([c[0] for c in cls].index(x["class"]), x["P1"]))
for k, x in enumerate(order):
    col = next(c[1] for c in cls if c[0] == x["class"])
    ax[1].plot([x["P1"], x["product_P1"]], [k, k], color=GRID, lw=1, zorder=1)
    ax[1].scatter(x["P1"], k, color=col, s=14, zorder=2)
    ax[1].scatter(x["product_P1"], k, color=INK, marker="x", s=14, lw=0.8, zorder=2)
ax[1].scatter([], [], color=MUTED, s=14, label="Exact joint policy")
ax[1].scatter([], [], color=INK, marker="x", s=14, lw=0.8, label="Per-agent model")
ax[1].set_yticks([])
ax[1].set_xlabel("Overflow probability"); ax[1].set_ylim(len(order) + 5, -1)
ax[1].legend(frameon=False, loc="upper right")
ax[1].set_title("(b)", loc="left")
for a in ax: style(a)
ax[1].grid(False)
fig.tight_layout(); fig.savefig("figures/fig3_trained.pdf"); plt.close(fig)

# Fig 4: load sweep
sw = json.load(open(RES + "/load_sweep.json"))["rows"]
rhos = sorted({r["rho"] for r in sw}); qos = sorted({r["qo"] for r in sw})
cols = dict(zip(qos, (BLUE, ORANGE, AQUA)))
fig, ax = plt.subplots(1, 2, figsize=(W, 2.5))
for k, qo in enumerate(qos):
    rs = [next(r for r in sw if r["rho"] == rho and r["qo"] == qo) for rho in rhos]
    x = np.arange(len(rhos)) + (k - 1) * 0.26
    ax[0].bar(x, [100 * (r["P1_product"] - r["P1_entangled"]) for r in rs], width=0.23, color=cols[qo],
              label=f"$Q = {qo}$")
    ax[1].bar(x, [100 * (r["P1_classical_best"] - r["P1_entangled"]) / r["P1_classical_best"] for r in rs],
              width=0.23, color=cols[qo], label=f"$Q = {qo}$")
ax[0].axhline(0, color=INK, lw=0.6)
ax[0].set_ylabel("Per-agent minus exact (pp)"); ax[0].set_title("(a)", loc="left")
ax[1].set_ylabel("Overflow reduction vs classical (%)"); ax[1].set_title("(b)", loc="left")
for a in ax:
    a.set_xticks(range(len(rhos))); a.set_xticklabels([f"{r:.1f}" for r in rhos])
    a.set_xlabel(r"Load per server $\ell$"); a.legend(frameon=False); style(a)
fig.tight_layout(); fig.savefig("figures/fig4_load_sweep.pdf"); plt.close(fig)
