"""Figures for the watermark shape run report, from out/<run>/analysis/summary.json and analysis/shapes/erase-order.npz.

    python reports/<run>/scripts/make_figures.py <run>   -> reports/<run>/figures/*.png

1_shape_orders   one photo, model main-000: each shape's erase order inside the 12x12 watermark and the erased cells at
                 four k. Every shape erases the same count at a given k; only the cells differ.
2_curves         mean P(cat) against k for each shape and fill (counterfactual, scale 0.5, scale 1, placebo)
3_responses      response per shape (scale 0.5, scale 1, placebo; main models, 95%) and negative control (90%)
4_pairs          pooled pair differences a - b for counterfactual P(cat) and response, Holm-rejected pairs marked
5_h2_road        H2 contrast by k, and the four method shapes' ROAD score inside the watermark per fill (auxiliary)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run = sys.argv[1]
REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "out" / run
FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ws = json.loads((RUN / "analysis/summary.json").read_text())["watermark_shapes"]
SHAPES, KS = ws["shapes"], ws["ks"]
SHORT = {"wm_guided_backprop": "GB order", "wm_grad_cam": "Grad-CAM order", "wm_integrated_gradients": "IG order",
         "wm_saliency": "Saliency order", "wm_lattice": "lattice", "wm_rows": "rows (top first)",
         "wm_border_first": "border first", "wm_interior_first": "interior first", "wm_random": "random"}
FILL = {"counterfactual": ("k", "--", "counterfactual"), "actual-s0.5": ("salmon", "-", "actual, scale 0.5"),
        "actual-s1": ("C3", "-", "actual = existing ROAD (scale 1)"), "placebo": ("C2", ":", "placebo (green)")}
SIDE, ORIGIN, WIDTH = 12, 20, 32  # bottom-right 12x12 watermark in a 32x32 photo


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(FIG / name)


# 1. erase orders ----------------------------------------------------------------------------------------------------
orders = np.load(RUN / "analysis/shapes/erase-order.npz")
show_ks = [3, 5, 9, 12]
counts = {int(k): v[0] for k, v in ws["checks"]["inside_erased_by_k"].items()}
fig, axes = plt.subplots(len(SHAPES), 1 + len(show_ks), figsize=(2.0 * (1 + len(show_ks)), 2.0 * len(SHAPES)))
for row, shape in enumerate(SHAPES):
    order = orders[f"main-000/{shape}"][0].astype(int)  # the first test photo
    rank = np.zeros((SIDE, SIDE))
    rank[order // WIDTH - ORIGIN, order % WIDTH - ORIGIN] = np.arange(order.size)
    axes[row, 0].imshow(rank, cmap="viridis")
    axes[row, 0].set_ylabel(SHORT[shape], fontsize=10)
    for col, k in enumerate(show_ks, start=1):
        img = np.ones((SIDE, SIDE, 3)) * np.array([1.0, 0.0, 1.0])  # remaining watermark: magenta
        gone = order[: counts[k]]
        img[gone // WIDTH - ORIGIN, gone % WIDTH - ORIGIN] = 0.0  # erased: black
        axes[row, col].imshow(img)
        if row == 0:
            axes[row, col].set_title(f"k {k}%: {counts[k]} of 144 erased", fontsize=9)
    if row == 0:
        axes[row, 0].set_title("erase order (early = dark)", fontsize=9)
for ax in axes.ravel():
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.suptitle("Watermark shapes: same erased count per k, different cells (photo 1, main-000)", y=1.005)
save(fig, "1_shape_orders.png")

# 2. curves per shape ------------------------------------------------------------------------------------------------
curves = ws["main"]["curves"]
fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True, sharey=True)
for ax, shape in zip(axes.ravel(), SHAPES, strict=True):
    for fill, (color, style, label) in FILL.items():
        ax.plot(KS, curves[fill][shape], color=color, linestyle=style, label=label)
    ax.set_title(SHORT[shape])
    ax.grid(alpha=0.3)
for ax in axes[-1]:
    ax.set_xlabel("k (%)")
for ax in axes[:, 0]:
    ax.set_ylabel("mean P(cat), main models")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Mean P(cat) inside-the-watermark erasure, per shape and fill")
fig.tight_layout()
save(fig, "2_curves.png")

# 3. responses -------------------------------------------------------------------------------------------------------
per, nc = ws["main"]["per_shape"], ws["negative_control"]["by_shape"]
bound = ws["negative_control"]["equivalence_bound"]
x = np.arange(len(SHAPES))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True)
for offset, key, color, label in ((-0.2, "response_half", "salmon", "scale 0.5"), (0.0, "response_one", "C3", "scale 1"),
                                  (0.2, "leak_control_response", "C2", "placebo (green)")):
    est = np.array([per[s][key]["estimate"] for s in SHAPES])
    err = np.array([[est[i] - per[s][key]["low"], per[s][key]["high"] - est[i]] for i, s in enumerate(SHAPES)]).T
    a1.errorbar(x + offset, est, yerr=err, fmt="o", color=color, capsize=3, label=label)
a1.axhline(0, color="k", lw=0.8)
a1.set_ylabel("response (main models, 95%)")
a1.legend()
a1.set_title("Response per watermark shape, k 1-14 pooled")
for offset, key, color, label in ((-0.1, "response_half", "salmon", "scale 0.5"), (0.1, "response_one", "C3", "scale 1")):
    est = np.array([nc[s][key]["estimate"] for s in SHAPES])
    err = np.array([[est[i] - nc[s][key]["low"], nc[s][key]["high"] - est[i]] for i, s in enumerate(SHAPES)]).T
    a2.errorbar(x + offset, est, yerr=err, fmt="o", color=color, capsize=3, label=label)
a2.axhspan(-bound, bound, color="0.85", label=f"equivalence bound ±{bound}")
a2.axhline(0, color="k", lw=0.8)
a2.set_ylabel("response (negative control, 90%)")
a2.legend()
a2.set_xticks(x, [SHORT[s] for s in SHAPES], rotation=30, ha="right")
fig.tight_layout()
save(fig, "3_responses.png")

# 4. pair differences ------------------------------------------------------------------------------------------------
pooled = [p for p in ws["pair_differences"] if p["k"] == "pooled"]
fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
for ax, quantity in zip(axes, ("counterfactual", "response"), strict=True):
    mat, mark = np.full((len(SHAPES),) * 2, np.nan), np.zeros((len(SHAPES),) * 2, bool)
    for p in pooled:
        if p["quantity"] != quantity:
            continue
        i, j = SHAPES.index(p["a"]), SHAPES.index(p["b"])
        mat[i, j], mat[j, i] = p["estimate"], -p["estimate"]
        mark[i, j] = mark[j, i] = bool(p["holm_rejected"])
    lim = np.nanmax(np.abs(mat))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for i in range(len(SHAPES)):
        for j in range(len(SHAPES)):
            if i != j:
                ax.text(j, i, f"{mat[i, j]:+.2f}" + ("*" if mark[i, j] else ""), ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(SHAPES)), [SHORT[s] for s in SHAPES], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(SHAPES)), [SHORT[s] for s in SHAPES], fontsize=8)
    ax.set_title(f"row - column, {'counterfactual P(cat)' if quantity == 'counterfactual' else 'response (scale 1)'}"
                 "\n(* Holm-rejected among 36 pairs)")
    fig.colorbar(im, ax=ax, shrink=0.7)
fig.tight_layout()
save(fig, "4_pairs.png")

# 5. H2 by k and the method shapes' ROAD score -----------------------------------------------------------------------
h2 = ws["main"]["H2"]["by_k"]
road = ws["main"]["road_inside_watermark"]["scores"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
ks = [int(k) for k in h2]
est = np.array([h2[str(k)]["estimate"] for k in ks])
a1.fill_between(ks, [h2[str(k)]["low"] for k in ks], [h2[str(k)]["high"] for k in ks], color="C0", alpha=0.25)
a1.plot(ks, est, "o-", color="C0")
a1.axhline(0, color="k", lw=0.8)
a1.set_xlabel("k (%)")
a1.set_ylabel("response: (lattice, interior first) - (rows, border first)")
a1.set_title("H2 scatter contrast by k (95%)")
fills = ["counterfactual", "actual-s0.5", "actual-s1"]
for i, shape in enumerate(road):
    vals = [road[shape][f]["estimate"] for f in fills]
    lo = [road[shape][f]["estimate"] - road[shape][f]["low"] for f in fills]
    hi = [road[shape][f]["high"] - road[shape][f]["estimate"] for f in fills]
    a2.errorbar(np.arange(3) + (i - 1.5) * 0.08, vals, yerr=[lo, hi], fmt="o-", capsize=3, label=SHORT[shape])
a2.set_xticks(range(3), ["counterfactual", "scale 0.5", "scale 1 (existing ROAD)"])
a2.set_ylabel("ROAD accuracy inside the watermark, k 1-14 (lower = 'more faithful')")
a2.set_title("Method shapes: ROAD score inside the watermark (auxiliary)")
a2.legend()
fig.tight_layout()
save(fig, "5_h2_road.png")
