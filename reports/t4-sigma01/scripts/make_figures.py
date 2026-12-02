"""Figures of the T4 result from tables/results.json and tables/ceiling.json.

    python reports/t4-sigma01/scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
data = json.loads((HERE / "tables" / "results.json").read_text(encoding="utf-8"))
ceiling = json.loads((HERE / "tables" / "ceiling.json").read_text(encoding="utf-8"))
SHORT = {"grad_cam": "GC", "guided_backprop": "GBP", "integrated_gradients": "IG", "saliency": "Sal"}


def label(pair: str) -> str:
    a, b = pair.split("|")
    return f"{SHORT[a]}-{SHORT[b]}"


# Figure 1: actual-ROAD order margin per pair, sigma 0.1 (this run) against sigma 0.01 (ext-alpha03).
names = sorted(set(data["pairs"]) | set(data["reference_ext_alpha03"]["pairs"]))
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for i, name in enumerate(names):
    for dx, key, color, text in ((-0.12, "pairs", "#1f6feb", "sigma 0.1 (T4)"),
                                 (0.12, "reference_ext_alpha03", "#9a6700", "sigma 0.01 (ext-alpha03)")):
        table = data[key] if key == "pairs" else data[key]["pairs"]
        if name not in table:
            ax.annotate("not order-certain", (i + dx, 0.0), rotation=90, ha="center", va="center", fontsize=8, color=color)
            continue
        row = table[name]
        lo, hi = row["actual_margin_ci95"]
        ax.plot([i + dx, i + dx], [lo, hi], color=color, lw=2.5)
        ax.plot(i + dx, row["actual_margin"], "o", color=color, label=text if i == 0 or name == names[0] else None)
ax.axhline(0, color="#444", lw=0.8)
ax.set_xticks(range(len(names)), [label(n) for n in names])
ax.set_ylabel("order margin, actual ROAD (95% CI)")
ax.set_title("T4: no pair reverses at sigma 0.1; GC-IG is not order-certain")
handles, labels = ax.get_legend_handles_labels()
ax.legend(dict(zip(labels, handles, strict=False)).values(), dict(zip(labels, handles, strict=False)).keys(), loc="upper left", bbox_to_anchor=(0.0, 1.0))
fig.tight_layout()
fig.savefig(HERE / "figures" / "t4-order-margins.png", dpi=140)
plt.close(fig)

# Figure 2: counterfactual ROAD score per method (ceiling check).
scores = ceiling["mean_counterfactual_score"]
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar([SHORT[m] for m in scores], list(scores.values()), color="#1f6feb")
ax.axhline(ceiling["threshold"], color="#cf222e", ls="--", label=f"ceiling threshold {ceiling['threshold']}")
ax.set_ylim(0, 1)
ax.set_ylabel("mean counterfactual ROAD score")
ax.set_title("T4: no ceiling (0 of 4 methods at 0.95)")
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "figures" / "t4-ceiling.png", dpi=140)
