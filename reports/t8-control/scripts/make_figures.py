"""Figures of the T8 result from reports/t8-control/tables/results.json.

    python reports/t8-control/scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
DATA = json.loads((HERE / "tables" / "results.json").read_text(encoding="utf-8"))
SHORT = {"grad_cam": "GC", "guided_backprop": "GBP", "integrated_gradients": "IG", "saliency": "Sal"}


def label(pair: str) -> str:
    a, b = pair.split("|")
    return f"{SHORT[a]}–{SHORT[b]}"


def delta_figure(grid: str, title: str, out: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    bound = DATA["bound"]
    for ax, role, name in zip(axes, ("negative_control", "main"), ("negative control models (4, verdict)", "main models (12, reference)"), strict=True):
        pairs = DATA["by_grid"][grid][role]["pairs"]
        names = list(pairs)
        for i, n in enumerate(names):
            p = pairs[n]
            lo, hi = p["delta_ci90"]
            color = "#1f6feb" if p["certain"] else "#9aa4b2"
            ax.plot([i, i], [lo, hi], color=color, lw=2.5)
            ax.plot(i, p["delta"], "o", color=color)
        ax.axhspan(-bound, bound, color="#2da44e", alpha=0.15, label="±0.03 (invariance bound)")
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_xticks(range(len(names)), [label(n) for n in names], rotation=30)
        ax.set_title(name)
        ax.set_xlabel("method pair (blue: order-certain pair, gray: not certain)")
    axes[0].set_ylabel("Δ (actual − counterfactual pair diff), 90% CI")
    axes[0].legend(loc="lower left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / out, dpi=140)
    plt.close(fig)


delta_figure("summary_range", "T8 summary range (k 5-20, primary): per-pair Δ between the two fills", "t8-delta-summary-range.png")
delta_figure("paper", "T8 paper grid (k 10-90, reference): per-pair Δ between the two fills", "t8-delta-paper-grid.png")
