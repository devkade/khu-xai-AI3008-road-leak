"""Figure of the T9 result from tables/results.json.

    python reports/t9-checker-on-solid-half/scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
data = json.loads((HERE / "tables" / "results.json").read_text(encoding="utf-8"))
cells = data["cells"]
names = list(cells)
series = (("reference_ci90", "reference_response", "#9a6700", "(A) reference: " + data["reference_run"]),
          ("transplant_ci90", "transplant_response", "#1f6feb", "(B) transplant: this run"),
          ("control_ci90", "control_response", "#6e7781", "(C) negative control"))
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for j, (ci, point, color, text) in enumerate(series):
    for i, name in enumerate(names):
        x = i + (j - 1) * 0.22
        lo, hi = cells[name][ci]
        ax.plot([x, x], [lo, hi], color=color, lw=2.5)
        ax.plot(x, cells[name][point], "o", color=color, label=text if i == 0 else None)
ax.axhspan(-data["bound"], data["bound"], color="#2da44e", alpha=0.12, label="+-0.03")
ax.axhline(0, color="#444", lw=0.8)
ax.set_xticks(range(len(names)), [n.replace("|", "\nscale ") for n in names])
ax.set_ylabel("response (90% CI)")
p = data["counterfactual_p_correct_mean"]["shortcut_first"]
ax.set_title(f"T9 checker-on-solid-half: counterfactual p_correct {p:.4f} < {data['floor_threshold']} (floor)")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "figures" / "t9-responses.png", dpi=140)
