"""Gate-vs-pc figure from reports/t6-pc-pilot/tables/gates.json.

    python reports/t6-pc-pilot/scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
rows = json.loads((HERE / "tables" / "gates.json").read_text(encoding="utf-8"))["rows"]
verdict = json.loads((HERE / "tables" / "verdict.json").read_text(encoding="utf-8"))

fig, ax = plt.subplots(figsize=(6.4, 4.2))
pc = [r["pc"] * 100 for r in rows]
gate = [r["gate"] for r in rows]
ax.plot(pc, gate, "o-", color="#1f6feb")
for x, y in zip(pc, gate, strict=True):
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
ax.axhline(verdict["gate_threshold"], color="#cf222e", ls="--", label=f"gate threshold {verdict['gate_threshold']}")
ax.set_xlabel("pc (% of training photos carrying the shortcut)")
ax.set_ylabel("gate (share of val. cats flipped by watermark)")
ax.set_ylim(0, 1)
ax.legend(loc="upper left")
ax.set_title("T6 stage 1: no pc in 60-90% reaches the gate")
fig.tight_layout()
fig.savefig(HERE / "figures" / "t6-gate-vs-pc.png", dpi=140)
