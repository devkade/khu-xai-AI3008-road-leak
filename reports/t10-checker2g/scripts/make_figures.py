"""Order margins of the order-certain pairs: out/<run>/analysis/summary.json + tables/results.json -> figures/t10-order-margins.png."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[3]
run = sys.argv[1] if len(sys.argv) > 1 else root.name.removeprefix("rr-") if root.name.startswith("rr-") else "t10-alpha03g"
rep = Path(__file__).resolve().parents[1]
summary = json.loads((root / "out" / run / "analysis" / "summary.json").read_text())
res = json.loads((rep / "tables" / "results.json").read_text())
margins = summary["order_margins"]["actual-s1"]
new, reversed_new = set(res["counts"]["certain_new"]), set(res["counts"]["reversed_new"])
short = {"grad_cam": "GC", "grad_cam_dense": "GC8", "guided_backprop": "GBP", "integrated_gradients": "IG", "occlusion": "Occ",
         "rise": "RISE", "saliency": "Sal"}
rows = sorted(margins.items(), key=lambda kv: kv[1]["estimate"])
fig, ax = plt.subplots(figsize=(8, 0.34 * len(rows) + 1.4))
for i, (pair, m) in enumerate(rows):
    a, b = pair.split("|")
    col = "#b3261e" if pair in reversed_new else ("#2f5bd3" if pair in new else "#7a8294")
    ax.plot(m["ci95"], [i, i], color=col, lw=2.4)
    ax.plot(m["estimate"], i, "o", color=col)
ax.set_yticks(range(len(rows)), [f"{short[p.split('|')[0]]}–{short[p.split('|')[1]]}" for p, _ in rows])
ax.axvline(0, color="#1d2330", lw=1)
ax.set_xlabel("order margin of the actual ROAD (95% CI); < 0 = order reversed")
ax.set_title(f"{run}: order-certain pairs (red = reversed new, blue = new, gray = old)")
fig.tight_layout()
out = rep / "figures" / "t10-order-margins.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150)
print(out)
