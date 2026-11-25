"""P1 (#81 B5): order margins of all six method pairs, every run, in one figure.

Reads out/<run>/analysis/summary.json from each run/<run> branch (git show, no checkout) and writes
reports/followup/figures/p1_order_margins.png and tables/p1_order_margins.csv. The order margin is the scale-1
(existing ROAD) score difference with the counterfactual order's sign (docs/experiment.md 4절); below zero is a
reversal. Pairs whose counterfactual order is uncertain have no margin and are drawn as a gray band.
Usage (repo root): python reports/followup/scripts/p1_order_margins.py run-002 full-gun ext-alpha03 ...
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path("reports/followup")
PAIRS = ["grad_cam|guided_backprop", "grad_cam|integrated_gradients", "grad_cam|saliency",
         "guided_backprop|integrated_gradients", "guided_backprop|saliency", "integrated_gradients|saliency"]
SHORT = {"grad_cam": "GC", "guided_backprop": "GB", "integrated_gradients": "IG", "saliency": "Sal"}


def summary(run: str) -> dict:
    ref = f"origin/run/{run}:out/{run}/analysis/summary.json"
    return json.loads(subprocess.run(["git", "show", ref], check=True, capture_output=True).stdout)


runs = sys.argv[1:]
rows = []
for run in runs:
    s = summary(run)
    om = s["order_margins"]
    for pair in PAIRS:
        row = {"run": run, "pair": pair, "certain": pair in s["certain_pairs"]}
        if row["certain"]:
            for cond in ("counterfactual", "actual-s1"):
                iv = om[cond][pair]
                row |= {f"{cond}_est": iv["estimate"], f"{cond}_lo95": iv["ci95"][0], f"{cond}_hi95": iv["ci95"][1]}
        rows.append(row)

(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(OUT / "tables/p1_order_margins.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)

fig, ax = plt.subplots(figsize=(11, 4.2))
width = 0.8 / len(runs)
colors = plt.get_cmap("tab10").colors
for j, run in enumerate(runs):
    for i, pair in enumerate(PAIRS):
        r = next(x for x in rows if x["run"] == run and x["pair"] == pair)
        x = i - 0.4 + width * (j + 0.5)
        if not r["certain"]:
            ax.axvspan(x - width / 2, x + width / 2, color="0.85", zorder=0)
            continue
        est, lo, hi = r["actual-s1_est"], r["actual-s1_lo95"], r["actual-s1_hi95"]
        ax.errorbar(x, est, yerr=[[est - lo], [hi - est]], fmt="o", color=colors[j], ms=4, capsize=2,
                    label=run if i == 0 or not any(lab == run for lab in ax.get_legend_handles_labels()[1]) else None)
        ax.plot(x, r["counterfactual_est"], marker="_", color=colors[j], ms=10, alpha=0.6)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(len(PAIRS)), [" – ".join(SHORT[m] for m in p.split("|")) for p in PAIRS])
ax.set_ylabel("order margin (기존 ROAD, 95% 구간)")
ax.set_title("6쌍의 order margin: 점 = 기존 ROAD(scale 1), 가로 막대 = counterfactual 차이, 회색 = 순서 불확실")
handles, labels = ax.get_legend_handles_labels()
seen = dict(zip(labels, handles))
ax.legend(seen.values(), seen.keys(), fontsize=8, ncol=len(runs), loc="upper center", bbox_to_anchor=(0.5, -0.12))
fig.tight_layout()
fig.savefig(OUT / "figures/p1_order_margins.png", dpi=150)
for r in rows:
    if r["certain"]:
        print(f"{r['run']:15s} {r['pair']:38s} cf {r['counterfactual_est']:+.3f} s1 {r['actual-s1_est']:+.3f} "
              f"[{r['actual-s1_lo95']:+.3f}, {r['actual-s1_hi95']:+.3f}]")
    else:
        print(f"{r['run']:15s} {r['pair']:38s} uncertain")
