"""Cross-run figure: counterfactual vs existing-ROAD accuracy per method in full-gun and the three extension runs.

    python reports/ext-pixellens2/scripts/cross_run.py   -> reports/ext-pixellens2/figures/0_cross_run.png, tables/cross_run.csv

Reads each run's committed out/<run>/analysis/{summary,verdict}.json from its run/<run> branch with `git show`, so the
repository needs those four branches (origin/run/<run> or a local run/<run>).
"""

import csv
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
RUNS = [("full-gun", "solid magenta, α 0.5"), ("ext-alpha03", "solid magenta, α 0.3"), ("ext-checker2", "checker, α 0.5"),
        ("ext-pixellens2", "Pixel Lens, α 1.0")]
METHODS = ["guided_backprop", "grad_cam", "integrated_gradients", "saliency"]
LABEL = {"guided_backprop": "GB", "grad_cam": "Grad-CAM", "integrated_gradients": "IG", "saliency": "Saliency"}
MCOL = {"guided_backprop": "C0", "grad_cam": "C1", "integrated_gradients": "C2", "saliency": "C3"}


def show(run: str, rel: str) -> dict:
    for ref in (f"run/{run}", f"origin/run/{run}"):
        res = subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:out/{run}/{rel}"], capture_output=True, text=True)
        if res.returncode == 0:
            return json.loads(res.stdout)
    raise SystemExit(f"cannot read out/{run}/{rel} from run/{run} or origin/run/{run}")


rows = []
fig, axes = plt.subplots(1, len(RUNS), figsize=(4.7 * len(RUNS), 4.8), sharey=True)
for ax, (run, desc) in zip(axes, RUNS, strict=True):
    s, v = show(run, "analysis/summary.json"), show(run, "analysis/verdict.json")
    main = s["by_role"]["main"]
    for m in METHODS:
        cf = main["counterfactual"]["road_accuracy"][m]["estimate"]
        ac = main["actual-s1"]["road_accuracy"][m]["estimate"]
        resp = main["actual-s1"]["response"][m]["estimate"]
        rows.append({"run": run, "method": m, "counterfactual": cf, "existing_road": ac, "response": resp})
        ax.plot([0, 1], [cf, ac], "-o", color=MCOL[m], lw=2, label=LABEL[m])
        ax.text(-0.04, cf, f"{cf:.2f}", ha="right", va="center", fontsize=8, color=MCOL[m])
        ax.text(1.04, ac, f"{ac:.2f}", ha="left", va="center", fontsize=8, color=MCOL[m])
    rev = v["verdict_inputs"]["reversed_pairs"]
    rev_txt = ", ".join(" – ".join(LABEL[x] for x in p.split("|")) for p in rev) or "none"
    ax.set_title(f"{run} ({desc})\nverdict row {v['row']}; reversed: {rev_txt}", fontsize=9)
    ax.set_xticks([0, 1], ["counterfactual\n(no leaked part)", "existing ROAD\n(scale 1)"])
    ax.set_xlim(-0.35, 1.35)
axes[0].set_ylabel("summary-range ROAD accuracy (main models)\nlower = method looks more faithful")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.suptitle("Where the existing ROAD moves each method: up into the ceiling (solid α 0.5), up (solid α 0.3, Pixel Lens), down (checker)")
fig.tight_layout(rect=(0, 0.06, 1, 1))
(HERE / "figures").mkdir(parents=True, exist_ok=True)
(HERE / "tables").mkdir(parents=True, exist_ok=True)
fig.savefig(HERE / "figures/0_cross_run.png", dpi=130)
with open(HERE / "tables/cross_run.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
