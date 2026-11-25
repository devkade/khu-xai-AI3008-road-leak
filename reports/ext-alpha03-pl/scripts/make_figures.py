"""Figures for an extension-run report, from out/<run>/ (summary, verdict, Step 7 shards, maps) and the test photos.

    python reports/<run>/scripts/make_figures.py <run> <CIFAR-10 data dir>   -> reports/<run>/figures/*.png

1_curves_by_fill   ROAD accuracy against k for each method, one line per fill (counterfactual, actual, placebo kinds)
2_scores           summary-range ROAD accuracy per method, counterfactual imputation vs actual imputation (scale 1)
3_responses        response per method and condition, 95% intervals, equivalence bound shaded
4_order_margins    order margin of each order-certain pair, 95% interval
5_example_fills    one cat photo: shortcut image, erased pixels, and the three fills, for Grad-CAM and IG at one k

The example fills are built after the delta-lock with the run's own Step 7 code and never reach a model.
"""

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

run, data_dir = sys.argv[1], sys.argv[2]
REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RUN = REPO / "out" / run
summary = json.loads((RUN / "analysis/summary.json").read_text())
verdict = json.loads((RUN / "analysis/verdict.json").read_text())
METHODS = ["guided_backprop", "grad_cam", "integrated_gradients", "saliency"]
LABEL = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "Integrated Gradients",
         "saliency": "Saliency"}
MCOL = {"guided_backprop": "C0", "grad_cam": "C1", "integrated_gradients": "C2", "saliency": "C3"}
FILL_STYLE = {"counterfactual": ("k", "-", "counterfactual (no leaked part)"),
              "actual-s0.5": ("salmon", "--", "actual, scale 0.5"),
              "actual-s1": ("C3", "-", "actual = existing ROAD (scale 1)"),
              "placebo": ("C0", "-", "placebo: black (verdict)"),
              "placebo-gray": ("0.55", ":", "placebo: gray"),
              "placebo-mean": ("C8", ":", "placebo: mean"),
              "placebo-green": ("C2", ":", "placebo: green")}
ks_range = verdict["verdict_inputs"]["summary_range_ks"]
scope = verdict["scope"]
title = f"{run} (α {scope['alpha']}, σ {scope['sigma']})"

# 1. curves by fill --------------------------------------------------------------------------------------------------
parts = []
for f in glob.glob(str(RUN / "scores/*/main-*/*.parquet")):
    name = Path(f).stem  # <seed>-<ranking>-<condition>
    seed, rest = name.split("-", 1)
    if seed == "1":  # the Step 5 selection seed; the measurement seeds are 2 and 3
        continue
    ranking = next((m for m in METHODS if rest.startswith(m + "-")), None)
    if ranking is None:
        continue
    cond = rest[len(ranking) + 1:]
    d = pd.read_parquet(f, columns=["k", "correct"])
    g = d.groupby("k")["correct"].agg(["sum", "count"]).reset_index()
    g["ranking"], g["cond"] = ranking, cond
    parts.append(g)
curves = pd.concat(parts).groupby(["ranking", "cond", "k"])[["sum", "count"]].sum().reset_index()
curves["accuracy"] = curves["sum"] / curves["count"]
curves.drop(columns=["sum"]).to_csv(OUT.parent / "tables" / "curves_by_fill.csv", index=False)
fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
for ax, m in zip(axes, METHODS, strict=True):
    ax.axvspan(min(ks_range), max(ks_range), color="gold", alpha=0.25, lw=0)
    for cond, (col, ls, lab) in FILL_STYLE.items():
        c = curves[(curves.ranking == m) & (curves.cond == cond)].sort_values("k")
        if len(c):
            ax.plot(c.k, c.accuracy, color=col, ls=ls, lw=1.8 if cond in ("counterfactual", "actual-s1") else 1.2,
                    label=lab)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 99], ["1", "3", "10", "30", "99"])
    ax.set_title(LABEL[m])
    ax.set_xlabel("k (% of pixels erased, most important first)")
axes[0].set_ylabel("ROAD accuracy (main models)\nlower = method looks more faithful")
axes[-1].legend(fontsize=7.5, loc="lower left")
fig.suptitle(f"{title}: ROAD accuracy by fill; yellow band = summary range k {min(ks_range)}–{max(ks_range)}")
fig.tight_layout()
fig.savefig(OUT / "1_curves_by_fill.png", dpi=130)
plt.close(fig)

# 2. scores: counterfactual vs actual -----------------------------------------------------------------------------
main = summary["by_role"]["main"]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for i, m in enumerate(METHODS):
    for cond, dx, mk in (("counterfactual", -0.12, "o"), ("actual-s1", 0.12, "s")):
        r = main[cond]["road_accuracy"][m]
        ax.errorbar(i + dx, r["estimate"], yerr=[[r["estimate"] - r["ci95"][0]], [r["ci95"][1] - r["estimate"]]],
                    fmt=mk, color="k" if cond == "counterfactual" else "C3", ms=7, capsize=3,
                    label=("counterfactual (no leaked part)" if cond == "counterfactual" else "existing ROAD (scale 1)")
                    if i == 0 else None)
        ax.text(i + dx + 0.05, r["estimate"], f"{r['estimate']:.3f}", fontsize=8, va="center")
    ax.annotate("", xy=(i + 0.12, main["actual-s1"]["road_accuracy"][m]["estimate"]),
                xytext=(i - 0.12, main["counterfactual"]["road_accuracy"][m]["estimate"]),
                arrowprops={"arrowstyle": "->", "color": "0.6"})
ax.set_xticks(range(4), [LABEL[m] for m in METHODS])
ax.set_ylabel("summary-range ROAD accuracy (95% CI)\nlower = looks more faithful")
order_cf = " < ".join(LABEL[m] for m in main["counterfactual"]["order"])
order_ac = " < ".join(LABEL[m] for m in main["actual-s1"]["order"])
ax.set_title(f"{title}\ncounterfactual order: {order_cf}\nexisting ROAD order: {order_ac}", fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "2_scores.png", dpi=130)
plt.close(fig)

# 3. responses ----------------------------------------------------------------------------------------------------
conds = [c for c in FILL_STYLE if c in main and c != "counterfactual"]
bound = verdict["locked_rules"]["equivalence_bound"]
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.axhspan(-bound, bound, color="0.85", lw=0, label=f"equivalence bound ±{bound}")
ax.axhline(0, color="k", lw=0.6)
w = 0.8 / len(conds)
for j, cond in enumerate(conds):
    col, _, lab = FILL_STYLE[cond]
    for i, m in enumerate(METHODS):
        r = main[cond]["response"][m]
        x = i - 0.4 + w / 2 + j * w
        ax.bar(x, r["estimate"], w * 0.9, color=col, alpha=0.85, label=lab if i == 0 else None)
        ax.errorbar(x, r["estimate"], yerr=[[r["estimate"] - r["ci95"][0]], [r["ci95"][1] - r["estimate"]]],
                    color="k", lw=0.8, capsize=2)
ax.set_xticks(range(4), [LABEL[m] for m in METHODS])
ax.set_ylabel("response = change in P(cat)\nvs counterfactual fill (95% CI)")
ax.set_title(f"{title}: response by fill (main models, summary range)")
ax.legend(fontsize=7.5, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "3_responses.png", dpi=130)
plt.close(fig)

# 4. order margins ------------------------------------------------------------------------------------------------
margins = verdict["verdict_inputs"]["order_margins"]
reversed_pairs = set(verdict["verdict_inputs"]["reversed_pairs"])
fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(margins) + 1.2))
for i, (pair, mm) in enumerate(margins.items()):
    a, b = pair.split("|")
    col = "C3" if pair in reversed_pairs else "k"
    ax.errorbar(mm["estimate"], i, xerr=[[mm["estimate"] - mm["ci95"][0]], [mm["ci95"][1] - mm["estimate"]]],
                fmt="o", color=col, capsize=3)
    ax.text(mm["ci95"][1] + 0.01, i, "reversed" if pair in reversed_pairs else "", color="C3", va="center", fontsize=8)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(margins)), [f"{LABEL[p.split('|')[0]]} – {LABEL[p.split('|')[1]]}" for p in margins])
ax.set_xlabel("order margin (95% CI)\n< 0: existing ROAD reverses the counterfactual order")
ax.set_title(f"{title}: order-certain pairs")
fig.tight_layout()
fig.savefig(OUT / "4_order_margins.png", dpi=130)
plt.close(fig)

# 5. example fills ------------------------------------------------------------------------------------------------
sys.path.insert(0, str(REPO))
import run_step7  # noqa: E402,F401  (loads the run's sealed Step 7 code)

from roadleak import paths  # noqa: E402
from roadleak.imputation import counterfactual_imputation  # noqa: E402
from roadleak.steps import step4_models  # noqa: E402
from roadleak.steps.step5_run import load_rankings  # noqa: E402
from roadleak.steps.step6_run import registered_run  # noqa: E402
from roadleak.types import draw_stored_noise, erased_region, load_image_pairs  # noqa: E402

imp = sys.modules["roadleak.steps.step7.imputations"]
reg = registered_run(REPO, run)
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
d = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
pairs = load_image_pairs(step4_models._load_splits(step4_models.RunArgs(str(REPO), run, "", data_dir, "cpu"), reg, v1)
                         ["test"].records(), reg.dataset_manifest(), d)
maps = {mp.name: mp for mp in load_rankings(reg, "main-000")}
black = imp.PlaceboImputation.__new__(imp.PlaceboImputation)
black.kind, black._tally = "black", None
K, PI = 10, 0
pair = pairs[PI]
show = lambda a: np.clip(np.transpose(a, (1, 2, 0)), 0, 1)  # noqa: E731
fig, axes = plt.subplots(2, 6, figsize=(13, 5.6))
for row, m in enumerate(("grad_cam", "integrated_gradients")):
    region = erased_region(maps[m].maps[PI], K, int(v1["tie_seed"]), pair.id)
    noise = draw_stored_noise(2, pair.id, K, pair.clean.shape[0], len(region.idx))
    z_cf = counterfactual_imputation(pair, region, noise, float(v1["sigma"]))
    z_ac = z_cf + imp._leak(pair, region, pair.shortcut - pair.clean)
    z_pl = black.apply(pair, region, z_cf)
    erased = pair.shortcut.copy()
    erased.reshape(3, -1)[:, region.idx] = 0.0
    panels = [(pair.clean, "clean photo"), (pair.shortcut, "shortcut image"), (erased, f"{LABEL[m]}: erased k={K}% (black)"),
              (z_cf, "counterfactual fill"), (z_ac, "existing ROAD fill (actual)"), (z_pl, "placebo fill (black)")]
    for ax, (img, lab) in zip(axes[row], panels, strict=True):
        ax.imshow(show(img), interpolation="nearest")
        ax.set_title(lab, fontsize=8)
        ax.axis("off")
fig.suptitle(f"{title}: test photo {pair.id}, model main-000, noise seed 2 (shortcut square is bottom-right 12×12)")
fig.tight_layout()
fig.savefig(OUT / "5_example_fills.png", dpi=150)
plt.close(fig)
print("figures written to", OUT)
