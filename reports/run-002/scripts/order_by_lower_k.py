"""run-002 after Step 9: does the method order under the existing ROAD fill depend on where the averaged k range starts?

    python reports/run-002/scripts/order_by_lower_k.py
        -> reports/run-002/tables/order_by_lower_k.csv, order_by_lower_k_drop.csv,
           reports/run-002/figures/a7_order_by_lower_k.png (stdout: the tables)

Saved scores only; no model input. For every lower bound L of the k grid from 3 to 50 the ROAD score averages the
grid k in [L, 90]. The order margin, the pair signs (locked from the counterfactual summary range in pairs.json) and
the bootstrap are Step 8's (`roadleak.stats`). The windows were chosen after the verdict: exploratory. The windows
run in parallel over the CPUs the process may use (each window's draws are seeded alone, so the result does not
depend on the CPU count).
"""
import json
import multiprocessing as mp
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from roadleak import paths, stats
from roadleak.provenance.run import Run

REPO = Path(__file__).resolve().parents[3]
FIGURES = Path(__file__).resolve().parents[1] / "figures"
TABLES = Path(__file__).resolve().parents[1] / "tables"
RUN = REPO / "out/run-002"
reg = Run(REPO, "run-002").preregistered()
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
GRID = [int(k) for k in v1["ks"]]
SUMMARY = [int(k) for k in v2["summary_range_ks"]]
SEEDS = [int(s) for s in v1["noise_seeds_measure"]]
N_BOOT, BOOT_SEED, ALPHA = int(v1["bootstrap_draws"]), int(v1["bootstrap_seed"]), float(v1["interval_alpha_difference"])
METHODS = ["guided_backprop", "grad_cam", "integrated_gradients", "saliency"]
NAMES = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "IG",
         "saliency": "Saliency"}
MODELS = [f"main-{i:03d}" for i in range(12)]
FILLS = {"counterfactual": ("counterfactual", "counterfactual"), "actual-s1": ("actual", "actual-s1")}
UPPER = 90
LOWERS = [k for k in GRID if 3 <= k <= 50]
pd.set_option("display.width", 220)

frames = []
for model in MODELS:
    for method in METHODS:
        for seed in SEEDS:
            for kind, label in FILLS.values():
                frames.append(pd.read_parquet(RUN / paths.shard(kind, model, seed, method, label),
                                              columns=sorted(stats.SCORE_COLUMNS)))
scores = pd.concat(frames, ignore_index=True)
pairs = json.loads((RUN / "pairs.json").read_text())["pairs"]
certain = [(p["a"], p["b"]) for p in pairs if p["certain"]]
locked = {f"{p['a']}|{p['b']}": 1 if p["counterfactual_diff_ci95"][0] > 0 else -1 for p in pairs if p["certain"]}
signs = stats.counterfactual_direction(scores, pairs=certain, summary_ks=SUMMARY, locked=locked)
actual = scores[scores["imputation"] == "actual-s1"]


def window(lower):
    """Scores of both fills and the scale-1 order margins for the k grid in [lower, UPPER]."""
    ks = [k for k in GRID if lower <= k <= UPPER]
    out = {"lower": lower, "n_k": len(ks)}
    for fill in FILLS:
        by_photo = stats.road_score_by_photo(scores[scores["imputation"] == fill], summary_ks=ks, imputation=fill)
        for method in METHODS:
            out[f"{fill}:{method}"] = float(by_photo.loc[by_photo["ranking"] == method, "score"].mean())
    draws = {}
    for name, frame in stats.order_margin_by_pair(actual, pairs=certain, summary_ks=ks, signs=signs,
                                                  actual_label="actual-s1").items():
        values, models, pair_ids = stats.per_photo(frame, "margin")
        draws[name] = stats.bootstrap(values, n_boot=N_BOOT, seed=BOOT_SEED, clusters=models, pair_ids=pair_ids)
        out[f"margin:{name}"] = float(values.mean())
        out[f"lo:{name}"], out[f"hi:{name}"] = stats.interval(draws[name], ALPHA)
    out["reversed"] = ";".join(stats.reversed_pairs(draws, n_tests=len(pairs), alpha=ALPHA))
    return out


with mp.get_context("fork").Pool(min(len(LOWERS), len(os.sched_getaffinity(0)))) as pool:
    W = pd.DataFrame(pool.map(window, LOWERS))
print(f"windows [L, {UPPER}] for L = {LOWERS[0]}..{LOWERS[-1]}, {len(os.sched_getaffinity(0))} CPUs")

print(f"\n== ROAD score (accuracy) averaged over the grid k in [L, {UPPER}]")
print(W[["lower", "n_k", *[f"{f}:{m}" for f in FILLS for m in METHODS]]].round(3).to_string(index=False))
print("\n== order margin under the existing ROAD fill, 95% interval; negative = against the locked counterfactual order")
for name in signs:
    cols = W.apply(lambda r, n=name: f"{r[f'margin:{n}']:+.3f} [{r[f'lo:{n}']:+.3f}, {r[f'hi:{n}']:+.3f}]", axis=1)
    print(f"-- {name}")
    print(pd.DataFrame({"lower": W["lower"], "margin": cols}).to_string(index=False))
print("\n== reversed pairs (Holm over", len(pairs), "pairs, 95% upper end below zero)")
print(W[["lower", "reversed"]].to_string(index=False))

# Where each curve drops: the first grid k at which mean accuracy falls below 0.5, and the k by which half of the
# (model, photo) cells have the whole watermark erased (tables/full_erase_by_k.csv, maps only).
curve = (scores.assign(correct=scores["correct"].astype(float))
         .groupby(["imputation", "ranking", "k"], observed=True)["correct"].mean())
full = pd.read_csv(TABLES / "full_erase_by_k.csv", index_col=0)
drop = pd.DataFrame({
    "counterfactual_k_below_0.5": [int(curve.loc[("counterfactual", m)].lt(0.5).idxmax()) for m in METHODS],
    "existing_road_k_below_0.5": [int(curve.loc[("actual-s1", m)].lt(0.5).idxmax()) for m in METHODS],
    "k_half_cells_watermark_gone": [int(full.loc[m].astype(float).ge(0.5).idxmax()) for m in METHODS],
}, index=METHODS)
print("\n== where each curve drops (first grid k)")
print(drop.to_string())

W.to_csv(TABLES / "order_by_lower_k.csv", index=False)
drop.to_csv(TABLES / "order_by_lower_k_drop.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), layout="constrained")
for i, m in enumerate(METHODS):
    axes[0].plot(W["lower"], W[f"actual-s1:{m}"], marker=".", color=f"C{i}", label=NAMES[m])
    axes[0].plot(W["lower"], W[f"counterfactual:{m}"], ls=":", color=f"C{i}")
axes[0].set_xlabel(f"lower end L of the averaged k range [L, {UPPER}]")
axes[0].set_ylabel("ROAD score (accuracy)")
axes[0].set_title("solid: existing ROAD, dotted: counterfactual")
axes[0].legend(fontsize=8)
for j, name in enumerate(signs):
    a, b = name.split("|")
    axes[1].plot(W["lower"], W[f"margin:{name}"], marker=".", color=f"C{j}", label=f"{NAMES[a]} vs {NAMES[b]}")
    axes[1].fill_between(W["lower"], W[f"lo:{name}"], W[f"hi:{name}"], color=f"C{j}", alpha=0.2)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_xlabel(f"lower end L of the averaged k range [L, {UPPER}]")
axes[1].set_ylabel("order margin, existing ROAD (95% interval)")
axes[1].set_title("below 0: against the counterfactual order locked in pairs.json")
axes[1].legend(fontsize=7)
fig.suptitle(f"run-002: the existing ROAD order as the averaged k range [L, {UPPER}] starts later")
fig.savefig(FIGURES / "a7_order_by_lower_k.png", dpi=150)
print("\nwrote tables/order_by_lower_k.csv, tables/order_by_lower_k_drop.csv, figures/a7_order_by_lower_k.png")
