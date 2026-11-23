"""run-002 after Step 9: does the method order change when the ROAD score averages k outside the summary range?

    python reports/run-002/scripts/order_by_k.py   -> reports/run-002/tables/order_by_k*.csv,
                                                      reports/run-002/figures/a3_order_by_k.png (stdout: the tables)

Saved scores only (Step 5 and Step 7 scored every k of the grid); no model input. The ROAD score, the order margin,
the locked pair signs and the bootstrap are Step 8's (`roadleak.stats`), so the summary-range rows must equal
`out/run-002/analysis/verdict.json`, which this script checks before it prints anything else. The other k ranges
were chosen after the verdict: exploratory, not a verdict.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
SEEDS = [int(s) for s in v1["noise_seeds_measure"]]
METHODS = ["guided_backprop", "grad_cam", "integrated_gradients", "saliency"]
MODELS = [f"main-{i:03d}" for i in range(12)]
N_BOOT, BOOT_SEED, ALPHA = int(v1["bootstrap_draws"]), int(v1["bootstrap_seed"]), float(v1["interval_alpha_difference"])
FILLS = {"counterfactual": ("counterfactual", "counterfactual"), "actual-s1": ("actual", "actual-s1")}
# The ROAD paper's no-retraining CIFAR-10 grid: road_evaluation experiments/cifar10/noretrain_params.json
# ("percentages": 0.1-0.5, 0.7, 0.9), the same k as the paper's appendix figure 11.
PAPER = [10, 20, 30, 40, 50, 70, 90]
RANGES = {
    "summary range (k 3-18)": [int(k) for k in v2["summary_range_ks"]],
    "k 20-90": [k for k in GRID if 20 <= k <= 90],
    "paper grid (10-50, 70, 90)": PAPER,
    "all k (1-99)": GRID,
}
assert set(PAPER) <= set(GRID)
pd.set_option("display.width", 200)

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
signs = stats.counterfactual_direction(scores, pairs=certain, summary_ks=RANGES["summary range (k 3-18)"],
                                       locked=locked)


def measure(frame, column):
    values, models, pair_ids = stats.per_photo(frame, column)
    draws = stats.bootstrap(values, n_boot=N_BOOT, seed=BOOT_SEED, clusters=models, pair_ids=pair_ids)
    lo, hi = stats.interval(draws, ALPHA)
    return float(values.mean()), lo, hi, draws


score_rows, margin_rows, reversed_rows = [], [], []
for rname, ks in RANGES.items():
    for fill in FILLS:
        rows = scores[scores["imputation"] == fill]
        by_photo = stats.road_score_by_photo(rows, summary_ks=ks, imputation=fill)
        for method in METHODS:
            est, lo, hi, _ = measure(by_photo[by_photo["ranking"] == method], "score")
            score_rows.append({"range": rname, "fill": fill, "method": method, "score": est, "ci95_lo": lo,
                               "ci95_hi": hi})
        if fill == "counterfactual":
            continue
        by_pair = stats.order_margin_by_pair(rows, pairs=certain, summary_ks=ks, signs=signs, actual_label=fill)
        draws = {}
        for name, frame in by_pair.items():
            est, lo, hi, draws[name] = measure(frame, "margin")
            margin_rows.append({"range": rname, "pair": name, "margin": est, "ci95_lo": lo, "ci95_hi": hi,
                                "p": stats.sign_p_value(draws[name])})
        reversed_rows.append({"range": rname, "reversed": stats.reversed_pairs(
            draws, n_tests=len(pairs), alpha=ALPHA)})
S, M = pd.DataFrame(score_rows), pd.DataFrame(margin_rows)

# The summary range must reproduce Step 8's order margins exactly; otherwise nothing below is Step 8's measure.
verdict = json.loads((RUN / "analysis/verdict.json").read_text())["verdict_inputs"]["order_margins"]
for _, row in M[M["range"] == "summary range (k 3-18)"].iterrows():
    ref = verdict[row["pair"]]
    assert np.isclose(row["margin"], ref["estimate"], rtol=0, atol=1e-12), row["pair"]
    assert np.allclose([row["ci95_lo"], row["ci95_hi"]], ref["ci95"], rtol=0, atol=1e-12), row["pair"]
print("summary range: estimates and 95% intervals equal out/run-002/analysis/verdict.json")

print("\n== ROAD score (accuracy), main models, noise seeds", SEEDS, "- 95% interval in brackets")
table = S.assign(cell=S.apply(lambda r: f"{r.score:.3f} [{r.ci95_lo:.3f}, {r.ci95_hi:.3f}]", axis=1))
print(table.pivot_table(index=["range", "fill"], columns="method", values="cell", aggfunc="first", sort=False)
      [METHODS].to_string())
print("\n== order margin under the existing ROAD fill (actual-s1); sign locked from the counterfactual summary range")
print(M.assign(margin=M.margin.round(4), ci95_lo=M.ci95_lo.round(4), ci95_hi=M.ci95_hi.round(4), p=M.p.round(4))
      .to_string(index=False))
print("\n== reversed pairs (Holm over", len(pairs), "pairs, 95% upper end below zero)")
for row in reversed_rows:
    print(f"  {row['range']:28s} {row['reversed'] or 'none'}")

curve = (scores[scores["ranking"].isin(METHODS)].assign(correct=lambda d: d["correct"].astype(float))
         .groupby(["imputation", "ranking", "k"], observed=True)["correct"].mean().unstack("k"))
print("\n== mean accuracy by k (main models, both noise seeds)")
print(curve.round(3).to_string())

S.to_csv(TABLES / "order_by_k_scores.csv", index=False)
M.to_csv(TABLES / "order_by_k_margins.csv", index=False)
curve.to_csv(TABLES / "order_by_k_curve.csv")

NAMES = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "IG",
         "saliency": "Saliency"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, fill, title in zip(axes, FILLS, ["counterfactual imputation", "existing ROAD (actual imputation, scale 1)"],
                           strict=True):
    for i, method in enumerate(METHODS):
        y = curve.loc[(fill, method)]
        ax.plot(y.index, y.to_numpy(), marker=".", color=f"C{i}", label=NAMES[method])
    s = RANGES["summary range (k 3-18)"]
    ax.axvspan(min(s), max(s), color="gold", alpha=0.25, label="summary range")
    ax.axvspan(20, 90, color="grey", alpha=0.12, label="k 20-90")
    ax.set_title(title)
    ax.set_xlabel("k (% of pixels erased, most relevant first)")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 5, 10, 18, 20, 30, 50, 90])
    ax.set_xticklabels(["1", "3", "5", "10", "18", "", "30", "50", "90"])
axes[0].set_ylabel("accuracy (main models)")
axes[1].legend(loc="lower left", fontsize=8)
fig.suptitle("run-002: ROAD accuracy by k - the order outside the summary range")
fig.tight_layout()
fig.savefig(FIGURES / "a3_order_by_k.png", dpi=150)
print("\nwrote tables/order_by_k_scores.csv, tables/order_by_k_margins.csv, tables/order_by_k_curve.csv,"
      " figures/a3_order_by_k.png")
