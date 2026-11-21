"""full-gun figures from Step 0-6 outputs: gate, counterfactual scores and maps; no actual imputation.

    python reports/full-gun/scripts/make_figures.py <CIFAR-10 data dir>   -> reports/full-gun/figures/1_*.png .. 6_*.png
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
import yaml

from roadleak import paths
from roadleak.imputation import counterfactual_imputation
from roadleak.provenance.run import Run
from roadleak.stats import bootstrap
from roadleak.steps.step4_models import RunArgs, _load_splits, _shortcut
from roadleak.types import draw_stored_noise, erased_region, load_image_pairs

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RUN = REPO / "out/full-gun"
cfg = yaml.safe_load((REPO / "configs/prereg.yaml").read_text())
SUMMARY = cfg["summary_range_ks"]["value"]
METHODS = ["guided_backprop", "grad_cam", "integrated_gradients", "saliency", "random"]
COLORS = {"guided_backprop": "C0", "grad_cam": "C1", "integrated_gradients": "C2", "saliency": "C3",
          "random": "0.5", "shortcut_first": "k"}
LABEL = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "Integrated Gradients",
         "saliency": "Saliency", "random": "random", "shortcut_first": "shortcut-first (reference)"}

# 1. gate --------------------------------------------------------------------------------------------------------
gate = pd.DataFrame(json.loads((RUN / "models/gate.json").read_text()))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, role, thr, title, ylab in [
    (axes[0], "main", (">=", 0.8), "main models (seed 0-11)",
     "share of 500 validation cats whose\nprediction changes without the watermark"),
    (axes[1], "negative_control", ("<=", 0.05), "negative control models (seed 100-103)",
     "share of 4500 non-cat validation photos\nthe watermark turns into 'cat'"),
]:
    g = gate[gate.role == role]
    ax.bar(range(len(g)), g.gate, color="C0" if role == "main" else "C2")
    ax.axhline(thr[1], color="r", ls="--", label=f"pass {thr[0]} {thr[1]}")
    ax.set_xticks(range(len(g)), [i.split("-")[-1] for i in g.id])
    ax.set_ylim(0, 1.05 if role == "main" else 0.1)
    for i, v in enumerate(g.gate):
        ax.text(i, v + (0.01 if role == "main" else 0.002), f"{v:.3f}", ha="center", fontsize=7)
    ax.set_title(title); ax.set_ylabel(ylab); ax.set_xlabel("seed"); ax.legend(loc="lower right" if role == "main" else "upper right")
fig.suptitle("Step 4 gate (full-gun): 12/12 main and 4/4 negative control pass")
fig.tight_layout(); fig.savefig(OUT / "1_gate.png", dpi=130); plt.close(fig)

# 2-4. counterfactual scores --------------------------------------------------------------------------------------
files = [f for f in glob.glob(str(RUN / "scores/counterfactual/main-*/*.parquet")) if Path(f).name[0] in "23"]
df = pd.concat([pd.read_parquet(f, columns=["model_id", "pair_id", "ranking", "k", "p_correct", "correct"]) for f in files])
df["correct"] = df["correct"].astype(float)

# 2. ROAD curve
curve = df.groupby(["ranking", "k"])[["correct", "p_correct"]].mean().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, col, title in [(axes[0], "correct", "accuracy (what the ROAD score averages)"),
                       (axes[1], "p_correct", "probability of 'cat'")]:
    ax.axvspan(min(SUMMARY) - 0.5, max(SUMMARY) + 0.5, color="y", alpha=0.2, label=f"summary range k {min(SUMMARY)}-{max(SUMMARY)}")
    for m in [*METHODS, "shortcut_first"]:
        c = curve[curve.ranking == m]
        ax.plot(c.k, c[col], marker=".", ms=3, color=COLORS[m], ls=":" if m == "shortcut_first" else "-", label=LABEL[m])
    ax.set_xscale("symlog", linthresh=30); ax.set_xticks([1, 5, 10, 20, 30, 50, 99], ["1", "5", "10", "20", "30", "50", "99"])
    ax.set_xlabel("k (% of 1024 pixels erased, then filled with counterfactual imputation)"); ax.set_title(title)
axes[0].set_ylabel("mean over 12 models x 1000 test cats x noise seed 2,3"); axes[0].legend(fontsize=7)
fig.suptitle("Counterfactual ROAD curves (full-gun Step 5): erasing the pixels a method ranks first")
fig.tight_layout(); fig.savefig(OUT / "3_road_curves.png", dpi=130); plt.close(fig)

# 3. per-model ROAD score
s = df[df.k.isin(SUMMARY)].groupby(["model_id", "pair_id", "ranking"])["correct"].mean()
per_model = s.groupby(["ranking", "model_id"]).mean().unstack(0)
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, m in enumerate(METHODS):
    v = per_model[m]
    ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, color=COLORS[m], s=18, alpha=0.8)
    ax.hlines(v.mean(), i - 0.3, i + 0.3, color="k"); ax.text(i + 0.33, v.mean(), f"{v.mean():.3f}", va="center", fontsize=8)
for mid in ("main-001", "main-005"):
    ax.plot([1, 2], [per_model.loc[mid, "grad_cam"], per_model.loc[mid, "integrated_gradients"]], color="r", lw=0.8, alpha=0.6)
ax.set_xticks(range(len(METHODS)), [LABEL[m] for m in METHODS], fontsize=8)
ax.set_ylabel("ROAD score (accuracy in summary range)\nlower = more faithful")
ax.set_title("ROAD score per model: dots = 12 seeds, bar = mean\nred lines: the two seeds where Grad-CAM > IG")
fig.tight_layout(); fig.savefig(OUT / "4_scores_per_model.png", dpi=130); plt.close(fig)

# 4. pair intervals + bootstrap example
pairs = json.loads((RUN / "pairs.json").read_text())["pairs"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
ax = axes[0]
wide = s.unstack("ranking")
for i, p in enumerate(pairs):
    a, b = p["a"], p["b"]
    d = (wide[a] - wide[b]).groupby("model_id").mean()
    lo, hi = p["counterfactual_diff_ci95"]
    ax.plot([lo, hi], [i, i], color="k", lw=3)
    ax.scatter(d, np.full(len(d), i) + np.linspace(-0.2, 0.2, len(d)), s=10, color="C0", alpha=0.7)
    ax.text(hi + 0.02, i, f"[{lo:.3f}, {hi:.3f}]", va="center", fontsize=8)
ax.axvline(0, color="r", ls="--")
ax.set_yticks(range(len(pairs)), [f"{LABEL[p['a']]} - {LABEL[p['b']]}" for p in pairs], fontsize=8)
ax.set_xlabel("ROAD score difference (a - b)"); ax.set_xlim(-0.95, 0.6)
ax.set_title("95% interval (black, crossed bootstrap) and per-seed mean (dots)\nall 6 intervals exclude 0 -> 6 order-certain pairs")
ax = axes[1]
d = wide["grad_cam"] - wide["integrated_gradients"]
mids, pids = d.index.get_level_values(0).to_numpy(), d.index.get_level_values(1).to_numpy()
for name, kw, c in [("12,000 values as independent", {}, "0.6"),
                    ("models and photos resampled (used)", {"clusters": mids, "pair_ids": pids}, "C1")]:
    draws = bootstrap(d.to_numpy(), n_boot=5000, seed=0, **kw)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    ax.hist(draws, bins=80, color=c, alpha=0.7, density=True, label=f"{name}\n95% [{lo:.3f}, {hi:.3f}]")
ax.axvline(0, color="r", ls="--"); ax.legend(fontsize=7)
ax.set_xlabel("mean Grad-CAM - IG over one bootstrap draw"); ax.set_title("5000 bootstrap means, Grad-CAM - IG")
fig.tight_layout(); fig.savefig(OUT / "5_pairs_bootstrap.png", dpi=130); plt.close(fig)

# 5. coverage vs ROAD score
cov = pd.DataFrame({mid: json.loads((RUN / f"maps/{mid}.json").read_text())["coverage"] for mid in per_model.index}).T
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for m in METHODS:
    ax.scatter(cov[m], per_model[m], color=COLORS[m], label=LABEL[m], s=22)
ax.set_xlabel("coverage: share of the 144 watermark pixels erased\n(mean over summary range k 3-17 and photos, per seed)")
ax.set_ylabel("ROAD score (lower = more faithful)"); ax.legend(fontsize=8)
ax.set_title("Methods that erase the watermark earlier score lower")
fig.tight_layout(); fig.savefig(OUT / "6_coverage_vs_score.png", dpi=130); plt.close(fig)

# 6. one photo: erase and fill with counterfactual imputation
reg = Run(REPO, "full-gun").preregistered()
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
splits = _load_splits(RunArgs(str(REPO), "full-gun", "", sys.argv[1], "cpu"), reg, v1)
desc = _shortcut(v1, size=int(v2["watermark_size"]), alpha=float(v2["alpha"]))
test = splits["test"]
pair_list = load_image_pairs(test.records(), reg.dataset_manifest(), desc)
maps = np.load(RUN / "maps/main-000.npz")
meta = json.loads(str(maps["metadata"]))
ids = meta["inputs"]["photo_ids"]
row = 0
pair = next(p for p in pair_list if p.id == ids[row])
probe = df[(df.model_id == "main-000") & (df.pair_id == pair.id)]
print("pixel range", float(pair_list[0].clean.min()), float(pair_list[0].clean.max()))
show = lambda x: np.clip(np.transpose(x, (1, 2, 0)), 0, 1)
ks_show = [5, 10, 18]
fig, axes = plt.subplots(len(["guided_backprop", "grad_cam", "saliency"]), 2 + len(ks_show) * 2, figsize=(16, 6.3))
for r, m in enumerate(["guided_backprop", "grad_cam", "saliency"]):
    attr = maps[m][row]
    axes[r, 0].imshow(show(pair.shortcut)); axes[r, 0].set_title("shortcut image" if r == 0 else "", fontsize=8)
    axes[r, 1].imshow(attr.reshape(32, 32), cmap="magma"); axes[r, 1].set_title(f"{LABEL[m]} map", fontsize=8)
    for j, k in enumerate(ks_show):
        region = erased_region(attr, k, int(v1["tie_seed"]), pair.id)
        noise = draw_stored_noise(2, pair.id, k, 3, region.idx.size)
        z = counterfactual_imputation(pair, region, noise, float(v1["sigma"]))
        masked = pair.shortcut.copy().reshape(3, -1); masked[:, region.idx] = [[0], [1], [1]]  # cyan = erased
        axes[r, 2 + 2 * j].imshow(show(masked.reshape(3, 32, 32)))
        p = probe[(probe.ranking == m) & (probe.k == k)]["p_correct"].mean()
        axes[r, 2 + 2 * j].set_title(f"k={k}%: erased (cyan)", fontsize=8)
        axes[r, 3 + 2 * j].imshow(show(z)); axes[r, 3 + 2 * j].set_title(f"counterfactual fill\nP(cat)={p:.2f}", fontsize=8)
for a in axes.ravel():
    a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"main-000, test photo {pair.id}: erase the top k% pixels, refill them from the clean image's neighbours "
             "(P(cat) = mean over noise seed 2,3)")
fig.tight_layout(); fig.savefig(OUT / "2_example_photo.png", dpi=130); plt.close(fig)
print("written", sorted(p.name for p in OUT.glob("*.png")))
