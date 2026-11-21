"""full-gun analysis after Step 9 (all scores unblinded): fills paired per cell, watermark coverage, per-model scores.

    python reports/full-gun/scripts/analyze.py   -> reports/full-gun/figures/a*.png, reports/full-gun/tables/*.csv
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from roadleak import paths
from roadleak.provenance.run import Run
from roadleak.steps.step4_models import _shortcut
from roadleak.types import erased_count, erased_region, shortcut_slices

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "figures"
DATA = Path(__file__).resolve().parents[1] / "tables"
OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
RUN = REPO / "out/full-gun"
reg = Run(REPO, "full-gun").preregistered()
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
SUMMARY = list(v2["summary_range_ks"])
TIE = int(v1["tie_seed"])
desc = _shortcut(v1, size=int(v2["watermark_size"]), alpha=float(v2["alpha"]))
patch = np.zeros((32, 32), bool)
patch[shortcut_slices(desc, 32, 32)] = True
patch = patch.ravel()
NPATCH = int(patch.sum())
LABELS = {"cf": "counterfactual", "h": "actual-s0.5", "s1": "actual-s1", "pl": "placebo"}
METHODS = ["guided_backprop", "grad_cam", "integrated_gradients", "saliency"]
COLORS = {"cf": "k", "h": "C1", "s1": "C3", "pl": "C2"}
pd.set_option("display.width", 200)

# --- paired cells: counterfactual and the three leaked fills share row order, checked here ----------------------------
parts = []
for f in sorted((RUN / "scores/actual").glob("*/*-actual-s1.parquet")):
    model, stem = f.parent.name, f.name[: -len("-actual-s1.parquet")]
    seed, ranking = stem.split("-", 1)
    files = {"cf": RUN / f"scores/counterfactual/{model}/{stem}-counterfactual.parquet",
             "h": f.parent / f"{stem}-actual-s0.5.parquet", "s1": f, "pl": f.parent / f"{stem}-placebo.parquet"}
    tabs = {n: pd.read_parquet(p, columns=["k", "pair_id", "p_correct", "correct"]) for n, p in files.items()}
    base = tabs["cf"]
    for n, t in tabs.items():
        assert t["k"].equals(base["k"]) and t["pair_id"].equals(base["pair_id"]), (f, n)
    d = pd.DataFrame({"model_id": model, "seed": int(seed), "ranking": ranking,
                      "k": base["k"].to_numpy(), "pair_id": base["pair_id"].to_numpy()})
    for n, t in tabs.items():
        d["p_" + n] = t["p_correct"].to_numpy()
        d["c_" + n] = t["correct"].to_numpy().astype(np.float32)
    parts.append(d)
D = pd.concat(parts, ignore_index=True)
D["role"] = np.where(D.model_id.str.startswith("main"), "main", "negative_control")
print("paired rows", len(D), "cells", len(parts))

# --- coverage of the watermark per (model, ranking, photo, k), from the saved maps ------------------------------------
ks = sorted(D.k.unique())
nk = np.array([erased_count(int(k), 1024) for k in ks])
first = np.load(RUN / "maps/main-000.npz")
ids = json.loads(str(first["metadata"]))["inputs"]["photo_ids"]
ties = np.stack([np.random.default_rng([TIE, int(i)]).random(1024) for i in ids])
cov_parts = []
for model in sorted(D.model_id.unique()):
    z = np.load(RUN / f"maps/{model}.npz")
    assert json.loads(str(z["metadata"]))["inputs"]["photo_ids"] == ids
    for name in sorted(D.loc[D.model_id == model, "ranking"].unique()):
        maps = np.asarray(z[name], dtype=np.float64)
        if maps.ndim == 1:
            maps = np.repeat(maps[None], len(ids), axis=0)
        cov = np.empty((len(ids), len(ks)))
        for r in range(len(ids)):
            order = np.lexsort((ties[r], -maps[r]))
            cov[r] = np.cumsum(patch[order])[nk - 1] / NPATCH
        if model == "main-000":  # the fast prefix agrees with the scoring loop's erased_region
            for r, j in [(0, 4), (7, 10), (500, 15), (999, 30)]:
                idx = erased_region(maps[r], ks[j], TIE, ids[r]).idx
                assert patch[idx].sum() / NPATCH == cov[r, j]
        cov_parts.append(pd.DataFrame({"model_id": model, "ranking": name, "pair_id": np.repeat(ids, len(ks)),
                                       "k": np.tile(ks, len(ids)), "coverage": cov.ravel()}))
C = pd.concat(cov_parts, ignore_index=True)
D = D.merge(C, on=["model_id", "ranking", "pair_id", "k"], how="left", validate="many_to_one")
assert D.coverage.notna().all()
S = D[D.k.isin(SUMMARY)]

# --- 1. ROAD accuracy curves per ranking and fill --------------------------------------------------------------------
curve = D.groupby(["role", "ranking", "k"])[[f"c_{n}" for n in LABELS]].mean().reset_index()
panels = [("main", m) for m in [*METHODS, "shortcut_first", "random"]] + [("negative_control", "shortcut_first"),
                                                                          ("negative_control", "random")]
fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True)
for ax, (role, name) in zip(axes.ravel(), panels, strict=True):
    c = curve[(curve.role == role) & (curve.ranking == name)]
    ax.axvspan(min(SUMMARY) - 0.5, max(SUMMARY) + 0.5, color="y", alpha=0.2)
    for n, lab in LABELS.items():
        ax.plot(c.k, c[f"c_{n}"], marker=".", ms=3, color=COLORS[n], label=lab)
    ax.set_xscale("symlog", linthresh=30)
    ax.set_xticks([1, 5, 10, 20, 30, 50, 99], ["1", "5", "10", "20", "30", "50", "99"])
    ax.set_title(f"{'NC ' if role != 'main' else ''}{name}")
axes[0, 0].legend(fontsize=8)
axes[0, 0].set_ylabel("accuracy (main: 12 models; NC: 4)")
axes[1, 0].set_ylabel("accuracy")
fig.suptitle("full-gun: accuracy vs k under each fill (yellow = summary range k 3-17)")
fig.tight_layout()
fig.savefig(OUT / "a1_curves_by_fill.png", dpi=120)
plt.close(fig)

# --- 2. headroom: how much of the lost accuracy the leak restores ---------------------------------------------------
m = S[S.role == "main"]
rows = []
for name, g in m.groupby("ranking"):
    cf, h, s1, pl = (g[f"c_{n}"].mean() for n in LABELS)
    rows.append({"ranking": name, "acc_cf": cf, "acc_s0.5": h, "acc_s1": s1, "acc_placebo": pl,
                 "restored_s0.5": (h - cf) / (1 - cf), "restored_s1": (s1 - cf) / (1 - cf),
                 "coverage_mean": g.coverage.mean(), "cells_cov0": (g.coverage == 0).mean(),
                 "cells_partial": ((g.coverage > 0) & (g.coverage < 1)).mean(), "cells_cov1": (g.coverage == 1).mean()})
H = pd.DataFrame(rows).set_index("ranking").loc[[*METHODS, "shortcut_first", "random"]]
print("\n== summary range, main models: accuracy, share of lost accuracy restored, coverage of the 144 pixels")
print(H.round(3).to_string())
H.to_csv(DATA / "headroom.csv")

# --- 3. response by coverage (summary range) ------------------------------------------------------------------------
bins = [-0.001, 0.0, 0.25, 0.5, 0.75, 0.9999, 1.0]
names = ["0", "(0,.25]", "(.25,.5]", "(.5,.75]", "(.75,1)", "1"]
S = S.assign(cbin=pd.cut(S.coverage, bins, labels=names))
for n in ("h", "s1", "pl"):
    S[f"r_{n}"] = S[f"p_{n}"] - S["p_cf"]
B = S[S.role == "main"].groupby(["ranking", "cbin"], observed=True).agg(
    cells=("p_cf", "size"), p_cf=("p_cf", "mean"), p_s1=("p_s1", "mean"),
    r_h=("r_h", "mean"), r_s1=("r_s1", "mean"), r_pl=("r_pl", "mean"))
print("\n== summary range, main models: probability response by watermark coverage")
print(B.round(3).to_string())
B.to_csv(DATA / "response_by_coverage.csv")
BN = S[S.role == "negative_control"].groupby(["ranking", "cbin"], observed=True).agg(
    cells=("p_cf", "size"), p_cf=("p_cf", "mean"), r_h=("r_h", "mean"), r_s1=("r_s1", "mean"), r_pl=("r_pl", "mean"))
print("\n== summary range, negative control models: probability response by coverage")
print(BN.round(3).to_string())

fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
for ax, n, title in [(axes[0], "h", "scale 0.5"), (axes[1], "s1", "scale 1 (current ROAD)"), (axes[2], "pl", "placebo")]:
    for name in [*METHODS, "shortcut_first"]:
        b = B.loc[name]
        ax.plot(range(len(b)), b[f"r_{n}"], marker="o", label=name)
        ax.set_xticks(range(len(b)), b.index, fontsize=8)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_title(f"response, {title}")
    ax.set_xlabel("share of the 144 watermark pixels erased")
axes[0].set_ylabel("P(cat) fill - P(cat) counterfactual")
axes[0].legend(fontsize=7)
allm = S[S.role == "main"].groupby("cbin", observed=True)[["p_cf", "p_h", "p_s1", "p_pl"]].mean()
for n, lab in LABELS.items():
    axes[3].plot(range(len(allm)), allm[f"p_{n}"], marker="o", color=COLORS[n], label=lab)
axes[3].set_xticks(range(len(allm)), allm.index, fontsize=8)
axes[3].set_title("P(cat) by coverage, all methods")
axes[3].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "a2_response_by_coverage.png", dpi=120)
plt.close(fig)

# --- 4. per-model ROAD scores and the Grad-CAM / IG pair ------------------------------------------------------------
P = (S[S.role == "main"].groupby(["model_id", "ranking"])[[f"c_{n}" for n in LABELS]].mean()
     .unstack("ranking"))
gc_ig = pd.DataFrame({lab: P[f"c_{n}"]["grad_cam"] - P[f"c_{n}"]["integrated_gradients"] for n, lab in LABELS.items()})
print("\n== per model ROAD score difference Grad-CAM - IG (negative = Grad-CAM more faithful)")
print(gc_ig.round(4).to_string())
print("models with Grad-CAM >= IG:", {lab: int((gc_ig[lab] >= 0).sum()) for lab in gc_ig})
s1 = P["c_s1"][METHODS]
print("\n== per model ROAD score at scale 1")
print(s1.round(4).to_string())
ties = (s1[["grad_cam", "integrated_gradients", "saliency"]] >= 0.99).all(axis=1).sum()
print("models where Grad-CAM, IG and Saliency all score >= 0.99 at scale 1:", int(ties))

# --- 5. accuracy-level reasons at scale 1: which cells still fail -----------------------------------------------------
fail = S[(S.role == "main") & (S.c_s1 == 0)]
print("\n== scale 1, main, summary range: wrong cells by method and coverage bin")
print(fail.groupby(["ranking", "cbin"], observed=True).size().unstack(fill_value=0).to_string())
print("done")
