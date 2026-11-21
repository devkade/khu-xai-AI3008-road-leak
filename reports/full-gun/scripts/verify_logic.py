"""Check the full-gun explanations against the data. No new model input: saved scores, saved maps, NLI on delta only.

    python reports/full-gun/scripts/verify_logic.py <CIFAR-10 dir> [n photos, default 200]
        -> reports/full-gun/tables/verify_*.csv (stdout: the same tables)

A    response and probability headroom on the cells Step 8 uses (exposure k inside the summary range)
B    per (model, ranking, photo, k): coverage; restored = share of the erased watermark signal the leaked part puts
     back (projection on delta); adjacent = share of erased watermark pixels with a kept watermark pixel among their
     8 neighbours; wm_neighbour_share = share of the kept 8-neighbours of erased watermark pixels that are watermark
     pixels (pixels outside the image are not neighbours, as in the NLI)
C    P(cat) against the watermark amount in the patch: kept share, plus the restored share under the current ROAD fill
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from quantus.functions.perturb_func import noisy_linear_imputation

from roadleak import paths
from roadleak.provenance.run import Run
from roadleak.steps.step4_models import RunArgs, _load_splits, _shortcut
from roadleak.types import erased_region, load_image_pairs, shortcut_slices

REPO = Path(__file__).resolve().parents[3]
TABLES = Path(__file__).resolve().parents[1] / "tables"
DATA = sys.argv[1]
NPHOTO = int(sys.argv[2]) if len(sys.argv) > 2 else 200
RUN = REPO / "out/full-gun"
reg = Run(REPO, "full-gun").preregistered()
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
SUMMARY = list(v2["summary_range_ks"])
TIE = int(v1["tie_seed"])
METHODS = ["guided_backprop", "grad_cam", "integrated_gradients", "saliency"]
MODELS = [f"main-{i:03d}" for i in range(12)]
pd.set_option("display.width", 220)


def shard(kind, model, seed, ranking, label):
    return pd.read_parquet(RUN / paths.shard(kind, model, seed, ranking, label),
                           columns=["k", "pair_id", "p_correct", "correct"])


# --- A. response vs headroom on the same cells Step 8 uses (exposure k inside the summary range) ---------------------
rows = []
for model in MODELS:
    exposure = json.loads((RUN / f"maps/{model}.json").read_text())["exposure_ks"]
    for name in METHODS:
        ks = sorted(set(exposure[name]) & set(SUMMARY))
        for seed in (2, 3):
            cf = shard("counterfactual", model, seed, name, "counterfactual")
            s1 = shard("actual", model, seed, name, "actual-s1")
            keep = cf.k.isin(ks)
            rows.append({"ranking": name, "model": model, "seed": seed, "n": int(keep.sum()),
                         "p_cf_sum": cf.p_correct[keep].sum(), "p_s1_sum": s1.p_correct[keep].sum(),
                         "c_cf_sum": cf.correct[keep].sum()})
A = pd.DataFrame(rows).groupby("ranking")[["n", "p_cf_sum", "p_s1_sum", "c_cf_sum"]].sum()
A = pd.DataFrame({"cells": A.n, "p_cf": A.p_cf_sum / A.n, "p_s1": A.p_s1_sum / A.n,
                  "response": (A.p_s1_sum - A.p_cf_sum) / A.n, "prob_headroom": 1 - A.p_cf_sum / A.n,
                  "acc_headroom": 1 - A.c_cf_sum / A.n})
A["restored_prob"] = A.response / A.prob_headroom
print("== A. exposure k in summary range, main, seeds 2-3 (Step 8's cells): probability response vs headroom")
print(A.loc[METHODS].round(4).to_string())

# --- B. where the leaked part goes: model-free measures on a photo sample ------------------------------------------
splits = _load_splits(RunArgs(str(REPO), "full-gun", "", DATA, "cpu"), reg, v1)
desc = _shortcut(v1, size=int(v2["watermark_size"]), alpha=float(v2["alpha"]))
pairs = {p.id: p for p in load_image_pairs(splits["test"].records(), reg.dataset_manifest(), desc)}
patch2d = np.zeros((32, 32), bool)
patch2d[shortcut_slices(desc, 32, 32)] = True
patch = patch2d.ravel()
neigh = np.zeros((1024, 1024), bool)  # 8-neighbourhood
for r in range(32):
    for c in range(32):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr or dc) and 0 <= r + dr < 32 and 0 <= c + dc < 32:
                    neigh[r * 32 + c, (r + dr) * 32 + c + dc] = True

ids = json.loads(str(np.load(RUN / "maps/main-000.npz")["metadata"]))["inputs"]["photo_ids"][:NPHOTO]
cache = {}
cells = []
for model in MODELS:
    z = np.load(RUN / f"maps/{model}.npz")
    for name in [*METHODS, "shortcut_first"]:
        maps = np.asarray(z[name], dtype=np.float64)
        cf = shard("counterfactual", model, 2, name, "counterfactual").set_index(["k", "pair_id"]).p_correct
        s1 = shard("actual", model, 2, name, "actual-s1").set_index(["k", "pair_id"]).p_correct
        for row, pid in enumerate(ids):
            pair = pairs[pid]
            delta = (pair.shortcut - pair.clean).reshape(3, -1)
            for k in SUMMARY:
                key = (name, pid, k) if name == "shortcut_first" else (model, name, pid, k)
                if key not in cache:
                    idx = erased_region(maps[row], k, TIE, pid).idx
                    erased = np.zeros(1024, bool)
                    erased[idx] = True
                    e_in = erased & patch
                    cov = e_in.sum() / patch.sum()
                    if e_in.any() and not e_in.all():
                        solved = noisy_linear_imputation(delta.reshape(3, 32, 32).copy(), idx.copy(), noise=0.0)
                        leak = solved.reshape(3, -1)
                        restored = float((leak[:, e_in] * delta[:, e_in]).sum() / (delta[:, e_in] ** 2).sum())
                        energy = (leak[:, erased] ** 2).sum(axis=0)
                        outside = float(energy[~patch[erased]].sum() / energy.sum()) if energy.sum() else 0.0
                        kept_patch = patch & ~erased
                        adjacent = float((neigh[e_in] & kept_patch).any(axis=1).mean())
                        kept_edges = neigh[e_in] & ~erased
                        share = float((kept_edges & patch).sum() / kept_edges.sum()) if kept_edges.any() else np.nan
                    else:
                        restored, outside, adjacent, share = 0.0, np.nan, np.nan, np.nan
                    cache[key] = (cov, restored, outside, adjacent, share)
                cov, restored, outside, adjacent, share = cache[key]
                cells.append((model, name, k, pid, cov, restored, outside, adjacent, share, cf[(k, pid)], s1[(k, pid)]))
B = pd.DataFrame(cells, columns=["model", "ranking", "k", "pid", "coverage", "restored", "outside", "adjacent",
                                 "wm_neighbour_share", "p_cf", "p_s1"])
B["dp"] = B.p_s1 - B.p_cf
B["cbin"] = pd.cut(B.coverage, [-1e-9, 0, 0.25, 0.5, 0.75, 0.9999, 1.0],
                   labels=["0", "(0,.25]", "(.25,.5]", "(.5,.75]", "(.75,1)", "1"])
TB = B.groupby(["ranking", "cbin"], observed=True).agg(
    cells=("dp", "size"), adjacent=("adjacent", "mean"), wm_neighbour_share=("wm_neighbour_share", "mean"),
    restored=("restored", "mean"), leak_outside_patch=("outside", "mean"), p_cf=("p_cf", "mean"),
    p_s1=("p_s1", "mean"), dp=("dp", "mean"))
print(f"\n== B. {NPHOTO} photos x 12 models x summary k, noise seed 2: by method and coverage")
print(TB.round(3).to_string())
TB.to_csv(TABLES / "verify_by_coverage.csv")

# --- C. does P(cat) follow the amount of watermark in the patch, whichever fill put it there? ------------------------
# cf: the kept watermark only (1 - coverage); s1: kept + restored share of the erased watermark.
B["wm_cf"] = 1 - B.coverage
B["wm_s1"] = 1 - B.coverage + B.coverage * B.restored
edges = np.linspace(0, 1, 11)
long = pd.concat([B.assign(fill="cf", wm=B.wm_cf, p=B.p_cf), B.assign(fill="s1", wm=B.wm_s1, p=B.p_s1)])
long["wbin"] = pd.cut(long.wm, edges, include_lowest=True)
C = long.groupby(["wbin", "fill"], observed=True).p.agg(["size", "mean"]).unstack("fill")
print("\n== C. mean P(cat) by watermark amount in the patch (all methods and shortcut-first pooled)")
print(C.round(3).to_string())
C.to_csv(TABLES / "verify_amount.csv")
C2 = long[long.fill == "s1"].groupby(["wbin", "ranking"], observed=True).p.mean().unstack("ranking")
print("\n== C2. s1 only, by method")
print(C2.round(3).to_string())
C2.to_csv(TABLES / "verify_amount_by_method.csv")
print("\n== D. correlations over cells with partial coverage")
part = B[(B.coverage > 0) & (B.coverage < 1)]
for name, g in [("all", part), *part.groupby("ranking")]:
    print(f"{name:22s} corr(restored, adjacent) {g.restored.corr(g.adjacent):6.3f}"
          f"  corr(restored, wm_neighbour_share) {g.restored.corr(g.wm_neighbour_share):6.3f}")
