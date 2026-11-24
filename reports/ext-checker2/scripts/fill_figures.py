"""How each attribution method erases and how NLI fills, for an extension run (exploratory, after the delta-lock).

    python reports/<run>/scripts/fill_figures.py <run> <CIFAR-10 data dir> [n_photos] [n_models]

6_methods_fill    per method: attribution map, erased pixels at k 10%, counterfactual fill, existing ROAD fill,
                  leaked part (existing ROAD fill - counterfactual fill), placebo (orth) fill
7_watermark_zoom  the same, cropped to the 16x16 corner around the 12x12 watermark
8_k_strip         Grad-CAM and IG: counterfactual and existing ROAD fill of the corner as k grows
tables/recovery_by_method.csv   per method and k in the summary range, over n_photos photos x n_models models:
                  coverage = share of the watermark's 144 pixels erased; recovered = <L_M(delta), delta> / <delta, delta>
                  on the erased watermark pixels (1: the shortcut component comes back as it was, 0: nothing of it)

Fills are built with the run's own Step 7 code and never reach a model. `recovered` needs no model either.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run, data_dir = sys.argv[1], sys.argv[2]
n_photos = int(sys.argv[3]) if len(sys.argv) > 3 else 200
n_models = int(sys.argv[4]) if len(sys.argv) > 4 else 3
REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "figures"
TAB = Path(__file__).resolve().parents[1] / "tables"
OUT.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
import run_step7  # noqa: E402,F401  (loads the run's sealed Step 7 code)

from roadleak import paths  # noqa: E402
from roadleak.imputation import counterfactual_imputation  # noqa: E402
from roadleak.steps import step4_models  # noqa: E402
from roadleak.steps.step5_run import load_rankings  # noqa: E402
from roadleak.steps.step6_run import registered_run  # noqa: E402
from roadleak.types import draw_stored_noise, erased_region, load_image_pairs, shortcut_slices  # noqa: E402

imp = sys.modules["roadleak.steps.step7.imputations"]
reg = registered_run(REPO, run)
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
d = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
pairs = load_image_pairs(step4_models._load_splits(step4_models.RunArgs(str(REPO), run, "", data_dir, "cpu"), reg, v1)
                         ["test"].records(), reg.dataset_manifest(), d)
sigma, tie = float(v1["sigma"]), int(v1["tie_seed"])
METHODS = ["guided_backprop", "grad_cam", "integrated_gradients", "saliency"]
LABEL = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "Integrated Gradients",
         "saliency": "Saliency"}
H, W = pairs[0].clean.shape[1:]
rows, cols = shortcut_slices(d, H, W)
CROP = (slice(rows.start - 4, H), slice(cols.start - 4, W))
orth = imp.PlaceboImputation.__new__(imp.PlaceboImputation)
orth.kind, orth._tally = "orth", None
title = f"{run} (α {d.alpha}, {d.pattern} watermark)"
img = lambda a: np.clip(np.transpose(a, (1, 2, 0)), 0, 1)  # noqa: E731


def fills(pair, attr, k):
    region = erased_region(attr, k, tie, pair.id)
    noise = draw_stored_noise(2, pair.id, k, pair.clean.shape[0], len(region.idx))
    z_cf = counterfactual_imputation(pair, region, noise, sigma)
    leak = imp._leak(pair, region, pair.shortcut - pair.clean)
    erased = pair.shortcut.copy()
    erased.reshape(3, -1)[:, region.idx] = 0.0
    return region, erased, z_cf, z_cf + leak, leak, orth.apply(pair, region, z_cf)


maps0 = {mp.name: mp for mp in load_rankings(reg, "main-000")}
PI, K = 0, 10
pair = pairs[PI]
panels = {}
for m in METHODS:
    panels[m] = fills(pair, maps0[m].maps[PI], K)

# 6 and 7. per method, full image and corner zoom ------------------------------------------------------------------
heads = ["attribution map", f"erased k={K}% (black)", "counterfactual fill", "existing ROAD fill",
         "leaked part (×3, gray = 0)", "placebo fill (orth)"]
for name, crop in (("6_methods_fill", (slice(None), slice(None))), ("7_watermark_zoom", CROP)):
    fig, axes = plt.subplots(len(METHODS), 6, figsize=(13, 2.25 * len(METHODS) + 0.8))
    for r, m in enumerate(METHODS):
        _, erased, z_cf, z_ac, leak, z_pl = panels[m]
        attr = np.asarray(maps0[m].maps[PI], dtype=float).reshape(H, W)
        show = [None, erased, z_cf, z_ac, 0.5 + 3 * leak, z_pl]
        for c, ax in enumerate(axes[r]):
            if c == 0:
                ax.imshow(attr[crop], cmap="magma", interpolation="nearest")
            else:
                ax.imshow(img(show[c])[crop], interpolation="nearest")
            if crop[0] == slice(None):
                ax.add_patch(plt.Rectangle((cols.start - 0.5, rows.start - 0.5), d.size, d.size, fill=False,
                                           ec="w", lw=0.6, ls="--"))
            ax.set_xticks([]); ax.set_yticks([])  # noqa: E702
            if r == 0:
                ax.set_title(heads[c], fontsize=8.5)
        axes[r][0].set_ylabel(LABEL[m], fontsize=9)
    where = "whole photo; dashed square = watermark" if crop[0] == slice(None) else "bottom-right 16×16 corner"
    fig.suptitle(f"{title}: test photo {pair.id}, model main-000, k {K}%, noise seed 2 ({where})", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)

# 8. k strip ----------------------------------------------------------------------------------------------------------
KS = [3, 5, 10, 15, 20, 30]
fig, axes = plt.subplots(4, len(KS), figsize=(2.0 * len(KS) + 1, 8.8))
for b, m in enumerate(("grad_cam", "integrated_gradients")):
    for c, k in enumerate(KS):
        _, erased, z_cf, z_ac, _, _ = fills(pair, maps0[m].maps[PI], k)
        for r, (im, lab) in enumerate(((z_cf, "counterfactual"), (z_ac, "existing ROAD"))):
            ax = axes[2 * b + r][c]
            ax.imshow(img(im)[CROP], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])  # noqa: E702
            if c == 0:
                ax.set_ylabel(f"{LABEL[m]}\n{lab}", fontsize=8.5)
            if b == 0 and r == 0:
                ax.set_title(f"k {k}%", fontsize=9)
fig.suptitle(f"{title}: watermark corner as k grows (photo {pair.id}, main-000)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "8_k_strip.png", dpi=150)
plt.close(fig)

# recovery table --------------------------------------------------------------------------------------------------
wm = np.zeros(H * W, bool)
wm.reshape(H, W)[rows, cols] = True
import json  # noqa: E402
ks = json.loads((REPO / "out" / run / "analysis/verdict.json").read_text())["verdict_inputs"]["summary_range_ks"]
acc = {}
for mi in range(n_models):
    maps = {mp.name: mp for mp in load_rankings(reg, f"main-{mi:03d}")}
    for pi in range(n_photos):
        p = pairs[pi]
        delta = p.shortcut - p.clean
        for m in METHODS:
            for k in ks:
                region = erased_region(maps[m].maps[pi], k, tie, p.id)
                on = region.idx[wm[region.idx]]
                cov = len(on) / wm.sum()
                rec = np.nan
                if 0 < len(on) < wm.sum():
                    leak = imp._leak(p, region, delta).reshape(3, -1)[:, on]
                    dd = delta.reshape(3, -1)[:, on]
                    rec = float((leak * dd).sum() / (dd * dd).sum())
                a = acc.setdefault((m, k), [0, 0.0, 0, 0.0])
                a[0] += 1; a[1] += cov  # noqa: E702
                if not np.isnan(rec):
                    a[2] += 1; a[3] += rec  # noqa: E702
with open(TAB / "recovery_by_method.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "k", "cells", "mean_coverage", "cells_partly_erased", "mean_recovered"])
    for (m, k), (n, cov, n2, rec) in sorted(acc.items()):
        w.writerow([m, k, n, cov / n, n2, rec / n2 if n2 else ""])
print(f"recovery over {n_photos} photos x {n_models} models, summary range k {ks[0]}-{ks[-1]}")
print("method | mean coverage | share of cells partly erased | mean recovered (partly erased cells)")
for m in METHODS:
    rows_m = [acc[(m, k)] for k in ks]
    n = sum(r[0] for r in rows_m)
    n2 = sum(r[2] for r in rows_m)
    print(f"{m} | {sum(r[1] for r in rows_m) / n:.3f} | {n2 / n:.3f} | "
          f"{(sum(r[3] for r in rows_m) / n2) if n2 else float('nan'):.3f}")
print("figures written to", OUT)
