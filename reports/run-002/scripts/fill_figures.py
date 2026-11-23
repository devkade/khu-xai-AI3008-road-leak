"""run-002 after Step 9: what the erased region looks like once each fill has refilled it (one photo, main-000).

    python reports/run-002/scripts/fill_figures.py <CIFAR-10 dir> [dir holding out/run-002 maps and score shards]
        -> reports/run-002/figures/a4_fill_compare.png, a5_gradcam_k_strip.png, a6_watermark_zoom.png
           (stdout: the P(cat) and restored shares shown in the figures)

No model input. Step 7's imputation classes are sealed to `run_step7` (docs/experiment.md 3.2), so, as in
`verify_logic.py`, the fills are rebuilt here from their definitions after the verdict: the counterfactual fill with
`counterfactual_imputation` and the stored noise (as Step 5 built it), the existing ROAD fill as that plus the leaked
part L_M(shortcut - clean) (the decomposition `tests/test_env.py` checks), and the placebo fill as the counterfactual
fill plus the leaked part of the green watermark, scaled to the same total size on the erased pixels (the registered
`placebo_size_rule`, as `PlaceboImputation` applies it). L_M is the NLI solve Step 7 calls (`imputation._nli.solve`).
P(cat) is read from the saved score shards for the same model, noise seed, ranking, k and photo, so every number
under an image is the probability the model gave that image when it was scored. The photo is the one in figure 2.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from roadleak import paths
from roadleak.imputation import _nli, counterfactual_imputation
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import verify_delta_lock
from roadleak.provenance.run import Run
from roadleak.steps.step4_models import RunArgs, _load_splits, _shortcut
from roadleak.types import (
    ShortcutDescriptor,
    apply_shortcut,
    draw_stored_noise,
    erased_region,
    load_image_pairs,
    shortcut_slices,
)

REPO = Path(__file__).resolve().parents[3]
FIGURES = Path(__file__).resolve().parents[1] / "figures"
DATA = sys.argv[1]
SHARDS = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "out/run-002"
reg = Run(REPO, "run-002").preregistered()
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
RULE = DeltaLockValues(verify_delta_lock(reg, require_push=False))["placebo_size_rule"]  # needs a clean tree
if RULE.get("measure") != "l2_total_on_erased":
    raise SystemExit(f"placebo size rule {RULE} is not the one this script rebuilds")
PLACEBO_COLOR = tuple(int(c) for c in v1["placebo_color"])
S1, PL = "actual-s1", "placebo"

MODEL, ROW, SEED = "main-000", 0, 2
SIGMA, TIE = float(v1["sigma"]), int(v1["tie_seed"])
METHODS = ["guided_backprop", "grad_cam", "integrated_gradients", "saliency"]
NAMES = {"guided_backprop": "Guided Backprop", "grad_cam": "Grad-CAM", "integrated_gradients": "IG",
         "saliency": "Saliency"}
desc = _shortcut(v1, size=int(v2["watermark_size"]), alpha=float(v2["alpha"]))
rows, cols = shortcut_slices(desc, 32, 32)
patch = np.zeros((32, 32), bool)
patch[rows, cols] = True

maps = np.load(SHARDS / f"maps/{MODEL}.npz")
photo_id = json.loads(str(maps["metadata"]))["inputs"]["photo_ids"][ROW]
splits = _load_splits(RunArgs(str(REPO), "run-002", "", DATA, "cpu"), reg, v1)
pair = next(p for p in load_image_pairs(splits["test"].records(), reg.dataset_manifest(), desc) if p.id == photo_id)


def p_cat(method, label):
    """P(cat) per k for this photo, from the shard of the same model, noise seed, ranking and fill."""
    kind = "counterfactual" if label == "counterfactual" else "actual"
    d = pd.read_parquet(SHARDS / paths.shard(kind, MODEL, SEED, method, label), columns=["k", "pair_id", "p_correct"])
    return d[d["pair_id"] == photo_id].set_index("k")["p_correct"]


P = {(m, label): p_cat(m, label) for m in METHODS for label in ("counterfactual", S1, PL)}


def leak(region, delta):
    """L_M(delta) on the erased pixels, zero elsewhere."""
    out = np.zeros_like(pair.clean)
    out.reshape(3, -1)[:, region.idx] = _nli.solve(delta, region.idx).reshape(3, -1)[:, region.idx]
    return out


def fills(method, k):
    region = erased_region(maps[method][ROW], k, TIE, photo_id)
    noise = draw_stored_noise(SEED, photo_id, k, 3, region.idx.size)
    z_cf = counterfactual_imputation(pair, region, noise, SIGMA)
    real = leak(region, pair.shortcut - pair.clean)
    d = pair.descriptor
    green = apply_shortcut(pair.clean, ShortcutDescriptor(d.size, d.alpha, PLACEBO_COLOR, d.corner))
    fake = leak(region, green - pair.clean)
    size = float(np.linalg.norm(fake))
    if size == 0:  # no watermark pixel left to spread, as PlaceboImputation: the placebo fill is z_cf
        return region, z_cf, z_cf + real, z_cf
    return region, z_cf, z_cf + real, z_cf + float(np.linalg.norm(real)) / size * fake


def show(x):
    return np.clip(np.transpose(x, (1, 2, 0)), 0, 1)


def erased_view(region):
    x = pair.shortcut.copy().reshape(3, -1)
    x[:, region.idx] = [[0], [1], [1]]  # cyan = erased
    return x.reshape(3, 32, 32)


def restored_share(region, z_cf, z_act):
    """Per erased watermark pixel: the share of the watermark component (shortcut - clean) the fill put back."""
    delta = (pair.shortcut - pair.clean).reshape(3, -1)
    leak = (z_act - z_cf).reshape(3, -1)
    out = np.full(1024, np.nan)
    on = region.idx[patch.ravel()[region.idx]]
    out[on] = (leak[:, on] * delta[:, on]).sum(0) / (delta[:, on] ** 2).sum(0)
    return out.reshape(32, 32)


def off(ax):
    ax.set_xticks([])
    ax.set_yticks([])


# A. one k, four methods: the same erased region refilled three ways ------------------------------------------------
K_A = 10
fig, axes = plt.subplots(len(METHODS), 6, figsize=(13, 9.8), layout="constrained")
print(f"== A. {MODEL}, photo {photo_id}, k={K_A}, noise seed {SEED}: P(cat) of the image shown")
for r, m in enumerate(METHODS):
    region, z_cf, z_act, z_pl = fills(m, K_A)
    diff = z_act - z_cf
    gain = 0.5 / max(float(np.abs(diff).max()), 1e-12)
    cells = [(pair.shortcut, "shortcut image"), (erased_view(region), f"{NAMES[m]}: top {K_A}% erased (cyan)"),
             (z_cf, f"counterfactual fill\nP(cat)={P[(m, 'counterfactual')][K_A]:.2f}"),
             (z_act, f"existing ROAD fill\nP(cat)={P[(m, S1)][K_A]:.2f}"),
             (z_pl, f"placebo fill (green)\nP(cat)={P[(m, PL)][K_A]:.2f}"),
             (0.5 + gain * diff, "leaked part\n(existing - counterfactual, scaled)")]
    for c, (img, title) in enumerate(cells):
        axes[r, c].imshow(show(img))
        axes[r, c].set_title(title, fontsize=8)
        off(axes[r, c])
    print(f"  {NAMES[m]:16s} counterfactual {P[(m, 'counterfactual')][K_A]:.3f}  existing ROAD "
          f"{P[(m, S1)][K_A]:.3f}  placebo {P[(m, PL)][K_A]:.3f}")
fig.suptitle(f"run-002 {MODEL}, test photo {photo_id}, k={K_A}%: the same erased pixels refilled three ways\n"
             f"(noise seed {SEED}; P(cat) is the model's output for the image shown)")
fig.savefig(FIGURES / "a4_fill_compare.png", dpi=130)
plt.close(fig)

# B. Grad-CAM along k: the existing ROAD fill keeps the watermark until its last block is erased --------------------
K_B = [5, 10, 18, 22, 24, 25, 30, 40]
fig, axes = plt.subplots(3, len(K_B), figsize=(2.0 * len(K_B), 7.8), layout="constrained")
print(f"\n== B. Grad-CAM along k, {MODEL}, photo {photo_id}, noise seed {SEED}")
for j, k in enumerate(K_B):
    region, z_cf, z_act, _ = fills("grad_cam", k)
    left = int((patch.ravel() & ~np.isin(np.arange(1024), region.idx)).sum())
    pc, pa = P[("grad_cam", "counterfactual")][k], P[("grad_cam", S1)][k]
    for r, (img, title) in enumerate([(erased_view(region), f"k={k}%\nwatermark px left: {left}"),
                                      (z_cf, f"counterfactual\nP(cat)={pc:.2f}"),
                                      (z_act, f"existing ROAD\nP(cat)={pa:.2f}")]):
        axes[r, j].imshow(show(img))
        axes[r, j].set_title(title, fontsize=8)
        off(axes[r, j])
    print(f"  k={k:2d}  watermark pixels left {left:3d}  counterfactual {pc:.3f}  existing ROAD {pa:.3f}")
fig.suptitle(f"run-002 Grad-CAM, {MODEL}, test photo {photo_id}: the existing ROAD fill puts the watermark back "
             "until its last pixel is erased")
fig.savefig(FIGURES / "a5_gradcam_k_strip.png", dpi=130)
plt.close(fig)

# C. the 12x12 watermark, enlarged: which pixels each method erased and how much of the watermark came back ---------
K_C = 10
pad = 3
zr, zc = slice(rows.start - pad, rows.stop), slice(cols.start - pad, cols.stop)
fig, axes = plt.subplots(len(METHODS), 4, figsize=(11, 11.2), layout="constrained")
images = []
kept_color = matplotlib.colors.ListedColormap(["lightgrey"])
print(f"\n== C. watermark area enlarged, k={K_C}: erased watermark pixels and the share put back")
for r, m in enumerate(METHODS):
    region, z_cf, z_act, _ = fills(m, K_C)
    share = restored_share(region, z_cf, z_act)
    n_erased = int(np.isfinite(share).sum())
    mean_share = float(np.nanmean(share)) if n_erased else float("nan")
    for c, (img, title) in enumerate([(erased_view(region), (f"{NAMES[m]}: erased (cyan)\n"
                                       f"{n_erased} of {int(patch.sum())} watermark px")),
                                      (z_cf, f"counterfactual\nP(cat)={P[(m, 'counterfactual')][K_C]:.2f}"),
                                      (z_act, f"existing ROAD\nP(cat)={P[(m, S1)][K_C]:.2f}")]):
        axes[r, c].imshow(show(img)[zr, zc], interpolation="nearest")
        axes[r, c].set_title(title, fontsize=8)
        off(axes[r, c])
    images.append(axes[r, 3].imshow(share[zr, zc], cmap="magma", vmin=0, vmax=1, interpolation="nearest"))
    kept = patch & ~np.isin(np.arange(1024), region.idx).reshape(32, 32)
    axes[r, 3].imshow(np.where(kept, 1.0, np.nan)[zr, zc], cmap=kept_color, interpolation="nearest")
    axes[r, 3].set_title(f"share of the watermark put back\n(erased watermark px, mean {mean_share:.2f})", fontsize=8)
    off(axes[r, 3])
    print(f"  {NAMES[m]:16s} erased watermark px {n_erased:3d}  mean share put back {mean_share:.3f}")
fig.colorbar(images[0], ax=axes[:, 3], shrink=0.5, label="0 = clean value, 1 = full watermark (grey: kept)")
fig.suptitle(f"run-002 {MODEL}, test photo {photo_id}, k={K_C}%: the watermark corner enlarged\n"
             f"(the {pad} pixel rows and columns above and left of it included)")
fig.savefig(FIGURES / "a6_watermark_zoom.png", dpi=130)
plt.close(fig)
print("\nwrote figures/a4_fill_compare.png, figures/a5_gradcam_k_strip.png, figures/a6_watermark_zoom.png")
