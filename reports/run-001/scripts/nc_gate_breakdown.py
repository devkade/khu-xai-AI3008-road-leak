"""run-001: what the negative control gate counted. Shortcut and clean validation images only (docs/experiment.md 3.2).

    python reports/run-001/scripts/nc_gate_breakdown.py <CIFAR-10 data dir> <checkpoints dir>
        -> reports/run-001/tables/gate_breakdown.csv, reports/run-001/figures/gate_breakdown.png

For every negative control model and two main models, at alpha 0.5 (the chosen one) and 0.3, the changes between
the shortcut image and the clean image are split by direction on the validation photos.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from roadleak import paths
from roadleak.provenance.run import Run
from roadleak.steps.step4_models import RunArgs, _load_splits, _shortcut, plan
from roadleak.training import TrainConfig, predictor, trained_weights
from roadleak.types import ModelRole, load_image_pairs

REPO = Path(__file__).resolve().parents[3]
DATA = Path(__file__).resolve().parents[1] / "tables"
DATA.mkdir(parents=True, exist_ok=True)
data_dir, checkpoints = sys.argv[1], sys.argv[2]
device = "cuda" if torch.cuda.is_available() else "cpu"
reg = Run(REPO, "run-001").preregistered()
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
cfg = TrainConfig.from_prereg(v1)
target = int(v1["target_class"])
validation = _load_splits(RunArgs(str(REPO), "run-001", checkpoints, data_dir, device), reg, v1)["validation"]


def predicted(predict, images, batch=256):
    """Batches of 256 over one photo set, as `step4_gate.gate_value` does, so the GPU sums match Step 4's gate."""
    return np.concatenate([np.asarray(predict(images[i:i + batch].astype(np.float32))).argmax(1)
                           for i in range(0, len(images), batch)])


jobs = plan(reg, ModelRole.NEGATIVE_CONTROL) + plan(reg, ModelRole.MAIN)[:2]
rows = []
for alpha in (float(v2["alpha"]), 0.3):
    pairs = load_image_pairs(validation.records(), reg.dataset_manifest(),
                             _shortcut(v1, size=int(v2["watermark_size"]), alpha=alpha))
    labels = np.array([p.label for p in pairs])
    marked, clean = np.stack([p.shortcut for p in pairs]), np.stack([p.clean for p in pairs])
    cat = labels == target
    for job in jobs:
        predict = predictor(trained_weights(job, cfg, checkpoints), cfg, device)
        tm, tc = predicted(predict, marked[cat]), predicted(predict, clean[cat])
        om, oc = predicted(predict, marked[~cat]), predicted(predict, clean[~cat])
        rows.append({
            "alpha": alpha, "model_id": job.model_id, "role": job.role.value,
            "target_photos": int(cat.sum()), "other_photos": int((~cat).sum()),
            "old_gate": float((tm != tc).mean()),
            "target_to_other": float(((tc == target) & (tm != target)).mean()),
            "other_to_target": float(((tc != target) & (tm == target)).mean()),
            "other_to_other": float(((tc != target) & (tm != target) & (tm != tc)).mean()),
            "nontarget_changed": float((om != oc).mean()),
            "nontarget_to_target": float(((oc != target) & (om == target)).mean()),
        })
table = pd.DataFrame(rows)
table.to_csv(DATA / "gate_breakdown.csv", index=False)
print(table.round(3).to_string(index=False))

# The chosen alpha only: the old gate split by direction (stacked) beside the share of other-class photos turned into
# the target class by the watermark (the run-002 negative control gate).
FIGURES = Path(__file__).resolve().parents[1] / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
t = table[table.alpha == float(v2["alpha"])].set_index("model_id")
x = np.arange(len(t))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
bottom = np.zeros(len(t))
for col, label, color in [("target_to_other", "cat -> other", "C0"), ("other_to_target", "other -> cat", "C3"),
                          ("other_to_other", "other -> other", "0.6")]:
    axes[0].bar(x, t[col], bottom=bottom, label=label, color=color)
    bottom += t[col].to_numpy()
axes[0].axhline(float(v1["gate_negative_control_max"]), color="k", ls="--", label="old NC max 0.1")
axes[0].set_ylim(0, 0.2)
axes[0].set_title("old gate on 500 validation cats, split by direction\n(main models are at 1.0, cut off)")
axes[1].bar(x, t["nontarget_to_target"], color=["C2" if r == "negative_control" else "C1" for r in t.role])
axes[1].axhline(0.05, color="k", ls="--", label="run-002 NC max 0.05")
axes[1].set_title("4500 non-cat validation photos the watermark turns into 'cat'")
for i, v in enumerate(t["nontarget_to_target"]):
    axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
for ax in axes:
    ax.set_xticks(x, t.index, rotation=20, fontsize=8)
    ax.legend(fontsize=8)
fig.suptitle(f"run-001 gate, alpha {float(v2['alpha']):g}")
fig.tight_layout()
fig.savefig(FIGURES / "gate_breakdown.png", dpi=120)
