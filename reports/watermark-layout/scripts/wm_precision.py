"""Where the erased pixels fall: the share of the erased pixels that lie inside the watermark, per method and k.

Run inside a run's worktree on a compute node (reads out/<run>/maps, the dataset files and the registered prereg; no model forward):

    PYTHONPATH=$PWD/src python wm_precision.py <run> <CIFAR-10 data dir> <out .json>

For each method and k, over the main models and the test photos: inside = erased pixels inside the watermark / erased pixels
(the erased count is int(1024 * k / 100)), recall = erased pixels inside the watermark / watermark pixels (the coverage of the
report). A random ranking has inside = watermark pixels / 1024 in expectation.
"""

import json
import sys
from pathlib import Path

import numpy as np

run, data_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
REPO = Path.cwd()
sys.path.insert(0, str(REPO))

from roadleak import paths
from roadleak.steps import step4_models
from roadleak.steps.step5_run import load_rankings
from roadleak.steps.step6_run import registered_run
from roadleak.types import erased_count, erased_region, load_image_pairs

try:
    from roadleak.types import shortcut_mask
except ImportError:  # code before the layout change: the watermark is one square in the bottom-right corner
    def shortcut_mask(d, height, width):
        mask = np.zeros((height, width), dtype=bool)
        mask[height - d.size :, width - d.size :] = True
        return mask

KS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50)
reg = registered_run(REPO, run)
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
splits = step4_models._load_splits(step4_models.RunArgs(str(REPO), run, "", data_dir, "cpu"), reg, v1)
pairs = load_image_pairs(splits["test"].records(), reg.dataset_manifest(), descriptor)
mask = shortcut_mask(descriptor, 32, 32).ravel()
n_models = 4
result: dict = {"run": run, "alpha": float(v2["alpha"]), "watermark_pixels": int(mask.sum()), "n_models": n_models,
                "n_photos": len(pairs), "ks": list(KS), "inside": {}, "recall": {}}
for model_index in range(n_models):
    for ranking in load_rankings(reg, f"main-{model_index:03d}"):
        inside = result["inside"].setdefault(ranking.name, {str(k): [] for k in KS})
        recall = result["recall"].setdefault(ranking.name, {str(k): [] for k in KS})
        for i, pair in enumerate(pairs):
            for k in KS:
                idx = erased_region(ranking.maps[i], k, int(v1["tie_seed"]), pair.id).idx
                hit = int(mask[idx].sum())
                inside[str(k)].append(hit / erased_count(k, mask.size))
                recall[str(k)].append(hit / int(mask.sum()))
for key in ("inside", "recall"):
    result[key] = {name: {k: float(np.mean(v)) for k, v in by_k.items()} for name, by_k in result[key].items()}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=1))
print("wrote", out)
