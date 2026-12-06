"""Arrays behind the example-fill strips: one test photo, one model, one k, built with a run's own sealed Step 7 code.

Run inside a run's worktree on a compute node (needs out/<run>/ maps, the delta-lock and the CIFAR-10 files; no model forward):

    PYTHONPATH=$PWD/src python example_fills_data.py <run> <CIFAR-10 data dir> <out .npz>

The .npz holds clean, shortcut and, per method (grad_cam, integrated_gradients), erased / counterfactual / actual
(float32, 3x32x32 in 0..1). reports/watermark-layout/scripts/visual_summary.py draws figures from it.
The fills are built after the delta-lock with the run's Step 7 code and never reach a model.
"""

import sys
from pathlib import Path

import numpy as np

run, data_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
REPO = Path.cwd()
sys.path.insert(0, str(REPO))
import run_step7  # noqa: F401  (loads the run's sealed Step 7 code)
from roadleak import paths
from roadleak.imputation import counterfactual_imputation
from roadleak.steps import step4_models
from roadleak.steps.step5_run import load_rankings
from roadleak.steps.step6_run import registered_run
from roadleak.types import draw_stored_noise, erased_region, load_image_pairs

K, PHOTO_INDEX, NOISE_SEED = 10, 0, 2
METHODS = ("grad_cam", "integrated_gradients")

imp = sys.modules["roadleak.steps.step7.imputations"]
reg = registered_run(REPO, run)
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
splits = step4_models._load_splits(step4_models.RunArgs(str(REPO), run, "", data_dir, "cpu"), reg, v1)
pairs = load_image_pairs(splits["test"].records(), reg.dataset_manifest(), descriptor)
maps = {mp.name: mp for mp in load_rankings(reg, "main-000")}
pair = pairs[PHOTO_INDEX]

arrays = {"clean": pair.clean, "shortcut": pair.shortcut, "photo_id": np.array(pair.id), "k": np.array(K)}
for method in METHODS:
    region = erased_region(maps[method].maps[PHOTO_INDEX], K, int(v1["tie_seed"]), pair.id)
    noise = draw_stored_noise(NOISE_SEED, pair.id, K, pair.clean.shape[0], len(region.idx))
    z_cf = counterfactual_imputation(pair, region, noise, float(v1["sigma"]))
    z_ac = z_cf + imp._leak(pair, region, pair.shortcut - pair.clean)
    erased = pair.shortcut.copy()
    erased.reshape(3, -1)[:, region.idx] = 0.0
    arrays[f"{method}_erased"], arrays[f"{method}_counterfactual"], arrays[f"{method}_actual"] = erased, z_cf, z_ac
out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out, **{key: np.asarray(value, dtype=np.float32) if np.ndim(value) else value for key, value in arrays.items()})
print("wrote", out)
