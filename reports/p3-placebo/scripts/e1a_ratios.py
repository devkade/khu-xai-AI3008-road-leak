"""E1a (#81 C10): the Step 2 leak-to-noise ratio per k, model-free, at sigma 0.01 and 0.1 and alpha 0.3 and 0.5.

Same 200 validation photos, rankings and code as Step 2 (step2_run.measure); Step 2 itself stores only the flags.
Usage: e1a_ratios.py <run clone> <run> <data dir> <out.json>
"""

import json
import sys
from pathlib import Path

import numpy as np

repo, run_name, data_dir, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
from roadleak import data, paths  # noqa: E402
from roadleak.attribution.methods import random_ranking  # noqa: E402
from roadleak.attribution.model_free import shortcut_first_map, shortcut_neighbor_first_map  # noqa: E402
from roadleak.steps import step2_exposure  # noqa: E402
from roadleak.steps.early_run import watermark_descriptor  # noqa: E402
from roadleak.steps.step6_run import registered_run  # noqa: E402
from roadleak.types import load_image_pairs  # noqa: E402

run = registered_run(repo, run_name)
prereg = run.prereg_at(paths.PREREG_V1_TAG)
ds, target, tie_seed = prereg["dataset"], int(prereg["target_class"]), int(prereg["tie_seed"])
ks = tuple(int(k) for k in prereg["ks"])
validation = data.build_splits(*data.load_cifar10(data_dir), target=target, n_train=int(ds["train"]),
                               n_validation=int(ds["validation"]), split_seed=int(ds["split_seed"]))["validation"]
pool = np.flatnonzero(validation.labels == target)
chosen = np.random.default_rng(int(ds["split_seed"])).choice(pool, size=step2_exposure.VALIDATION_PHOTOS, replace=False)
records = {int(validation.ids[i]): (int(validation.labels[i]), validation.images[i]) for i in chosen}
h, w = validation.images.shape[2:]
result = {"photo_ids": sorted(records), "ks": list(ks), "min_exposure_ks": step2_exposure.MIN_EXPOSURE_KS, "by": {}}
for alpha in (0.3, 0.5):
    d = watermark_descriptor(prereg, 12, alpha)
    pairs = load_image_pairs(records, run.dataset_manifest(), d)
    rankings = {"shortcut_first": shortcut_first_map(d, h, w),
                "shortcut_neighbor_first": shortcut_neighbor_first_map(d, h, w),
                "random": random_ranking(len(pairs), h * w, tie_seed)}
    for sigma in (0.1,):  # ratio = rms(leak)/sigma, exactly 1/sigma; alpha scales the leak linearly
        ratios = step2_exposure.mean_leak_to_noise(pairs, rankings, ks, sigma=sigma, tie_seed=tie_seed)
        key = f"alpha{alpha:g}_sigma{sigma:g}"
        result["by"][key] = {name: {str(k): v for k, v in by_k.items()} for name, by_k in ratios.items()}
        sf = ratios["shortcut_first"]
        print(key, "shortcut_first", " ".join(f"k{k}:{sf[k]:.2f}" for k in ks if k <= 20), flush=True)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=1))
print("wrote", out)
