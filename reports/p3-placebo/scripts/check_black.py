"""Pre-check (model-free) that the black placebo never stops Step 7: no cell where the black leaked part is empty
while the real one is not. Only photos with an exact-black pixel on the shortcut square can have such a cell.

Usage: check_black.py <new-run clone (code)> <old run clone (maps, registration)> <old run> <data dir> <maps dir>
"""

import sys
from pathlib import Path

import numpy as np

code, old, run_name, data_dir, maps_dir = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5])
sys.path.insert(0, str(code))
import run_step7  # noqa: F401

from roadleak import paths
from roadleak.steps import step4_models
from roadleak.steps.step6_run import registered_run
from roadleak.types import erased_region, load_image_pairs, shortcut_slices

imp = sys.modules["roadleak.steps.step7.imputations"]
print("imputations from", imp.__file__, imp.PLACEBO_KINDS, flush=True)
run = registered_run(old, run_name)
v1, v2 = run.prereg_at(paths.PREREG_V1_TAG), run.prereg_at(paths.PREREG_V2_TAG)
d = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
pairs = load_image_pairs(step4_models._load_splits(step4_models.RunArgs(str(old), run_name, "", data_dir, "cpu"), run, v1)["test"].records(), run.dataset_manifest(), d)
h, w = pairs[0].clean.shape[1:]
rows, cols = shortcut_slices(d, h, w)
risky = [i for i, p in enumerate(pairs) if (p.clean[:, rows, cols].sum(0) == 0).any()]
print(f"{len(risky)} photos with an exact-black pixel on the square", flush=True)
cells = empty = 0
ratios = []
for f in sorted(maps_dir.glob("*.npz")):
    z = np.load(f)
    print(f.stem, {n: z[n].shape for n in z.files}, flush=True)
    for name in z.files:
        maps = z[name]
        if maps.ndim != 2 or maps.shape[0] != len(pairs):
            continue
        for i in risky:
            pair = pairs[i]
            for k in v1["ks"]:
                region = erased_region(maps[i], int(k), int(v1["tie_seed"]), pair.id)
                if len(region.idx) == 0:
                    continue
                cells += 1
                real = imp._leak(pair, region, pair.shortcut - pair.clean)
                fake = imp._leak(pair, region, imp.placebo_image(pair, "black") - pair.clean)
                rn, fn = float(np.linalg.norm(real)), float(np.linalg.norm(fake))
                if fn == 0 and rn > 0:
                    empty += 1
                    print(f"EMPTY {f.stem} {name} photo {pair.id} k {k}", flush=True)
                elif fn > 0:
                    ratios.append(rn / fn)
    print(f.stem, "cells", cells, "empty", empty, flush=True)
r = np.array(ratios)
print(f"done: cells {cells}, empty {empty}; r quantiles 50/90/99/max {np.quantile(r, .5):.2f}/{np.quantile(r, .9):.2f}/"
      f"{np.quantile(r, .99):.2f}/{r.max():.2f}")
