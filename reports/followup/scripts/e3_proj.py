"""E3 design: model-free share of the erased shortcut component that NLI restores, per watermark shape.

recovered = sum over erased square pixels <leak, delta> / sum <delta, delta>, leak = L_M(delta) (the leaked part).
Rankings: random (tie seed 0) and shortcut-first; k where the square is partly erased; 200 validation cats (Step 2's).
Shapes: solid magenta, 1-pixel checker (magenta/green), horizontal stripes of width 1..4 (magenta/green).
Usage: e3_proj.py <run clone> <run> <cifar dir> <out.json>
"""

import json
import sys
from pathlib import Path

import numpy as np

repo, run_name, data_dir, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
from roadleak import data, paths  # noqa: E402
from roadleak.attribution.methods import random_ranking  # noqa: E402
from roadleak.attribution.model_free import shortcut_first_map  # noqa: E402
from roadleak.imputation._nli import solve  # noqa: E402
from roadleak.steps import step2_exposure  # noqa: E402
from roadleak.steps.step6_run import registered_run  # noqa: E402
from roadleak.types import ShortcutDescriptor, erased_region, shortcut_slices  # noqa: E402

run = registered_run(repo, run_name)
prereg = run.prereg_at(paths.PREREG_V1_TAG)
ds = prereg["dataset"]
val = data.build_splits(*data.load_cifar10(data_dir), target=3, n_train=int(ds["train"]),
                        n_validation=int(ds["validation"]), split_seed=int(ds["split_seed"]))["validation"]
pool = np.flatnonzero(val.labels == 3)
chosen = np.random.default_rng(int(ds["split_seed"])).choice(pool, size=step2_exposure.VALIDATION_PHOTOS, replace=False)
photos = [(int(val.ids[i]), val.images[i]) for i in chosen]
d = ShortcutDescriptor(size=12, alpha=0.5, color=(255, 0, 255), corner="br")
rows, cols = shortcut_slices(d, 32, 32)
M, G = np.array([1.0, 0, 1.0]), np.array([0, 1.0, 0])


def pattern(shape: str) -> np.ndarray:
    r, c = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
    if shape == "solid":
        first = np.ones((12, 12), bool)
    elif shape == "checker":
        first = (r + c) % 2 == 0
    else:  # hstripes<w>
        first = (r // int(shape[len("hstripes"):])) % 2 == 0
    return np.where(first[None], M[:, None, None], G[:, None, None])


square = np.zeros((32, 32), bool)
square[rows, cols] = True
sq_idx = np.flatnonzero(square.ravel())
rankings = {"random": random_ranking(len(photos), 1024, 0), "shortcut_first": shortcut_first_map(d, 32, 32)}
ks = list(range(1, 15))
result = {}
for shape in ("solid", "checker", "hstripes1", "hstripes2", "hstripes3", "hstripes4"):
    p = pattern(shape)
    res = {}
    for name, maps in rankings.items():
        num = den = 0.0
        for i, (pid, x) in enumerate(photos):
            delta = np.zeros_like(x)
            delta[:, rows, cols] = d.alpha * (p - x[:, rows, cols])
            for k in ks:
                attr = maps[i] if maps.ndim == 2 else maps
                idx = erased_region(attr, k, 0, pid).idx
                on = np.intersect1d(idx, sq_idx)
                if len(on) == 0 or len(on) == len(sq_idx):
                    continue
                leak = solve(delta, idx).reshape(3, -1)[:, on]
                dl = delta.reshape(3, -1)[:, on]
                num += float((leak * dl).sum())
                den += float((dl * dl).sum())
        res[name] = num / den
    result[shape] = res
    print(shape, {k: round(v, 3) for k, v in res.items()}, flush=True)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=1))
