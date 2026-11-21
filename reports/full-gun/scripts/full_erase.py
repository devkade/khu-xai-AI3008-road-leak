"""full-gun: per method and k, how often the top-k erased pixels contain the whole 12x12 watermark (maps only).

    python reports/full-gun/scripts/full_erase.py   -> reports/full-gun/tables/full_erase_by_k.csv (stdout: the tables)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from roadleak import paths
from roadleak.provenance.run import Run
from roadleak.steps.step4_models import _shortcut
from roadleak.types import erased_count, shortcut_slices

REPO = Path(__file__).resolve().parents[3]
TABLES = Path(__file__).resolve().parents[1] / "tables"
RUN = REPO / "out/full-gun"
reg = Run(REPO, "full-gun").preregistered()
v1, v2 = reg.prereg_at(paths.PREREG_V1_TAG), reg.prereg_at(paths.PREREG_V2_TAG)
desc = _shortcut(v1, size=int(v2["watermark_size"]), alpha=float(v2["alpha"]))
patch = np.zeros((32, 32), bool)
patch[shortcut_slices(desc, 32, 32)] = True
patch = patch.ravel()
ks = [int(k) for k in v1["ks"]]
nk = np.array([erased_count(k, 1024) for k in ks])
ids = json.loads(str(np.load(RUN / "maps/main-000.npz")["metadata"]))["inputs"]["photo_ids"]
ties = np.stack([np.random.default_rng([int(v1["tie_seed"]), int(i)]).random(1024) for i in ids])
rows = []
for m in range(12):
    z = np.load(RUN / f"maps/main-{m:03d}.npz")
    for name in ["guided_backprop", "grad_cam", "integrated_gradients", "saliency", "shortcut_first", "random"]:
        maps = np.asarray(z[name], dtype=np.float64)
        # rank of the last watermark pixel = how many pixels must be erased to remove the whole watermark
        last = np.array([np.flatnonzero(patch[np.lexsort((ties[r], -maps[r]))]).max() + 1 for r in range(len(ids))])
        rows.append(pd.DataFrame({"ranking": name, "last": last}))
D = pd.concat(rows)
print("pixels needed to erase the whole watermark (144 px), over 12 models x 1000 photos")
print(D.groupby("ranking")["last"].describe(percentiles=[0.1, 0.5, 0.9]).round(0).to_string())
full = pd.DataFrame({k: D.groupby("ranking")["last"].apply(lambda s, n=n: (s <= n).mean()) for k, n in zip(ks, nk, strict=True)})
print("\nshare of (model, photo) with the whole watermark erased, by k")
print(full[[10, 14, 15, 16, 18, 20, 25, 30, 40, 50, 60, 70, 80, 90, 99]].round(3).to_string())
full.to_csv(TABLES / "full_erase_by_k.csv")
