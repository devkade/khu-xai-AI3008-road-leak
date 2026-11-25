"""P4 (#81 A3): an independent reference that does not use NLI.

ROAD erases the ranked pixels and fills them by NLI. The counterfactual imputation fills them by NLI of the clean
image (plus the stored noise), so the photo's own content still spreads in from the neighbours. Here the erased
pixels of the shortcut image get the clean image's original values instead (no NLI, no noise): the shortcut is removed
exactly where the method erased and nothing is spread. The ROAD score is the same accuracy averaged over the run's
locked summary range; pairs are compared with the run's model x photo bootstrap (B=5000, seed 0).

Usage: p4_clean_fill.py <run clone> <run> <data dir> <checkpoints dir> <maps dir> <out.npz> [device]
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

repo, run_name, data_dir, ckpt_dir, maps_dir, out_path = (Path(sys.argv[1]), sys.argv[2], sys.argv[3],
                                                          Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]))
device = sys.argv[7] if len(sys.argv) > 7 else "cpu"
from roadleak import paths  # noqa: E402
from roadleak.steps import step4_models  # noqa: E402
from roadleak.steps.step6_run import registered_run  # noqa: E402
from roadleak.training import TrainConfig, _normalize, network  # noqa: E402
from roadleak.types import erased_region, load_image_pairs  # noqa: E402

run = registered_run(repo, run_name)
v1, v2 = run.prereg_at(paths.PREREG_V1_TAG), run.prereg_at(paths.PREREG_V2_TAG)
d = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
cfg = TrainConfig.from_prereg(v1)
pairs = load_image_pairs(step4_models._load_splits(step4_models.RunArgs(str(repo), run_name, "", data_dir, "cpu"),
                                                   run, v1)["test"].records(), run.dataset_manifest(), d)
ks = [int(k) for k in v2["summary_range_ks"]]
methods = [m for m in v1["methods"] if m != "random"]
tie = int(v1["tie_seed"])
labels = np.array([p.label for p in pairs])
print(f"{run_name}: summary range {ks}, methods {methods}, {len(pairs)} photos, device {device}", flush=True)
models = sorted(f.stem for f in maps_dir.glob("main-*.npz"))
correct = np.zeros((len(models), len(methods), len(pairs), len(ks)), dtype=bool)
t0 = time.time()
for mi, mid in enumerate(models):
    net = network((ckpt_dir / mid / "weights.pt").read_bytes(), device)
    with np.load(maps_dir / f"{mid}.npz", allow_pickle=False) as z:
        maps = {m: z[m] for m in methods}
    for ji, m in enumerate(methods):
        batch = np.empty((len(pairs) * len(ks), *pairs[0].clean.shape), dtype=np.float32)
        for pi, pair in enumerate(pairs):
            c = pair.clean.shape[0]
            for ki, k in enumerate(ks):
                idx = erased_region(maps[m][pi], k, tie, pair.id).idx
                z = pair.shortcut.reshape(c, -1).copy()
                z[:, idx] = pair.clean.reshape(c, -1)[:, idx]
                batch[pi * len(ks) + ki] = z.reshape(pair.clean.shape)
        preds = []
        for i in range(0, len(batch), 500):
            with torch.no_grad():
                preds.append(net(_normalize(torch.from_numpy(batch[i:i + 500]).to(device), cfg)).argmax(1).cpu().numpy())
        correct[mi, ji] = (np.concatenate(preds).reshape(len(pairs), len(ks)) == labels[:, None])
    print(f"{mid} done {time.time() - t0:.0f}s; scores " +
          " ".join(f"{m}:{correct[mi, j].mean():.3f}" for j, m in enumerate(methods)), flush=True)
out_path.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out_path, run=run_name, models=np.array(models), methods=np.array(methods), ks=np.array(ks),
                    photo_ids=np.array([p.id for p in pairs]), correct=correct)
print("wrote", out_path)
