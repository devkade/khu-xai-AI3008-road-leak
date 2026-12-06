"""Per k: how much of what each method erases is ordinary (non-watermark) pixels, against the same methods on the
watermark-free negative control models, and whether the method order flips at that k. Stored checkpoints and Step 5/7 artifacts;
no training, no GPU.

    PYTHONPATH=<worktree>/src python alpha_vs_noshortcut.py inside <run> <registration repo> <out/<run> dir> <checkpoints dir> <CIFAR-10 dir> <result .json>
    PYTHONPATH=<worktree>/src python alpha_vs_noshortcut.py flips  <run> <registration repo> <out/<run> dir> <result .json>

inside: share of the erased pixels that lie inside the watermark, per method and k (every registered k), mean over the first
N_PHOTOS test photos and the 4 main models (maps stored by Step 5) or the 4 negative control models (maps regenerated on CPU
from the stored checkpoints on the same watermarked images with the Step 5 code; the run stores none for them).
flips: the T2 analysis of t1t2_analyze.py on each single k (order-certain pairs, order margin with the 95% interval and Holm
flag, reversed pairs) for main-000..003.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t1t2_analyze as T

from roadleak import paths
from roadleak.scoring.collect import actual_labels
from roadleak.steps import step4_models
from roadleak.steps.step5_run import generate_rankings, ig_steps_from_pilot
from roadleak.steps.step6_run import registered_run
from roadleak.training import TrainConfig, _Deterministic, trained_weights
from roadleak.types import ModelRole, erased_region, load_image_pairs, shortcut_mask

N_PHOTOS = 500
MAIN = [f"main-{i:03d}" for i in range(4)]
mode, name, repo, directory = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
run = registered_run(repo, name)
v1, v2 = run.prereg_at(paths.PREREG_V1_TAG), run.prereg_at(paths.PREREG_V2_TAG)
ks = tuple(int(k) for k in v1["ks"])
descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
mask = shortcut_mask(descriptor, 32, 32).ravel()


def share(attr_by_method, photo_ids):
    """{method: {k: mean share of the erased pixels inside the watermark}} for one model's maps."""
    out = {m: {k: [] for k in ks} for m in T.METHODS}
    for method in T.METHODS:
        for attr, pid in zip(attr_by_method[method], photo_ids, strict=True):
            for k in ks:
                out[method][k].append(float(mask[erased_region(attr, k, v1["tie_seed"], pid).idx].mean()))
    return out


def merge(parts):
    return {m: {str(k): float(np.mean([v for part in parts for v in part[m][k]])) for k in ks} for m in T.METHODS}


if mode == "inside":
    checkpoints, data_dir, out = Path(sys.argv[5]), sys.argv[6], Path(sys.argv[7])
    pairs = load_image_pairs(
        step4_models._load_splits(step4_models.RunArgs(str(repo), name, str(checkpoints), data_dir, "cpu"), run, v1)["test"].records(),
        run.dataset_manifest(), descriptor)[:N_PHOTOS]
    ids = [pair.id for pair in pairs]
    main_parts = []
    for model in MAIN:
        maps, meta = T.read_maps(directory, model)
        rows = {pid: i for i, pid in enumerate(meta["inputs"]["photo_ids"])}
        main_parts.append(share({m: maps[m][[rows[pid] for pid in ids]] for m in T.METHODS}, ids))
        print(f"{name}: main {model}", flush=True)
    cfg, ig_steps = TrainConfig.from_prereg(v1), ig_steps_from_pilot(run, v1)
    control_parts = []
    only = os.environ.get("NC_MODELS")  # e.g. "102,103": split the slow control models over jobs; parts are merged by nosc_summary.py
    for job in step4_models.plan(run, ModelRole.NEGATIVE_CONTROL):
        if only and job.model_id.rsplit("-", 1)[1] not in only.split(","):
            continue
        with _Deterministic():
            rankings = generate_rankings(trained_weights(job, cfg, checkpoints), cfg, "cpu", pairs, list(T.METHODS), ig_steps, v1)
        control_parts.append(share({item.name: item.maps for item in rankings}, ids))
        print(f"{name}: negative control {job.model_id}", flush=True)
    result = {"run": name, "alpha": float(v2["alpha"]), "watermark_pixels": int(mask.sum()), "ks": list(ks), "n_photos": len(ids),
              "main_models": MAIN, "negative_control_models": len(control_parts), "ig_steps": ig_steps,
              "main": merge(main_parts), "negative_control": merge(control_parts)}
else:
    out = Path(sys.argv[5])
    actual = actual_labels(run).by_scale[1.0]
    manifests = {T.CF: json.loads((directory / paths.COUNTERFACTUAL_MANIFEST).read_bytes()),
                 "actual": json.loads((directory / paths.ACTUAL_MANIFEST).read_bytes())}
    scores, _ = T.load_inputs(run, directory, MAIN, v1, descriptor, {"A": ks}, actual, manifests)
    flips = {}
    for k in ks:
        try:
            t2 = T.t2(scores, actual, (k,))
            flips[str(k)] = {"directions": t2["directions"], "margins": t2["margins"], "reversed_pairs": t2["reversed_pairs"]}
        except (ValueError, KeyError, ZeroDivisionError) as exc:
            flips[str(k)] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"{name}: k={k} reversed={flips[str(k)].get('reversed_pairs')}", flush=True)
    result = {"run": name, "alpha": float(v2["alpha"]), "ks": list(ks), "main_models": MAIN, "flips": flips}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
print("wrote", out)
