"""T3 채움 없는 기준 (reports/t3/criteria.md 2절): the ladder's erased pixels of the shortcut image get the clean image's
original values (no NLI, no noise), and the model's prediction is recorded per (model, ranking, photo, k).

The ladder maps are rebuilt with `model_free.ladder_maps`, the same function Step 5 stores, and checked against the
maps Step 5 stored when they exist. No actual imputation is built here: the fill uses only the clean image.

Usage: t3_nofill.py --repo <run clone> --run <run> --data-dir <cifar dir> --checkpoints <cited checkpoints>
                    --out <out.npz> [--device cpu] [--model <id>]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from roadleak import paths
from roadleak.attribution.model_free import LADDER, ladder_maps
from roadleak.steps import step4_models
from roadleak.steps.step6_run import registered_run
from roadleak.training import TrainConfig, _normalize, network
from roadleak.types import ModelRole, erased_region, load_image_pairs

PAPER_KS = (10, 20, 30, 40, 50, 70, 90)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("--repo", "--run", "--data-dir", "--checkpoints", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", help="score only this model id (one CPU job per model)")
    args = parser.parse_args()
    repo = Path(args.repo)
    run = registered_run(repo, args.run)
    v1, v2 = run.prereg_at(paths.PREREG_V1_TAG), run.prereg_at(paths.PREREG_V2_TAG)
    if tuple(v1["ladder_rankings"]) != LADDER:
        raise SystemExit(f"{args.run} does not register the ladder")
    descriptor = step4_models._shortcut(v1, int(v2["watermark_size"]), float(v2["alpha"]))
    cfg = TrainConfig.from_prereg(v1)
    run_args = step4_models.RunArgs(str(repo), args.run, "", args.data_dir, "cpu")
    pairs = load_image_pairs(step4_models._load_splits(run_args, run, v1)["test"].records(), run.dataset_manifest(),
                             descriptor)
    summary = [int(k) for k in v2["summary_range_ks"]]
    ks = sorted(set(summary) | set(PAPER_KS))
    tie = int(v1["tie_seed"])
    pair_ids = np.array([p.id for p in pairs])
    labels = np.array([p.label for p in pairs])
    maps = {name: ladder_maps(name, descriptor, pair_ids, tie) for name in LADDER}
    jobs = [job for role in (ModelRole.MAIN, ModelRole.NEGATIVE_CONTROL) for job in step4_models.plan(run, role)
            if args.model is None or job.model_id == args.model]
    if not jobs:
        raise SystemExit(f"no planned model {args.model}")
    print(f"{args.run}: {len(jobs)} models, {len(pairs)} photos, ks {ks}, device {args.device}", flush=True)
    correct = np.zeros((len(jobs), len(LADDER), len(pairs), len(ks)), dtype=bool)
    shape = pairs[0].clean.shape
    t0 = time.time()
    for mi, job in enumerate(jobs):
        stored = run.dir / "maps" / f"{job.model_id}.npz"
        if stored.exists():
            with np.load(stored, allow_pickle=False) as archive:
                for name in LADDER:
                    if not np.array_equal(archive[name], maps[name]):
                        raise SystemExit(f"{job.model_id}/{name}: rebuilt ladder map differs from Step 5's")
        net = network((Path(args.checkpoints) / job.model_id / "weights.pt").read_bytes(), args.device)
        net.eval()
        for ri, name in enumerate(LADDER):
            batch = np.empty((len(pairs) * len(ks), *shape), dtype=np.float32)
            for pi, pair in enumerate(pairs):
                c = shape[0]
                for ki, k in enumerate(ks):
                    idx = erased_region(maps[name][pi], k, tie, pair.id).idx
                    z = pair.shortcut.reshape(c, -1).copy()
                    z[:, idx] = pair.clean.reshape(c, -1)[:, idx]
                    batch[pi * len(ks) + ki] = z.reshape(shape)
            preds = []
            with torch.no_grad():
                for i in range(0, len(batch), 1000):
                    x = _normalize(torch.from_numpy(batch[i:i + 1000]).to(args.device), cfg)
                    preds.append(net(x).argmax(1).cpu().numpy())
            correct[mi, ri] = np.concatenate(preds).reshape(len(pairs), len(ks)) == labels[:, None]
        print(f"{job.model_id} ({job.role.value}) {time.time() - t0:.0f}s: " +
              " ".join(f"{n}:{correct[mi, j].mean():.3f}" for j, n in enumerate(LADDER)), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, run=args.run, models=np.array([j.model_id for j in jobs]),
                        roles=np.array([j.role.value for j in jobs]), rankings=np.array(LADDER), ks=np.array(ks),
                        summary_ks=np.array(summary), photo_ids=pair_ids, correct=correct,
                        meta=json.dumps({"fill": "clean original values on the erased pixels, no NLI, no noise"}))
    print("wrote", out)


if __name__ == "__main__":
    main()
