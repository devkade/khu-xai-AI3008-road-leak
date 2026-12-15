"""Model-free checker preflight on validation photos, before any new model is trained.

Geometric rankings erase the same number of watermark pixels. Learned-method R and
probability predictions are separately registered by step5_predict before delta-lock.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from roadleak import layouts
from roadleak.attribution.model_free import watermark_order
from roadleak.data import (
    load_cifar10,
    stratified_split,
    to_float64,
    write_dataset_manifest,
)
from roadleak.imputation import restored_share_batch
from roadleak.provenance.run import Run
from roadleak.types import (
    ShortcutDescriptor,
    erased_region,
    load_image_pairs,
    sha_array,
    sha_bytes,
    shortcut_mask,
)


def geometric_map(name: str, descriptor: ShortcutDescriptor, seed: int) -> np.ndarray:
    area = np.flatnonzero(shortcut_mask(descriptor, 32, 32))
    values = np.zeros(1024, dtype=np.float64)
    if name in ("rows", "lattice"):
        order = watermark_order(f"wm_{name}", descriptor)
        values[order] = np.arange(len(order), 0, -1)
    else:
        rng = np.random.default_rng(seed)
        draw = (rng.random((4, 4)).repeat(8, 0).repeat(8, 1).ravel()
                if name == "block_random" else rng.random(1024))
        values[area] = 1.0 + draw[area]
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--run", default="checker-pretrain")
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()
    campaign_path = args.repo / "configs/checker-cam.yaml"
    campaign = yaml.safe_load(campaign_path.read_text())
    base = yaml.safe_load((args.repo / "configs/prereg.yaml").read_text())
    settings = campaign["geometry"]
    train, labels, _, _ = load_cifar10(args.data_dir)
    dataset = base["dataset"]["value"]
    _, val_idx = stratified_split(labels, n_validation_per_class=dataset["validation"] // 10,
                                  seed=dataset["split_seed"])
    chosen = np.flatnonzero(labels[val_idx] == base["target_class"]["value"])[:settings["validation_photos"]]
    if len(chosen) != settings["validation_photos"]:
        raise ValueError("not enough registered target-class validation photos")
    images = to_float64(train[val_idx[chosen]])
    records = {50_000 + int(i): (int(labels[val_idx[i]]), image)
               for i, image in zip(chosen, images, strict=True)}
    run = Run(args.repo, args.run)
    write_dataset_manifest(run, {i: sha_array(image) for i, (_, image) in records.items()})
    manifest = run.dataset_manifest()
    relation = base["generalization_relation"]["value"]
    rows = []
    for k_colors, palette in campaign["palettes"].items():
        for layout in (*campaign["stage1"], *campaign["stage2"]):
            pieces = () if layout == "block" else layouts.LAYOUTS[layout]()
            descriptor = ShortcutDescriptor(12, campaign["alpha"], tuple(palette[0]), pieces=pieces,
                                            pattern="checker", palette=tuple(tuple(rgb) for rgb in palette))
            pairs = list(load_image_pairs(records, manifest, descriptor))
            area = np.flatnonzero(shortcut_mask(descriptor, 32, 32))
            for ranking in settings["rankings"]:
                attr = geometric_map(ranking, descriptor, settings["ranking_seed"])
                for k in settings["k_values"]:
                    idx = erased_region(attr, k, settings["ranking_seed"], 0).idx
                    shares = restored_share_batch(pairs, idx, area)
                    if any(value is None for value in shares):
                        raise ValueError("geometric ranking did not partly erase the watermark signal")
                    mean = float(np.asarray(shares, dtype=np.float64).mean())
                    rows.append({"colors": k_colors, "layout": layout, "ranking": ranking, "k": k,
                                 "photos": len(pairs), "restored_share": mean,
                                 "predicted_response_over_room": relation["intercept"] + relation["slope"] * mean})
            print(f"geometry done: K={k_colors}, layout={layout}", flush=True)
    table = pd.DataFrame(rows)
    stream = io.StringIO()
    table.to_csv(stream, index=False)
    csv = stream.getvalue().encode()
    run.write_once("geometry.csv", csv)
    record = {"run": run.name, "phase": "before-training", "model_used": False,
              "scope": "fixed geometric watermark-only erasures; learned-method predictions follow Step 5",
              "hypothesis": "more colors brings restored share closer to zero; retain failures without reselection",
              "alpha": campaign["alpha"], "relation": relation,
              "campaign_sha256": sha_bytes(campaign_path.read_bytes()), "geometry_sha256": sha_bytes(csv),
              "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.repo, text=True).strip(),
              "validation_train_indices": val_idx[chosen].tolist(), "photo_ids": list(records),
              "means": table.groupby(["colors", "layout", "ranking"], sort=True).restored_share.mean()
                  .rename("restored_share").reset_index().to_dict("records")}
    run.write_once("geometry.json", (json.dumps(record, indent=2, sort_keys=True) + "\n").encode())
    print(table.groupby(["colors", "layout"], sort=True).restored_share.mean().to_string(), flush=True)


if __name__ == "__main__":
    main()
