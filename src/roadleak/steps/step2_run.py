"""Measure watermark leakage on the Step 0 validation split without a model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from roadleak import data, paths
from roadleak.attribution.methods import random_ranking
from roadleak.attribution.model_free import (
    partially_covered_k,
    shortcut_first_map,
    shortcut_neighbor_first_map,
)
from roadleak.provenance.gitio import git, show_if_present
from roadleak.provenance.record import recorded
from roadleak.provenance.run import Run, RunError
from roadleak.steps import step2_exposure
from roadleak.steps.early_run import prepared_run, watermark_descriptor
from roadleak.types import (
    load_image_pairs,
)

MIN_EXPOSURE_KS = step2_exposure.MIN_EXPOSURE_KS


def measure(repo: Path, name: str, data_dir: Path, alpha: float | None = None) -> dict:
    run, step0, prereg, manifest, settings = prepared_run(repo, name, Run)
    repo = run.repo

    # Step 2 checks the size in the Step 0 settings. The final size belongs to prereg-v2.
    planned_size = int(settings["watermark_size"]["value"])
    sizes = tuple(int(size) for size in prereg["watermark_size_candidates"])
    if planned_size not in sizes:
        raise ValueError("The planned watermark size must appear in watermark_size_candidates.")
    candidates = tuple(float(value) for value in prereg["alpha_candidates"])
    alpha = min(candidates) if alpha is None else alpha
    if alpha not in candidates or not 0 < alpha <= 1:
        raise ValueError(f"Step 2 alpha must be a positive candidate from {candidates}.")
    ks = tuple(int(k) for k in prereg["ks"])
    sigma = float(prereg["sigma"])
    min_ratio = float(prereg["exposure_min_ratio"])
    tie_seed = int(prereg["tie_seed"])
    if tuple(sorted(set(ks))) != ks or not ks or not 1 <= ks[0] <= ks[-1] <= 99:
        raise ValueError("ks must be unique, increasing percentages within 1–99.")
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(min_ratio) or min_ratio < 0:
        raise ValueError("sigma must be positive and exposure_min_ratio non-negative. Both must be finite.")

    dataset = prereg["dataset"]
    target = int(prereg["target_class"])
    sample_seed = int(dataset["split_seed"])
    data_dir = data_dir.resolve()
    print(f"Reading CIFAR-10 from {data_dir}", flush=True)
    validation = data.build_splits(
        *data.load_cifar10(str(data_dir)),
        target=target,
        n_train=int(dataset["train"]),
        n_validation=int(dataset["validation"]),
        split_seed=sample_seed,
    )["validation"]
    pool = np.flatnonzero(validation.labels == target)
    n_photos = step2_exposure.VALIDATION_PHOTOS
    if len(pool) < n_photos:
        raise RunError(f"Need {n_photos} target-class validation photos, found {len(pool)}.")
    chosen = np.random.default_rng(sample_seed).choice(pool, size=n_photos, replace=False)
    records = {int(validation.ids[i]): (int(validation.labels[i]), validation.images[i]) for i in chosen}
    _, height, width = validation.images.shape[1:]
    random_maps = random_ranking(n_photos, height * width, tie_seed)
    inputs = {
        "dataset_manifest_sha256": manifest.sha256,
        "prereg_sha256": step0["prereg_sha256"],
        "code_sha256": step0["code_sha256"],
        "split": "validation",
        "target_class": target,
        "photo_ids": sorted(records),
        "sample_seed": sample_seed,
        "tie_seed": tie_seed,
        "random_ranking_seed": tie_seed,
        "alpha": alpha,
        "planned_size": planned_size,
        "sizes": list(sizes),
        "ks": list(ks),
        "sigma": sigma,
        "min_ratio": min_ratio,
        "min_exposure_ks": MIN_EXPOSURE_KS,
    }
    if run.exists(paths.EXPOSURE):
        body = run.read(paths.EXPOSURE)
        rel = run.rel(paths.EXPOSURE)
        if (committed := show_if_present(repo, "HEAD", rel)) is not None and body != committed:
            raise RunError(f"{rel} differs from HEAD.")
        previous = json.loads(body)
        if previous["inputs"] != inputs:
            raise RunError(f"{rel} was recorded with different inputs. Prepare a new run.")
        return previous
    if run.written(paths.EXPOSURE):
        raise RunError(f"{run.rel(paths.EXPOSURE)} is tracked but missing.")

    results = {}
    for size in sizes:
        descriptor = watermark_descriptor(prereg, size, alpha)
        partial = partially_covered_k(tuple(range(1, 100)), descriptor, height * width)
        if not set(partial).issubset(ks):
            raise ValueError(f"ks must include all 1% grid points that partially erase the {size}x{size} watermark.")
        pairs = load_image_pairs(records, manifest, descriptor)
        rankings = {
            "shortcut_first": shortcut_first_map(descriptor, height, width),
            "shortcut_neighbor_first": shortcut_neighbor_first_map(descriptor, height, width),
            "random": random_maps,
        }
        print(f"Measuring {size}x{size}, alpha={alpha:g} ({n_photos} photos)", flush=True)
        summaries = step2_exposure.exposure_summary(
            pairs, rankings, ks, descriptor, sigma=sigma, min_ratio=min_ratio, tie_seed=tie_seed,
        )
        results[str(size)] = {
            "watermark": descriptor.as_json(),
            "n_partially_covered_ks": len(partial),
            "partially_covered_ks": list(partial),
            "rankings": summaries,
        }
    planned = results[str(planned_size)]["rankings"]
    exposed = {name: set(summary["exposure_ks"]) for name, summary in planned.items()}
    count = planned["shortcut_first"]["n_exposure"]
    report = {
        "inputs": inputs,
        "code_commit": git(repo, "rev-parse", "HEAD").decode().strip(),
        "sizes": results,
        "exposure": {name: {k: k in selected for k in ks} for name, selected in exposed.items()},
        "planned_size_meets_minimum": count >= MIN_EXPOSURE_KS,
    }
    run.write_once(paths.EXPOSURE, (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Project repository root.")
    parser.add_argument("--run", required=True, help="Run name from Step 0.")
    parser.add_argument("--data-dir", "--data-root", required=True, type=Path, help="CIFAR-10 cache directory.")
    parser.add_argument("--alpha", type=float, help="Alpha candidate to check. Defaults to the smallest candidate.")
    args = parser.parse_args(argv)
    return recorded(args.repo, args.run, "step2", argv, lambda _record: _run(args, parser))


def _run(args, parser):
    try:
        report = measure(args.repo, args.run, args.data_dir, args.alpha)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"Step 2 failed: {exc}", file=sys.stderr)
        return 1

    inputs = report["inputs"]
    print(f"Step 2 saved: {args.repo.resolve() / 'out' / args.run / paths.EXPOSURE}")
    for size in inputs["sizes"]:
        rankings = report["sizes"][str(size)]["rankings"]
        counts = ", ".join(f"{name}={summary['n_exposure']}" for name, summary in rankings.items())
        print(f"{size}x{size} exposure k counts: {counts}")
    state = "met" if report["planned_size_meets_minimum"] else "not met"
    size = inputs["planned_size"]
    print(f"Planned {size}x{size} criterion (>={MIN_EXPOSURE_KS} shortcut-first k): {state}")
    return 0 if report["planned_size_meets_minimum"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
