"""Measure watermark leakage on the Step 0 validation split without a model."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

from roadleak import data, paths
from roadleak.attribution.methods import random_ranking
from roadleak.attribution.model_free import (
    partially_covered_k,
    shortcut_area,
    shortcut_first_map,
    shortcut_neighbor_first_map,
)
from roadleak.imputation import leaked_part_size
from roadleak.provenance.gitio import git, git_ok, show
from roadleak.provenance.run import Run, RunError
from roadleak.types import (
    ImagePair,
    ShortcutDescriptor,
    erased_count,
    erased_region,
    load_image_pairs,
    sha_bytes,
)

N_PHOTOS = 200
MIN_EXPOSURE_KS = 10
CORNERS = {
    "bottom_right": "br", "bottom_left": "bl", "top_right": "tr",
    "top_left": "tl", "center": "center",
}


def ranking_report(
    pairs: tuple[ImagePair, ...],
    attrs: np.ndarray,
    area: np.ndarray,
    ks: tuple[int, ...],
    *,
    sigma: float,
    min_ratio: float,
    tie_seed: int,
) -> dict:
    maps = np.broadcast_to(attrs, (len(pairs), area.size))
    area_size = int(area.sum())
    channels = pairs[0].clean.shape[0]
    exposed, per_k = [], {}
    for k in ks:
        ratios, coverage = [], []
        n_erased = erased_count(k, area.size)
        for pair, attr in zip(pairs, maps, strict=True):
            idx = erased_region(attr, k, tie_seed, pair.id).idx
            n_patch_erased = int(area[idx].sum())
            coverage.append(n_patch_erased / area_size)
            # With the entire patch erased, the kept pixels have zero watermark difference.
            ratio = 0.0 if n_patch_erased == area_size else leaked_part_size(pair, idx, sigma)
            ratios.append(ratio)
        mean_ratio = float(np.mean(ratios))
        if not np.isfinite(mean_ratio):
            raise RunError(f"NLI returned a non-finite leakage ratio at k={k}.")
        if mean_ratio >= min_ratio:
            exposed.append(k)
        per_k[k] = {
            "mean_coverage": float(np.mean(coverage)),
            "mean_leak_to_noise": mean_ratio,
            "mean_leaked_l2": mean_ratio * sigma * float(np.sqrt(channels * n_erased)),
        }
    return {"n_exposure": len(exposed), "exposure_ks": exposed, "per_k": per_k}


def measure(repo: Path, name: str, data_dir: Path, alpha: float | None = None) -> dict:
    repo = repo.resolve()
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) is None:
        raise ValueError("Run names use letters, digits, underscores and hyphens.")
    if Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != repo:
        raise ValueError("--repo must be the project repository root.")
    run_dir = repo / "out" / name
    if run_dir.resolve() != run_dir or not (run_dir / "step0.json").is_file():
        raise RunError(f"Prepare {run_dir} with Step 0 first.")

    run = Run(repo, name)
    step0 = json.loads(run.read("step0.json"))
    tag = run.tag_ref(paths.PREREG_V1_TAG)
    if git_ok(repo, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"):
        sealed = run.preregistered()
        config = show(repo, tag, paths.PREREG_FILE)
        prereg = sealed.prereg_at(paths.PREREG_V1_TAG)
        manifest = sealed.dataset_manifest()
    else:
        config = (repo / paths.PREREG_FILE).read_bytes()
        if sha_bytes(config) != step0["prereg_sha256"]:
            raise RunError("The settings changed after Step 0. Prepare a new run with those settings.")
        prereg = run.prereg_working()
        manifest = run.dataset_manifest()
    if manifest.sha256 != step0["dataset_manifest_sha256"]:
        raise RunError("The dataset manifest does not match Step 0.")

    # Step 2 checks the size in the Step 0 settings. The final size belongs to prereg-v2.
    planned_size = int(yaml.safe_load(config)["watermark_size"]["value"])
    sizes = tuple(int(size) for size in prereg["watermark_size_candidates"])
    if planned_size not in sizes:
        raise ValueError("The planned watermark size must appear in watermark_size_candidates.")
    candidates = tuple(float(value) for value in prereg["alpha_candidates"])
    alpha = min(candidates) if alpha is None else alpha
    if alpha not in candidates or not 0 < alpha <= 1:
        raise ValueError(f"Step 2 alpha must be a positive candidate from {candidates}.")
    watermark = prereg["watermark"]
    if watermark["blend"] != "alpha":
        raise ValueError("Step 2 requires an alpha-blended watermark.")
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
    if len(pool) < N_PHOTOS:
        raise RunError(f"Need {N_PHOTOS} target-class validation photos, found {len(pool)}.")
    chosen = np.random.default_rng(sample_seed).choice(pool, size=N_PHOTOS, replace=False)
    records = {int(validation.ids[i]): (int(validation.labels[i]), validation.images[i]) for i in chosen}
    _, height, width = validation.images.shape[1:]
    random_maps = random_ranking(N_PHOTOS, height * width, tie_seed)
    inputs = {
        "dataset_manifest_sha256": manifest.sha256,
        "prereg_sha256": sha_bytes(config),
        "entrypoint_sha256": sha_bytes(Path(__file__).read_bytes()),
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
        if git_ok(repo, "cat-file", "-e", f"HEAD:{rel}") and body != show(repo, "HEAD", rel):
            raise RunError(f"{rel} differs from HEAD.")
        previous = json.loads(body)
        if previous["inputs"] != inputs:
            raise RunError(f"{rel} was recorded with different inputs. Prepare a new run.")
        return previous
    if run.written(paths.EXPOSURE):
        raise RunError(f"{run.rel(paths.EXPOSURE)} is tracked but missing.")

    results = {}
    for size in sizes:
        descriptor = ShortcutDescriptor(
            size=size, alpha=alpha, color=tuple(watermark["color"]), corner=CORNERS[watermark["position"]],
        )
        area = shortcut_area(descriptor, height, width)
        partial = partially_covered_k(tuple(range(1, 100)), descriptor, height * width)
        if not set(partial).issubset(ks):
            raise ValueError(f"ks must include all 1% grid points that partially erase the {size}x{size} watermark.")
        pairs = load_image_pairs(records, manifest, descriptor)
        rankings = {
            "shortcut_first": shortcut_first_map(descriptor, height, width),
            "shortcut_neighbor_first": shortcut_neighbor_first_map(descriptor, height, width),
            "random": random_maps,
        }
        summaries = {}
        for ranking, attrs in rankings.items():
            print(f"Measuring {size}x{size}, alpha={alpha:g}, {ranking} ({N_PHOTOS} photos)", flush=True)
            summaries[ranking] = ranking_report(
                pairs, attrs, area, ks, sigma=sigma, min_ratio=min_ratio, tie_seed=tie_seed,
            )
        results[str(size)] = {
            "watermark": descriptor.as_json(),
            "n_partially_covered_ks": len(partial),
            "partially_covered_ks": list(partial),
            "rankings": summaries,
        }
    count = results[str(planned_size)]["rankings"]["shortcut_first"]["n_exposure"]
    report = {
        "inputs": inputs,
        "code_commit": git(repo, "rev-parse", "HEAD").decode().strip(),
        "sizes": results,
        "planned_size_meets_minimum": count >= MIN_EXPOSURE_KS,
    }
    run.write_once(paths.EXPOSURE, (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Project repository root.")
    parser.add_argument("--run", required=True, help="Run name from Step 0.")
    parser.add_argument("--data-dir", required=True, type=Path, help="CIFAR-10 cache directory.")
    parser.add_argument("--alpha", type=float, help="Alpha candidate to check. Defaults to the smallest candidate.")
    args = parser.parse_args()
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
