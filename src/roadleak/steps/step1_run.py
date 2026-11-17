"""Compare the experiment's pixel filling with a checkout of the official ROAD code."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from roadleak import data
from roadleak.attribution.model_free import (
    shortcut_first_map,
    shortcut_neighbor_first_map,
)
from roadleak.provenance.gitio import git, git_ok, show
from roadleak.provenance.record import recorded
from roadleak.provenance.run import Run, RunError
from roadleak.steps.early_run import STEP1_INPUTS, prepared_run, watermark_descriptor
from roadleak.steps.step1_checks import (
    load_reference,
    official_compare_done,
    run_checks,
)
from roadleak.types import (
    erased_count,
    erased_region,
    load_image_pairs,
)


class CheckRun(Run):
    def write_once(self, name: str, body: bytes) -> Path:
        if self.exists(name):
            rel = self.rel(name)
            if self.read(name) != body or (
                git_ok(self.repo, "cat-file", "-e", f"HEAD:{rel}")
                and show(self.repo, "HEAD", rel) != body
            ):
                raise RunError(f"{rel} already contains different data. Use a new run.")
            return self.dir / name
        return super().write_once(name, body)


def check_fill(repo: Path, name: str, data_dir: Path, reference_dir: Path) -> dict[str, object]:
    run, _, prereg, manifest, settings = prepared_run(repo, name, CheckRun)

    reference_dir = reference_dir.resolve()
    source_path = "road/imputations.py"
    if not (reference_dir / source_path).is_file():
        raise RunError(f"Missing {reference_dir / source_path}. Use the official ROAD checkout.")
    origin = git(reference_dir, "remote", "get-url", "origin").decode().strip().removesuffix(".git")
    if origin not in {"https://github.com/tleemann/road_evaluation", "git@github.com:tleemann/road_evaluation"}:
        raise RunError("The reference checkout must have tleemann/road_evaluation as its origin.")
    source = (reference_dir / source_path).read_bytes()
    if source.replace(b"\r\n", b"\n") != show(reference_dir, "HEAD", source_path):
        raise RunError(f"The official checkout has uncommitted changes in {source_path}.")
    reference = load_reference(str(reference_dir))

    descriptor = watermark_descriptor(prereg, int(settings["watermark_size"]["value"]),
                                     min(float(value) for value in prereg["alpha_candidates"]))
    dataset = prereg["dataset"]
    splits = data.build_splits(
        *data.load_cifar10(str(data_dir.resolve())),
        target=int(prereg["target_class"]),
        n_train=int(dataset["train"]),
        n_validation=int(dataset["validation"]),
        split_seed=int(dataset["split_seed"]),
    )
    validation = splits["validation"]
    candidates = np.flatnonzero(validation.labels == int(prereg["target_class"]))
    if len(candidates) < 3:
        raise ValueError("Step 1 needs at least three validation photos of the target class.")
    rng = np.random.default_rng(int(dataset["split_seed"]))
    chosen = rng.choice(candidates, size=3, replace=False)
    records = {int(validation.ids[i]): (int(validation.labels[i]), validation.images[i]) for i in chosen}
    pairs = load_image_pairs(records, manifest, descriptor)

    ks = tuple(prereg["ks"])
    check_ks = (ks[0], ks[len(ks) // 2], ks[-1])
    checked_pairs, regions, cases = [], [], []
    for pair in pairs:
        height, width = pair.clean.shape[-2:]
        pixel_count = height * width
        rankings = {
            "shortcut_first": shortcut_first_map(descriptor, height, width),
            "shortcut_neighbor_first": shortcut_neighbor_first_map(descriptor, height, width),
            "random": rng.random(pixel_count),
        }
        for ranking, importance in rankings.items():
            for k in check_ks:
                idx = erased_region(importance, k, int(prereg["tie_seed"]), pair.id).idx
                if (len(idx) != erased_count(k, pixel_count) or not 0 < len(idx) < pixel_count
                        or len(np.unique(idx)) != len(idx) or idx.min() < 0 or idx.max() >= pixel_count):
                    raise RunError(f"Unexpected count of erased pixels for photo {pair.id}, k={k}.")
                checked_pairs.append(pair)
                regions.append(idx)
                cases.append({"photo_id": pair.id, "ranking": ranking, "k": k, "n_erased": len(idx)})
    inputs = {
        "watermark": descriptor.as_json(),
        "reference_commit": reference.commit,
        "dataset_manifest_sha256": manifest.sha256,
        "cases": cases,
    }
    run.write_once(STEP1_INPUTS, (json.dumps(inputs, indent=2, sort_keys=True) + "\n").encode())

    report = run_checks(run, checked_pairs, regions, reference=reference)
    if not (
        0 <= report["identity_gap"] < 1e-9
        and report["zero_leak_gap"] == 0
        and 0 <= report["reference_gap"] < 1e-6
        and official_compare_done(run)
    ):
        raise RunError("Step 1 did not satisfy the identity, zero-leak, and official comparison checks.")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Project repository root.")
    parser.add_argument("--run", required=True, help="The same run name used in Step 0.")
    parser.add_argument("--data-dir", "--data-root", required=True, type=Path, help="CIFAR-10 cache directory.")
    parser.add_argument("--reference", type=Path, default=os.environ.get("ROAD_REFERENCE"),
                        help="Official ROAD checkout, or set ROAD_REFERENCE.")
    args = parser.parse_args(argv)
    return recorded(args.repo, args.run, "step1", argv, lambda _record: _run(args, parser))


def _run(args, parser):
    if args.reference is None:
        parser.error("provide --reference or set ROAD_REFERENCE to the official ROAD checkout")
    try:
        report = check_fill(args.repo, args.run, args.data_dir, args.reference)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"Step 1 failed: {exc}", file=sys.stderr)
        return 1
    print(f"Step 1 passed: out/{args.run}/checks")
    print(f"Checked {report['n_pairs']} photo/mask combinations.")
    print(f"Identity gap: {report['identity_gap']:.2e}")
    print(f"Zero-leak gap: {report['zero_leak_gap']:.2e}")
    print(f"Official ROAD comparison gap: {report['reference_gap']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
