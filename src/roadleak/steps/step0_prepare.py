"""Prepare the data and registration records for one ROAD experiment run."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

from roadleak import data
from roadleak.paths import (
    DATASET_MANIFEST,
    DELTA_LOCK_TAG,
    PREREG_FILE,
    PREREG_V1_TAG,
    PREREG_V2_TAG,
    REGISTRATION,
)
from roadleak.provenance.gitio import git, git_ok
from roadleak.provenance.prereg import Prereg
from roadleak.provenance.run import Run, RunError
from roadleak.types import sha_bytes

SUMMARY = "step0.json"


def write_record(run: Run, name: str, record: dict) -> None:
    body = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    if run.exists(name):
        if run.read(name) != body:
            raise RunError(f"{run.rel(name)} differs from this preparation; use a new run name.")
        return
    run.write_once(name, body)


def prepare(repo: Path, name: str, data_dir: Path) -> dict:
    repo = repo.resolve()
    if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) is None:
        raise ValueError("Run names use letters, digits, underscores and hyphens.")
    if Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != repo:
        raise ValueError("--repo must be the project repository root.")
    commit = git(repo, "rev-parse", "HEAD").decode().strip()
    run_dir = repo / "out" / name
    if run_dir.resolve() != run_dir:
        raise ValueError(f"Run directory resolves to a different path: {run_dir}")

    tags = {tag: f"runs/{name}/{tag}" for tag in (PREREG_V1_TAG, PREREG_V2_TAG, DELTA_LOCK_TAG)}
    for ref in tags.values():
        if git_ok(repo, "show-ref", "--verify", "--quiet", f"refs/tags/{ref}"):
            raise RunError(f"Tag {ref} already exists; preparation cannot change a registered run.")

    config_bytes = (repo / PREREG_FILE).read_bytes()
    prereg = Prereg.from_bytes(config_bytes, "working copy")
    entries = yaml.safe_load(config_bytes)
    pending = {}
    for key, entry in entries.items():
        if entry["value"] is None and key != "dataset_manifest_sha256":
            if entry["step"] not in (1, 2, 3, 4, 5, 6, 7, 8, 9):
                raise ValueError(f"Set {key} in {PREREG_FILE} before preparing Step 0.")
            pending[key] = entry["step"]

    dataset = prereg["dataset"]
    if dataset["name"] != "CIFAR-10" or dataset["stratified"] is not True:
        raise ValueError("Only stratified CIFAR-10 splits are supported.")
    target = int(prereg["target_class"])
    if not 0 <= target < data.N_CLASSES:
        raise ValueError(f"Invalid CIFAR-10 target class: {target}")
    data_dir = data_dir.resolve()
    if not data_dir.is_dir():
        raise ValueError(f"CIFAR-10 data directory does not exist: {data_dir}")
    print(f"Reading CIFAR-10 from {data_dir}", flush=True)
    splits = data.build_splits(
        *data.load_cifar10(str(data_dir)),
        target=target,
        n_train=int(dataset["train"]),
        n_validation=int(dataset["validation"]),
        split_seed=int(dataset["split_seed"]),
    )
    manifest = {}
    for split in splits.values():
        manifest.update(data.dataset_manifest(split))
    counts = {key: len(split.ids) for key, split in splits.items()}
    if len(manifest) != sum(counts.values()):
        raise ValueError("The dataset splits contain overlapping image IDs.")

    run = Run(repo, name)
    write_record(run, REGISTRATION, tags)
    if run.exists(DATASET_MANIFEST):
        saved = run.dataset_manifest()
        if saved.entries != manifest:
            raise RunError(f"{run.rel(DATASET_MANIFEST)} differs from this dataset; use a new run name.")
        digest = saved.sha256
    else:
        digest = data.write_dataset_manifest(run, manifest)
    registered_digest = entries["dataset_manifest_sha256"]["value"]
    if registered_digest is not None and registered_digest != digest:
        raise RunError(f"{PREREG_FILE} refers to a different dataset manifest. Check the run and data settings.")

    summary = {
        "run": name,
        "code_commit": commit,
        "tracked_code_changes": git(
            repo, "status", "--porcelain", "--", "src", "pyproject.toml", "uv.lock"
        ).decode().splitlines(),
        "prereg_sha256": sha_bytes(config_bytes),
        "dataset_manifest_sha256": digest,
        "split_counts": counts,
        "split_seed": int(dataset["split_seed"]),
        "target_class": target,
        "pending_settings": pending,
        "prereg_v1_tag": run.tag_ref(PREREG_V1_TAG),
    }
    write_record(run, SUMMARY, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Project repository root (default: current folder).")
    parser.add_argument("--run", required=True, help="Name of the run under out/.")
    parser.add_argument("--data-dir", required=True, type=Path, help="Parent of the extracted CIFAR-10 directory.")
    args = parser.parse_args()
    try:
        result = prepare(args.repo, args.run, args.data_dir)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"Step 0 preparation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Step 0 prepared: out/{args.run}")
    print(f"Split counts: {result['split_counts']}")
    print(f"Dataset manifest SHA-256: {result['dataset_manifest_sha256']}")
    digest = result["dataset_manifest_sha256"]
    print(f"For prereg-v1, set this entry in {PREREG_FILE} after reviewing the output:")
    print(f"dataset_manifest_sha256: {{value: {digest}, status: decided, step: 0}}")
    print(f"Commit the run records with the config, then create the {result['prereg_v1_tag']} tag.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
