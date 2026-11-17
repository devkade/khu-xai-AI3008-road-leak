"""Prepare the data and registration records for one ROAD experiment run."""

from __future__ import annotations

import argparse
import json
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
from roadleak.provenance.gitio import git, git_ok, show
from roadleak.provenance.prereg import Prereg
from roadleak.provenance.record import recorded
from roadleak.provenance.run import Run, RunError
from roadleak.steps.early_run import (
    STEP0,
    check_preparation,
    code_sha256,
    require_clean_inputs,
    run_location,
    settings_sha256,
)
from roadleak.types import sha_bytes

SUMMARY = STEP0


def write_record(run: Run, name: str, record: dict) -> None:
    body = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    if run.exists(name):
        if run.read(name) != body:
            raise RunError(f"{run.rel(name)} differs from this preparation; use a new run name.")
        return
    run.write_once(name, body)


def prepare(repo: Path, name: str, data_dir: Path) -> dict:
    repo, _ = run_location(repo, name)
    require_clean_inputs(repo, name)
    commit = git(repo, "rev-parse", "HEAD").decode().strip()
    tags = {tag: f"runs/{name}/{tag}" for tag in (PREREG_V1_TAG, PREREG_V2_TAG, DELTA_LOCK_TAG)}
    registered = git_ok(repo, "show-ref", "--verify", "--quiet", f"refs/tags/{tags[PREREG_V1_TAG]}")
    config_bytes = show(repo, tags[PREREG_V1_TAG], PREREG_FILE) if registered else (repo / PREREG_FILE).read_bytes()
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
    if registered and not run.exists(SUMMARY):
        raise RunError(f"Registered run {name} is missing {SUMMARY}.")
    if run.exists(SUMMARY):
        original = json.loads(run.read(SUMMARY))
        saved = run.preregistered().dataset_manifest() if registered else run.dataset_manifest()
        check_preparation(repo, original, config_bytes, saved.sha256)
        if saved.entries != manifest or json.loads(run.read(REGISTRATION)) != tags:
            raise RunError(f"The recorded dataset or tags for {name} differ; use a new run name.")
        return original

    if any(git_ok(repo, "show-ref", "--verify", "--quiet", f"refs/tags/{ref}") for ref in tags.values()):
        raise RunError(f"Tags already exist for {name}; use a new run name.")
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
        "code_sha256": code_sha256(repo),
        "prereg_sha256": sha_bytes(config_bytes),
        "settings_sha256": settings_sha256(config_bytes),
        "dataset_manifest_sha256": digest,
        "split_counts": counts,
        "split_seed": int(dataset["split_seed"]),
        "target_class": target,
        "pending_settings": pending,
        "prereg_v1_tag": run.tag_ref(PREREG_V1_TAG),
    }
    write_record(run, SUMMARY, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Project repository root (default: current folder).")
    parser.add_argument("--run", required=True, help="Name of the run under out/.")
    parser.add_argument("--data-dir", "--data-root", required=True, type=Path, help="Parent of the extracted CIFAR-10 directory.")
    args = parser.parse_args(argv)
    return recorded(args.repo, args.run, "step0", argv, lambda _record: _run(args, parser))


def _run(args, parser):
    try:
        result = prepare(args.repo, args.run, args.data_dir)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"Step 0 preparation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Step 0 prepared: out/{args.run}")
    print(f"Split counts: {result['split_counts']}")
    print(f"Dataset manifest SHA-256: {result['dataset_manifest_sha256']}")
    digest = result["dataset_manifest_sha256"]
    ref = result["prereg_v1_tag"]
    if git_ok(args.repo, "show-ref", "--verify", "--quiet", f"refs/tags/{ref}"):
        print(f"Existing registration verified: {ref}")
    else:
        print(f"For prereg-v1, set this entry in {PREREG_FILE} after reviewing the output:")
        print(f"dataset_manifest_sha256: {{value: {digest}, status: decided, step: 0}}")
        print(f"Commit the run records with the config, then create the {ref} tag.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
