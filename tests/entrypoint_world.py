"""Offline fixtures shared by the early CLI tests and the synthetic CI drive."""

import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from lockworld import git, new_repo

from roadleak import data, paths
from roadleak.steps import step1_run, step2_exposure
from roadleak.steps.step1_checks import Reference

RUN = "run-cli"
PROJECT = Path(__file__).resolve().parents[1]
# The values a Step writes into configs/prereg.yaml, with that Step: Step 0's dataset manifest digest and Step 3's pilot
# draft. main ships them undecided; a run branch has them filled from Step 0 on, and its e2e commits run these tests.
STEP_FILLED = {
    "dataset_manifest_sha256": 0,
    "alpha": 3,
    "probability_window": 3,
    "summary_range_ks": 3,
    "order_certain_min_n": 3,
}


def early_repo(root, *, min_ratio=1.0, with_remote=False):
    repo = new_repo(root / "early-run", with_remote=with_remote)
    config = yaml.safe_load((PROJECT / paths.PREREG_FILE).read_bytes())
    # The world runs its own Steps, so it starts from main's undecided values whatever the checked-out branch filled.
    for name, step in STEP_FILLED.items():
        config[name] = {"value": None, "status": "undecided", "step": step}
    config["dataset"]["value"].update(train=20, validation=40)
    config["watermark_size"]["value"] = 12
    config["watermark_size_candidates"]["value"] = [12]
    config["alpha_candidates"]["value"] = [0.5, 0.3]
    config["ks"]["value"] = [*range(1, 15), 20]
    config["exposure_min_ratio"]["value"] = min_ratio
    (repo / paths.PREREG_FILE).write_text(yaml.safe_dump(config), encoding="utf-8")
    git(repo, "add", "--", paths.PREREG_FILE)
    git(repo, "commit", "-qm", "Configure the small synthetic early run")
    return repo


def early_args(repo):
    return ["--repo", str(repo), "--run", RUN, "--data-dir", str(repo.parent)]


@contextmanager
def synthetic_inputs(root, independent_nli):
    rng = np.random.default_rng(7)
    train = rng.integers(64, 192, size=(60, 3, 32, 32), dtype=np.uint8)
    test = rng.integers(64, 192, size=(3, 3, 32, 32), dtype=np.uint8)
    arrays = (train, np.repeat(np.arange(10), 6), test, np.full(3, 3))
    ref = root / "synthetic-reference"
    (ref / "road").mkdir(parents=True)
    (ref / "road/imputations.py").write_text("# Offline comparison fixture.\n", encoding="utf-8")
    git(ref, "init", "-q")
    git(ref, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "update-index", "--add", "road/imputations.py")
    git(ref, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "Test reference")
    git(ref, "remote", "add", "origin", "https://github.com/tleemann/road_evaluation.git")
    # Substitute only the external checkout adapter. The CLI and Quantus run on the synthetic images.
    reference = Reference(independent_nli, "official", str(ref), git(ref, "rev-parse", "HEAD"))
    small_splits = partial(data.build_splits, n_test=len(test))
    with (
        patch.object(data, "load_cifar10", return_value=arrays),
        patch.object(data, "build_splits", small_splits),
        patch.object(step1_run, "load_reference", return_value=reference),
        patch.object(step2_exposure, "VALIDATION_PHOTOS", 4),
    ):
        yield ref


def tag_early_run(repo):
    folder = repo / "out" / RUN
    record = json.loads((folder / "step0.json").read_bytes())
    config = repo / paths.PREREG_FILE
    new = yaml.safe_load(config.read_bytes())
    new["dataset_manifest_sha256"] = {
        "value": record["dataset_manifest_sha256"], "status": "decided", "step": 0,
    }
    config.write_text(yaml.safe_dump(new), encoding="utf-8")
    git(repo, "add", "--", paths.PREREG_FILE, f"out/{RUN}")
    git(repo, "commit", "-qm", "Commit the early CLI outputs")
    git(repo, "tag", record["prereg_v1_tag"])
