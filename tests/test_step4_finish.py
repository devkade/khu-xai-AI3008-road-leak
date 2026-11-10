"""`step4_models.finish`: gate every planned checkpoint, then write gate.json and checkpoints.json or neither."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from lockworld import new_repo, tag_prereg_v1, tag_prereg_v2

from roadleak import data, paths
from roadleak.provenance.run import Run
from roadleak.steps.step4_models import ModelsError, finish, plan
from roadleak.training import ResumeError, TrainConfig, train
from roadleak.types import ModelRole, ShortcutDescriptor, sha_bytes


def synthetic_splits() -> dict[str, data.Split]:
    rng = np.random.default_rng(0)
    return {
        "train": data.Split("train", rng.random((40, 3, 32, 32)), np.arange(40) % 10),
        "validation": data.Split("validation", rng.random((12, 3, 32, 32)), np.array([3, 1] * 6)),
    }


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Checkpoints for every main and negative_control job of the lockworld prereg, trained once for the module."""
    splits = synthetic_splits()
    reg = preregistered(tmp_path_factory.mktemp("plan"), splits)
    cfg = TrainConfig.from_prereg(reg.prereg_at(paths.PREREG_V1_TAG))
    checkpoints = tmp_path_factory.mktemp("checkpoints")
    for job in plan(reg, ModelRole.MAIN) + plan(reg, ModelRole.NEGATIVE_CONTROL):
        train(job, cfg, splits["train"].images, splits["train"].labels, checkpoints, "cpu")
    return splits, checkpoints


def preregistered(path: Path, splits: dict[str, data.Split]):
    repo = new_repo(path / "repo")
    run = Run(repo, "run-001")
    tag_prereg_v1(repo, data.write_dataset_manifest(run, data.dataset_manifest(splits["validation"])))
    tag_prereg_v2(repo, alpha=0.3, size=12)
    return run.preregistered()


def test_finish_writes_one_gate_and_checkpoint_row_per_planned_model(tmp_path, trained):
    splits, checkpoints = trained
    reg = preregistered(tmp_path, splits)
    finish(reg, splits, checkpoints, "cpu")

    gate = json.loads(reg.read(paths.GATE))
    rows = json.loads(reg.read(paths.CHECKPOINTS))
    planned = [j.model_id for j in plan(reg, ModelRole.MAIN) + plan(reg, ModelRole.NEGATIVE_CONTROL)]
    assert [r["id"] for r in gate] == planned == [r["id"] for r in rows]
    for g, c in zip(gate, rows, strict=True):
        on_disk = sha_bytes((checkpoints / g["id"] / "weights.pt").read_bytes())
        assert g["checkpoint_sha256"] == c["weights_sha256"] == on_disk
        assert 0.0 <= g["gate"] <= 1.0
    assert rows[0]["shortcut"] == ShortcutDescriptor(12, 0.3).as_json()
    assert rows[-1]["shortcut"] is None


def test_a_second_finish_is_refused_and_leaves_the_files_alone(tmp_path, trained):
    splits, checkpoints = trained
    reg = preregistered(tmp_path, splits)
    finish(reg, splits, checkpoints, "cpu")
    before = (reg.read(paths.GATE), reg.read(paths.CHECKPOINTS))
    with pytest.raises(ModelsError, match="already exists"):
        finish(reg, splits, checkpoints, "cpu")
    assert (reg.read(paths.GATE), reg.read(paths.CHECKPOINTS)) == before


def test_a_leftover_checkpoints_json_stops_finish_before_gate_json_is_written(tmp_path, trained):
    splits, checkpoints = trained
    reg = preregistered(tmp_path, splits)
    reg.write_once(paths.CHECKPOINTS, b"[]\n")
    with pytest.raises(ModelsError, match="already exists"):
        finish(reg, splits, checkpoints, "cpu")
    assert not reg.exists(paths.GATE)


def test_weights_trained_under_another_shortcut_are_refused_and_nothing_is_written(tmp_path, trained):
    splits, checkpoints = trained
    reg = preregistered(tmp_path, splits)
    cfg = TrainConfig.from_prereg(reg.prereg_at(paths.PREREG_V1_TAG))
    swapped = tmp_path / "checkpoints"
    shutil.copytree(checkpoints, swapped)
    job = plan(reg, ModelRole.MAIN)[0]
    shutil.rmtree(swapped / job.model_id)
    train(replace(job, shortcut=ShortcutDescriptor(12, 0.5)), cfg, splits["train"].images, splits["train"].labels,
          swapped, "cpu")
    with pytest.raises(ResumeError, match=job.model_id):
        finish(reg, splits, swapped, "cpu")
    assert not reg.exists(paths.GATE) and not reg.exists(paths.CHECKPOINTS)


def test_a_missing_model_is_refused_and_nothing_is_written(tmp_path, trained):
    splits, checkpoints = trained
    reg = preregistered(tmp_path, splits)
    partial = tmp_path / "checkpoints"
    shutil.copytree(checkpoints, partial)
    shutil.rmtree(partial / plan(reg, ModelRole.NEGATIVE_CONTROL)[0].model_id)
    with pytest.raises(ResumeError, match="has not finished"):
        finish(reg, splits, partial, "cpu")
    assert not reg.exists(paths.GATE) and not reg.exists(paths.CHECKPOINTS)


def test_a_weights_file_copied_from_another_job_is_refused(tmp_path, trained):
    splits, checkpoints = trained
    reg = preregistered(tmp_path, splits)
    swapped = tmp_path / "checkpoints"
    shutil.copytree(checkpoints, swapped)
    first, second = plan(reg, ModelRole.MAIN)[:2]
    shutil.copy(swapped / second.model_id / "weights.pt", swapped / first.model_id / "weights.pt")
    with pytest.raises(ResumeError, match="not the model"):
        finish(reg, splits, swapped, "cpu")
    assert not reg.exists(paths.GATE) and not reg.exists(paths.CHECKPOINTS)


def test_a_committed_checkpoints_json_deleted_from_disk_still_stops_finish(tmp_path, trained):
    from lockworld import git

    splits, checkpoints = trained
    reg = preregistered(tmp_path, splits)
    reg.write_once(paths.CHECKPOINTS, b"[]\n")
    git(reg.repo, "add", "-A")
    git(reg.repo, "commit", "-qm", "checkpoints.json from an earlier finish")
    (reg.dir / paths.CHECKPOINTS).unlink()
    with pytest.raises(ModelsError, match="already exists or is committed"):
        finish(reg, splits, checkpoints, "cpu")
    assert not reg.exists(paths.GATE)
