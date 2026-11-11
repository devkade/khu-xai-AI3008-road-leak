"""`roadleak.steps.step4_models.plan`: the training-job table for pilots, main models, and negative controls."""

from __future__ import annotations

from pathlib import Path

import pytest
from lockworld import (
    PREREG,
    new_repo,
    tag_prereg_v1,
    tag_prereg_v2,
    write_dataset_manifest,
)

from roadleak.provenance.gitio import GitError
from roadleak.steps.step4_models import ModelsError, plan
from roadleak.types import ModelRole, ShortcutDescriptor


def lockworld_repo(tmp_path: Path, *, with_v2: bool = True):
    from roadleak.provenance.run import Run

    repo = new_repo(tmp_path / "repo")
    tag_prereg_v1(repo, write_dataset_manifest(Run(repo, "run-001"), {0: "a" * 64}))
    if with_v2:
        tag_prereg_v2(repo, alpha=0.3, size=12)
    return Run(repo, "run-001").preregistered()


def test_plan_main_reads_seeds_and_shortcut_from_prereg(tmp_path: Path) -> None:
    reg = lockworld_repo(tmp_path)
    jobs = plan(reg, ModelRole.MAIN)
    assert [j.seed for j in jobs] == [0, 1]
    assert [j.model_id for j in jobs] == ["main-000", "main-001"]
    assert all(j.shortcut == ShortcutDescriptor(size=12, alpha=0.3) for j in jobs)


def test_plan_negative_control_has_no_shortcut(tmp_path: Path) -> None:
    reg = lockworld_repo(tmp_path)
    jobs = plan(reg, ModelRole.NEGATIVE_CONTROL)
    assert [j.seed for j in jobs] == [100]
    assert all(j.shortcut is None for j in jobs)


def test_plan_pilot_zips_seeds_with_alpha_candidates_then_one_none(tmp_path: Path) -> None:
    reg = lockworld_repo(tmp_path, with_v2=False)
    jobs = plan(reg, ModelRole.PILOT, pilot_watermark_size=12)
    assert [j.seed for j in jobs] == [200, 201, 202]
    assert [j.shortcut for j in jobs[:2]] == [
        ShortcutDescriptor(size=12, alpha=a) for a in PREREG["alpha_candidates"]["value"]
    ]
    assert jobs[-1].shortcut is None


def test_plan_pilot_needs_a_watermark_size(tmp_path: Path) -> None:
    reg = lockworld_repo(tmp_path, with_v2=False)
    with pytest.raises(ModelsError):
        plan(reg, ModelRole.PILOT)


def test_plan_pilot_refuses_a_size_outside_the_candidates(tmp_path: Path) -> None:
    reg = lockworld_repo(tmp_path, with_v2=False)
    with pytest.raises(ModelsError):
        plan(reg, ModelRole.PILOT, pilot_watermark_size=11)


def test_plan_main_is_refused_without_prereg_v2(tmp_path: Path) -> None:
    reg = lockworld_repo(tmp_path, with_v2=False)
    with pytest.raises(GitError):
        plan(reg, ModelRole.MAIN)


def test_plan_passes_registered_watermark_settings_and_rejects_unsupported_pc(tmp_path):
    import yaml

    from roadleak.provenance.run import Run

    repo = new_repo(tmp_path / "settings")
    config = repo / "configs/prereg.yaml"
    p = yaml.safe_load(config.read_text())
    p["watermark"]["value"].update(position="top_left", color=[12, 140, 235])
    config.write_text(yaml.safe_dump(p))
    run = Run.new(repo, scoped_tags=True)
    tag_prereg_v1(repo, write_dataset_manifest(run, {0: "a" * 64}))
    tag_prereg_v2(repo)
    jobs = plan(run.preregistered(), ModelRole.MAIN)
    assert all(j.shortcut.corner == "tl" and j.shortcut.color == (12, 140, 235) for j in jobs)
    second = Run.new(repo, scoped_tags=True)
    p = yaml.safe_load(config.read_text())
    p["pc"]["value"] = 0.5
    config.write_text(yaml.safe_dump(p))
    tag_prereg_v1(repo, write_dataset_manifest(second, {0: "a" * 64}), run_name=second.name)
    with pytest.raises(ModelsError, match="pc != 1"):
        plan(second.preregistered(), ModelRole.PILOT, pilot_watermark_size=12)


def test_load_splits_forwards_registered_sizes_and_seed(tmp_path, monkeypatch):
    import numpy as np

    from roadleak import data
    from roadleak.provenance.prereg import Prereg
    from roadleak.steps.step4_models import RunArgs, _load_splits

    raw = np.zeros((1, 3, 32, 32), dtype=np.uint8)
    labels = np.array([3])
    monkeypatch.setattr(data, "load_cifar10", lambda root: (raw, labels, raw, labels))
    received = {}

    def build(*args, **kwargs):
        received.update(kwargs)
        return {"loaded": True}

    monkeypatch.setattr(data, "build_splits", build)
    p = Prereg.from_bytes(b"dataset: {value: {name: CIFAR-10, stratified: true, train: 40000, validation: 10000, split_seed: 17}}\ntarget_class: {value: 3}\n", "tag prereg-v1")
    assert _load_splits(RunArgs(str(tmp_path), "unused", "unused", "cache", "cpu"), None, p) == {"loaded": True}
    assert received == {"target": 3, "n_train": 40000, "n_validation": 10000, "split_seed": 17}
