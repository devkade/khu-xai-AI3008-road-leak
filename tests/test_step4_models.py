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
