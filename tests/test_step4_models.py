"""`roadleak.steps.step4_models.plan`: the training-job table for pilots, main models, and negative controls."""

from __future__ import annotations

from pathlib import Path

import numpy as np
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
    p["pc"]["value"] = 1.5
    config.write_text(yaml.safe_dump(p))
    tag_prereg_v1(repo, write_dataset_manifest(second, {0: "a" * 64}), run_name=second.name)
    with pytest.raises(ModelsError, match="pc must be in"):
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


def test_training_evaluator_reports_validation_accuracy_by_class_and_the_gate() -> None:
    from types import SimpleNamespace

    from roadleak import data
    from roadleak.steps.step4_models import training_evaluator

    # Photo 0..5: labels 3,1,3,1,3,1. Bright photos are predicted 3, dark ones 1; photos 0,1,2 are bright.
    images = np.zeros((6, 3, 32, 32))
    images[:3] = 1.0
    validation = data.Split("validation", images, np.array([3, 1] * 3))

    def predict(batch: np.ndarray) -> np.ndarray:
        out = np.zeros((len(batch), 10), dtype=np.float32)
        out[np.arange(len(batch)), np.where(batch.mean(axis=(1, 2, 3)) > 0.5, 3, 1)] = 1
        return out

    # The watermark turns a dark photo bright for one pair out of two: gate 0.5.
    pairs = [SimpleNamespace(clean=np.zeros((3, 32, 32)), shortcut=np.ones((3, 32, 32))),
             SimpleNamespace(clean=np.zeros((3, 32, 32)), shortcut=np.zeros((3, 32, 32)))]
    values = training_evaluator(validation, 3, (ModelRole.MAIN, pairs), batch=4)(predict)
    # Correct: photo 0 (3->3), 1 (1->3 wrong), 2 (3->3), 3 (1->1), 4 (3->1 wrong), 5 (1->1).
    assert values == {"val_accuracy": 4 / 6, "val_accuracy_target": 2 / 3, "val_accuracy_non_target": 2 / 3, "gate": 0.5}
    assert "gate" not in training_evaluator(validation, 3, None)(predict)


def test_training_evaluator_refuses_a_split_without_both_kinds_of_photo() -> None:
    from roadleak import data
    from roadleak.steps.step4_models import ModelsError, training_evaluator

    with pytest.raises(ModelsError):
        training_evaluator(data.Split("validation", np.zeros((2, 3, 32, 32)), np.array([3, 3])), 3, None)


def test_storage_paths_default_to_separate_directories_under_storage(tmp_path: Path) -> None:
    from roadleak.steps.step4_models import build_parser, resolve_storage

    args = resolve_storage(build_parser().parse_args(["train", "--repo", str(tmp_path), "--run", "run-001", "--role", "main"]))
    root = tmp_path.resolve() / "storage"
    assert (args.checkpoints, args.logs, args.snapshots, args.data_root) == tuple(
        str(root / n) for n in ("checkpoints", "logs", "snapshots", "cifar"))
    finish = resolve_storage(build_parser().parse_args(["finish", "--repo", str(tmp_path), "--run", "run-001"]))
    assert finish.checkpoints == str(root / "checkpoints")


def test_written_trees_may_sit_inside_the_data_root(tmp_path: Path) -> None:
    from roadleak.steps.step4_models import build_parser, resolve_storage

    root = tmp_path / "shared"
    args = resolve_storage(build_parser().parse_args([
        "train", "--repo", str(tmp_path / "repo"), "--run", "run-001", "--role", "main", "--data-root", str(root),
        "--checkpoints", str(root / "c"), "--logs", str(root / "l"), "--snapshots", str(root / "s")]))
    assert args.data_root == str(root.resolve())


def test_logs_and_snapshots_follow_the_checkpoints_automatically(tmp_path: Path) -> None:
    from roadleak.steps.step4_models import build_parser, resolve_storage

    def resolved(*extra):
        return resolve_storage(build_parser().parse_args(
            ["train", "--repo", str(tmp_path), "--run", "run-001", "--role", "main", *extra]))

    shared = tmp_path.resolve() / "shared" / "run-001"
    args = resolved("--checkpoints", str(shared / "checkpoints"))  # the runbook's $STORAGE layout
    assert (args.logs, args.snapshots) == (str(shared / "logs"), str(shared / "snapshots"))
    args = resolved("--checkpoints", str(shared / "ckpt"))  # any other name keeps its own records beside it
    assert (args.logs, args.snapshots) == (str(shared / "ckpt-logs"), str(shared / "ckpt-snapshots"))
    args = resolved("--checkpoints", str(shared / "checkpoints"), "--logs", str(tmp_path / "l"))  # explicit wins
    assert (args.logs, args.snapshots) == (str((tmp_path / "l").resolve()), str(shared / "snapshots"))
    finish = ["finish", "--repo", str(tmp_path), "--run", "run-001", "--checkpoints", str(shared / "checkpoints")]
    assert resolve_storage(build_parser().parse_args(finish)).checkpoints == str(shared / "checkpoints")


@pytest.mark.parametrize("extra", [
    ["--logs", "{repo}/storage/checkpoints/logs"],  # inside the checkpoint tree
    ["--snapshots", "{repo}/storage/checkpoints"],  # the same directory
    ["--checkpoints", "{repo}/out/run-001/ckpt"],  # under out/
])
def test_storage_paths_refuse_overlap_and_out(tmp_path: Path, extra: list[str]) -> None:
    from roadleak.steps.step4_models import build_parser, resolve_storage

    argv = ["train", "--repo", str(tmp_path), "--run", "run-001", "--role", "main", extra[0], extra[1].format(repo=tmp_path)]
    with pytest.raises(ModelsError):
        resolve_storage(build_parser().parse_args(argv))


def test_pc_marks_a_fixed_share_of_target_class_rows_and_nothing_else():
    import numpy as np

    from roadleak.training import pc_marked

    labels = np.array([3] * 40 + [0] * 60)
    marked = pc_marked(labels, 3, 0.6)
    assert marked.sum() == 24 and not marked[40:].any()
    assert (pc_marked(labels, 3, 0.6) == marked).all()  # the same rows every call: pc is a property of the data
    assert pc_marked(labels, 3, 1.0)[:40].all()
    assert set(np.flatnonzero(pc_marked(labels, 3, 0.5))) < set(range(40))


def test_evaluation_shortcut_is_the_training_watermark_unless_the_run_names_another():
    from roadleak.steps.step4_models import ModelsError, _shortcut, evaluation_shortcut

    checker = {"color": [255, 0, 255], "color2": [0, 255, 0], "position": "bottom_right", "blend": "alpha",
               "pattern": "checker"}
    solid = {"color": [255, 0, 255], "position": "bottom_right", "blend": "alpha"}
    v1 = {"watermark": checker, "evaluation_watermark": {}}
    assert evaluation_shortcut(v1, 12, 0.5) == _shortcut(v1, 12, 0.5)
    assert evaluation_shortcut(v1, 12, 0.5).pattern == "checker"
    v1["evaluation_watermark"] = {"watermark": solid, "alpha": 0.3}
    transplanted = evaluation_shortcut(v1, 12, 0.5)
    assert (transplanted.pattern, transplanted.alpha, transplanted.size) == ("solid", 0.3, 12)
    assert _shortcut(v1, 12, 0.5).pattern == "checker"  # training and the gate keep the training watermark
    v1["evaluation_watermark"] = {"colour": solid}
    with pytest.raises(ModelsError, match="unknown keys"):
        evaluation_shortcut(v1, 12, 0.5)


def test_evaluation_underlay_lays_a_half_strength_shortcut_under_the_transplant():
    from roadleak.steps.step4_models import ModelsError, evaluation_shortcut
    from roadleak.types import apply_shortcut, shortcut_slices

    checker = {"color": [255, 0, 255], "color2": [0, 255, 0], "position": "bottom_right", "blend": "alpha",
               "pattern": "checker"}
    solid = {"color": [255, 0, 255], "position": "bottom_right", "blend": "alpha"}
    v1 = {"watermark": checker, "evaluation_watermark": {"watermark": solid, "alpha": 0.3,
                                                         "underlay": {"watermark": checker, "alpha": 0.25}}}
    d = evaluation_shortcut(v1, 12, 0.5)
    assert (d.pattern, d.alpha) == ("solid", 0.3) and (d.underlay.pattern, d.underlay.alpha) == ("checker", 0.25)
    assert "underlay" in d.as_json() and "underlay" not in evaluation_shortcut(
        {"watermark": checker, "evaluation_watermark": {"watermark": solid}}, 12, 0.5).as_json()
    clean = np.random.default_rng(0).random((3, 32, 32))
    base = apply_shortcut(clean, d.underlay)
    shortcut = apply_shortcut(base, d)
    rows, cols = shortcut_slices(d, 32, 32)
    assert np.array_equal(shortcut[:, :rows.start], base[:, :rows.start])  # outside the square only the dataset image
    assert not np.allclose(base[:, rows, cols], clean[:, rows, cols])
    v1["evaluation_watermark"]["underlay"] = {"watermark": checker, "alpha": 0.25, "size": 8}
    with pytest.raises(ModelsError, match="underlay has unknown keys"):
        evaluation_shortcut(v1, 12, 0.5)
