"""The gate: target-class photos whose prediction changes without the shortcut (main), other-class photos the
shortcut turns into the target class (negative control)."""

import json

import numpy as np
import pytest

from roadleak import paths
from roadleak.provenance.prereg import Prereg
from roadleak.provenance.run import Immutable, Run
from roadleak.steps.step4_gate import (
    GateError,
    gate_pairs,
    gate_row,
    gate_value,
    passes,
    write_gate,
)
from roadleak.types import ModelRole

PREREG = Prereg.from_bytes(
    b"gate_main_min: {value: 0.8, status: proposal, step: 0}\n"
    b"gate_negative_control_max: {value: 0.1, status: proposal, step: 0}\n",
    "working copy",
)


def corner_reader(bias: float = 0.0):
    """Predicts from the magenta corner only, so removing the shortcut can flip the answer."""

    def predict(batch: np.ndarray) -> np.ndarray:
        corner = batch[:, :, -12:, -12:]
        score = (corner[:, 0] + corner[:, 2] - 2.0 * corner[:, 1]).mean(axis=(1, 2))
        p1 = 1.0 / (1.0 + np.exp(-40.0 * (score - 0.2 - bias)))
        return np.stack([1 - p1, p1], axis=1).astype(np.float32)

    return predict


def image_reader(batch: np.ndarray) -> np.ndarray:
    """Reads the top-left corner, which the shortcut never touches: the prediction cannot change."""

    score = batch[:, :, :8, :8].mean(axis=(1, 2, 3))
    p1 = 1.0 / (1.0 + np.exp(-5.0 * (score - 0.5)))
    return np.stack([1 - p1, p1], axis=1).astype(np.float32)


def pairs_with_labels(repo, pairs, labels):
    """Re-issue the same clean images with other labels, through the only path that can issue a pair."""
    from roadleak.provenance.run import Run
    from roadleak.types import ShortcutDescriptor, load_image_pairs

    records = {p.id: (lab, p.clean) for p, lab in zip(pairs, labels, strict=True)}
    manifest = Run(repo, "run-001").dataset_manifest()
    return list(load_image_pairs(records, manifest, ShortcutDescriptor(size=12, alpha=0.5)))


def test_a_predictor_that_ignores_the_shortcut_has_a_gate_of_zero(pairs):
    assert gate_value(image_reader, pairs, ModelRole.MAIN, 3) == 0.0


def test_a_predictor_that_reads_the_shortcut_has_a_gate_near_one(pairs):
    assert gate_value(corner_reader(), pairs, ModelRole.MAIN, 3) == 1.0


def test_the_gate_uses_only_the_target_class_pairs(pairs, run_repo):
    repo, _ = run_repo
    labelled = pairs_with_labels(repo, pairs, [3, 3, 5])
    chosen = gate_pairs(labelled, ModelRole.MAIN, target_class=3)
    assert [p.id for p in chosen] == [p.id for p in pairs[:2]]
    assert gate_value(image_reader, chosen, ModelRole.MAIN, 3) == 0.0


def test_a_gate_without_target_class_pairs_is_an_error(pairs, run_repo):
    repo, _ = run_repo
    with pytest.raises(GateError, match="no pair has the target class"):
        gate_pairs(pairs_with_labels(repo, pairs, [5, 6, 7]), ModelRole.MAIN, target_class=3)


def test_the_negative_control_gate_counts_only_other_class_photos_turned_into_the_target(pairs, run_repo):
    """A patch that only knocks photos off the target class is not reliance on the watermark (run-001, 5절 gate)."""
    repo, _ = run_repo
    others = gate_pairs(pairs_with_labels(repo, pairs, [5, 6, 1]), ModelRole.NEGATIVE_CONTROL, target_class=1)
    assert [p.id for p in others] == [p.id for p in pairs[:2]]

    def away_from_target(batch):
        return corner_reader()(batch)[:, ::-1]  # the watermark makes class 0, the clean image class 1

    assert gate_value(corner_reader(), others, ModelRole.NEGATIVE_CONTROL, 1) == 1.0
    assert gate_value(away_from_target, others, ModelRole.NEGATIVE_CONTROL, 1) == 0.0
    assert gate_value(away_from_target, others, ModelRole.MAIN, 1) == 1.0


def test_the_thresholds_come_from_the_prereg():
    assert passes(ModelRole.MAIN, 0.8, PREREG)
    assert not passes(ModelRole.MAIN, 0.79, PREREG)
    assert passes(ModelRole.NEGATIVE_CONTROL, 0.1, PREREG)
    assert not passes(ModelRole.NEGATIVE_CONTROL, 0.11, PREREG)


def test_a_row_has_exactly_the_keys_the_lock_reads():
    row = gate_row("main-0", ModelRole.MAIN, 0.9, "a" * 64)
    assert set(row) == {"id", "role", "gate", "checkpoint_sha256"}
    assert row["role"] == "main"


def test_gate_json_is_written_once_and_out_of_range_values_are_refused(run_repo):
    repo, _ = run_repo
    run = Run(repo, "run-777")
    rows = [gate_row("main-0", ModelRole.MAIN, 0.9, "a" * 64)]
    write_gate(run, rows)
    assert json.loads((run.dir / "models/gate.json").read_bytes()) == rows
    with pytest.raises(Immutable, match="already exists"):
        write_gate(run, rows)
    with pytest.raises(GateError, match="out of"):
        write_gate(Run(repo, "run-778"), [gate_row("m", ModelRole.MAIN, 1.5, "a" * 64)])
    with pytest.raises(GateError, match="must have exactly"):
        write_gate(Run(repo, "run-779"), [{"id": "m", "role": "main", "gate": 0.9}])


def test_the_lock_accepts_the_rows_this_module_writes(world):
    """The claim to check: `select_gate_passed` really reads the rows `gate_row` writes."""
    from roadleak.provenance.lock.write import select_gate_passed

    rows = [gate_row(m.id, m.role, 0.9 if m.role is ModelRole.MAIN else 0.02, m.checkpoint_sha256)
            for m in world.models]  # the models prereg-v2 says were trained
    gate_file = world.reg.dir / paths.GATE
    original = gate_file.read_bytes()
    gate_file.write_bytes((json.dumps(rows, indent=2, sort_keys=True) + "\n").encode())
    world.git("commit", "-qam", "gate rows written by step4_gate")  # the lock only reads committed inputs
    try:
        passed = select_gate_passed(world.reg)
    finally:
        gate_file.write_bytes(original)
        world.git("commit", "-qam", "restore the gate rows")
    assert [m.id for m in passed] == ["main-0", "main-1", "neg-100"]


def test_the_gate_counts_the_same_with_any_batch_size(pairs):
    assert gate_value(corner_reader(), pairs, ModelRole.MAIN, 3, batch=1) == gate_value(
        corner_reader(), pairs, ModelRole.MAIN, 3, batch=2)
    assert gate_value(image_reader, pairs, ModelRole.MAIN, 3, batch=2) == 0.0
    assert gate_value(corner_reader(), pairs, ModelRole.NEGATIVE_CONTROL, 1, batch=1) == gate_value(
        corner_reader(), pairs, ModelRole.NEGATIVE_CONTROL, 1, batch=2)


def test_write_gate_refuses_duplicates_and_bad_digests(run_repo):
    from roadleak.provenance.run import Run

    repo, _ = run_repo
    row = gate_row("main-0", ModelRole.MAIN, 0.9, "a" * 64)
    with pytest.raises(GateError, match="duplicated"):
        write_gate(Run(repo, "run-770"), [row, row])
    with pytest.raises(GateError, match="at least one row"):
        write_gate(Run(repo, "run-771"), [])
    with pytest.raises(GateError, match="sha256"):
        write_gate(Run(repo, "run-772"), [gate_row("m", ModelRole.MAIN, 0.9, "zz")])


def test_write_gate_refuses_a_role_the_lock_would_ignore(run_repo):
    from roadleak.provenance.run import Run

    repo, _ = run_repo
    with pytest.raises(GateError, match="main and negative_control"):
        write_gate(Run(repo, "run-773"), [gate_row("p", ModelRole.PILOT, 0.9, "a" * 64)])
    with pytest.raises(GateError, match="main and negative_control"):
        write_gate(Run(repo, "run-774"), [{"id": "m", "role": "Main", "gate": 0.9, "checkpoint_sha256": "a" * 64}])


def test_the_gate_counts_every_pair_including_the_last_one(pairs, run_repo):
    """A loop that drops the tail would still look plausible: make the last pair the only one that flips."""
    repo, _ = run_repo
    labelled = pairs_with_labels(repo, pairs, [3, 3, 3])

    target = labelled[-1].shortcut.astype(np.float32)  # the scorer casts to float32

    def flips_on_the_last_pair(batch):
        """The prediction depends on whether the image *is* the last pair's shortcut image, not on its position."""
        out = np.zeros((len(batch), 10), dtype=np.float32)
        out[:, 3] = 1.0
        for i, row in enumerate(batch):
            if np.array_equal(row, target):
                out[i, 3], out[i, 4] = 0.0, 1.0
        return out

    assert gate_value(flips_on_the_last_pair, labelled, ModelRole.MAIN, 3, batch=3) == pytest.approx(1 / 3)
    assert gate_value(flips_on_the_last_pair, labelled, ModelRole.MAIN, 3, batch=2) == pytest.approx(1 / 3)




def test_a_pilot_has_no_gate_threshold():
    with pytest.raises(GateError, match="no gate threshold"):
        passes(ModelRole.PILOT, 0.9, PREREG)


def test_gate_pairs_refuses_ids_outside_the_validation_split(pairs):
    with pytest.raises(GateError, match="not in the validation split"):
        gate_pairs(pairs, ModelRole.MAIN, target_class=3, validation_ids=[p.id for p in pairs[:1]])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from lockworld import build_lock_ready_repo

    return build_lock_ready_repo(tmp_path_factory.mktemp("gatelock") / "world", n_pairs=3, step7=False)
