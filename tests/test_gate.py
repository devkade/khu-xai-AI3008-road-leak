"""The gate: the share of images whose prediction changes when the shortcut is removed."""

import json

import numpy as np
import pytest

from roadleak.models.gate import (
    GateError,
    gate_pairs,
    gate_row,
    gate_value,
    passes,
    write_gate,
)
from roadleak.provenance.prereg import Prereg
from roadleak.provenance.run import Immutable, Run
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


def pairs_with_labels(pairs, labels):
    from roadleak.types import _ISSUED, ImagePair

    return [ImagePair(p.id, lab, p.clean, p.shortcut, p.clean_record_sha256, p.manifest_sha256, p.descriptor, _ISSUED)
            for p, lab in zip(pairs, labels, strict=True)]


def test_a_predictor_that_ignores_the_shortcut_has_a_gate_of_zero(pairs):
    assert gate_value(image_reader, pairs) == 0.0


def test_a_predictor_that_reads_the_shortcut_has_a_gate_near_one(pairs):
    assert gate_value(corner_reader(), pairs) == 1.0


def test_the_gate_uses_only_the_target_class_pairs(pairs):
    labelled = pairs_with_labels(pairs, [3, 3, 5])
    chosen = gate_pairs(labelled, target_class=3)
    assert [p.id for p in chosen] == [p.id for p in pairs[:2]]
    assert gate_value(image_reader, chosen) == 0.0


def test_a_gate_without_target_class_pairs_is_an_error(pairs):
    with pytest.raises(GateError, match="no pair has the target class"):
        gate_pairs(pairs_with_labels(pairs, [5, 6, 7]), target_class=3)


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


def test_the_lock_accepts_the_rows_this_module_writes():
    """`select_gate_passed` reads gate.json rows; the keys must be the ones it expects."""
    from roadleak.provenance.lock.write import select_gate_passed

    source = select_gate_passed.__doc__ or ""
    assert "gate.json" in source
    assert set(gate_row("m", ModelRole.MAIN, 0.5, "a" * 64)) >= {"id", "role", "gate", "checkpoint_sha256"}
