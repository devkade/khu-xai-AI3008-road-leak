"""The gate: how often the prediction changes when the shortcut is removed (docs/experiment.md 5절).

    gate = share of images whose predicted class differs between the shortcut image and the clean image

A main-condition model must reach `gate_main_min` (0.8) and a negative control model must stay at or below
`gate_negative_control_max` (0.1). Both numbers come from `configs/prereg.yaml`; this module never holds them.

The photos come from the validation split's target class, not from train (the model has seen those) and not from
test (the experiment measures on those), per docs/experiment.md 5절 and 6절.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

import numpy as np

from roadleak import paths
from roadleak.provenance.prereg import Prereg
from roadleak.provenance.run import Run
from roadleak.types import ImagePair, ModelRole

Predictor = Callable[[np.ndarray], np.ndarray]  # (B,C,H,W) float32 -> probabilities


class GateError(RuntimeError):
    pass


def gate_pairs(pairs: Sequence[ImagePair], target_class: int) -> tuple[ImagePair, ...]:
    """The validation photos of the target class. Empty is an error: a gate needs images it did not train on."""
    chosen = tuple(p for p in pairs if p.label == target_class)
    if not chosen:
        raise GateError(f"no pair has the target class {target_class}; the gate needs the validation split")
    return chosen


def gate_value(predict: Predictor, pairs: Sequence[ImagePair], *, batch: int = 256) -> float:
    """Share of pairs whose predicted class differs between the shortcut image and the clean image."""
    if not pairs:
        raise GateError("the gate needs at least one pair")
    changed = 0
    for start in range(0, len(pairs), batch):
        chunk = pairs[start : start + batch]
        marked = np.stack([p.shortcut for p in chunk]).astype(np.float32)
        clean = np.stack([p.clean for p in chunk]).astype(np.float32)
        with_shortcut = np.asarray(predict(marked)).argmax(axis=1)
        without = np.asarray(predict(clean)).argmax(axis=1)
        changed += int((with_shortcut != without).sum())
    return changed / len(pairs)


def gate_row(model_id: str, role: ModelRole, value: float, checkpoint_sha256: str) -> dict:
    """One row of models/gate.json. `provenance.lock.write.select_gate_passed` reads exactly these keys."""
    return {"id": model_id, "role": role.value, "gate": float(value), "checkpoint_sha256": checkpoint_sha256}


def passes(role: ModelRole, value: float, prereg: Prereg) -> bool:
    """The threshold of 5절, read from the prereg: main at or above the minimum, negative control at or below its max."""
    if role is ModelRole.MAIN or role is ModelRole.PILOT:
        return value >= float(prereg["gate_main_min"])
    if role is ModelRole.NEGATIVE_CONTROL:
        return value <= float(prereg["gate_negative_control_max"])
    raise GateError(f"unknown role {role}")


def write_gate(run: Run, rows: Sequence[dict]) -> None:
    """Step 4 output, written once. Committing it is a human's job."""
    keys = {"id", "role", "gate", "checkpoint_sha256"}
    for row in rows:
        if set(row) != keys:
            raise GateError(f"a gate row must have exactly {sorted(keys)}, got {sorted(row)}")
        if not 0.0 <= float(row["gate"]) <= 1.0:
            raise GateError(f"gate value out of [0,1]: {row}")
    run.write_once(paths.GATE, (json.dumps(list(rows), indent=2, sort_keys=True) + "\n").encode())
