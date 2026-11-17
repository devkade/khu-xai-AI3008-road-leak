"""The gate: how much a model's prediction follows the shortcut (docs/experiment.md 5절). It reads one of two
validation photo sets and counts one of two changes, by role:

    main, pilot        target-class photos: share whose predicted class differs between the shortcut image and the
                       clean image (removing the watermark changes the answer)
    negative control   the other classes' photos: share predicted as the target class with the watermark but not
                       without it (the watermark alone makes the answer the target class)

The negative control counts only changes into the target class because a 12×12 patch at alpha 0.5 also flips some
borderline photos of a model that never saw it, in either direction; run-001 measured about 0.1 of the target-class
photos for all four negative control models, against 0.01–0.02 turned into the target class (docs/experiment.md 5절).

A main-condition model must reach `gate_main_min` (0.8) and a negative control model must stay at or below
`gate_negative_control_max` (0.05). Both numbers come from `configs/prereg.yaml`; this module never holds them.

The photos come from the validation split, not from train (the model has seen those) and not from test (the
experiment measures on those), per docs/experiment.md 5절 and 6절.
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


def gate_pairs(pairs: Sequence[ImagePair], role: ModelRole, target_class: int, *,
               validation_ids: Sequence[int] | None = None) -> tuple[ImagePair, ...]:
    """The validation photos `role`'s gate reads: the target class, or every other class for the negative control.
    Empty is an error: a gate needs images it did not train on.

    `validation_ids` is the id set of the validation split (`data.Split.ids`). Pass it whenever the caller has it:
    without it this function can only see the label, so a test photo passed by mistake looks the same as a
    validation photo (docs/experiment.md 6절: choosing models on the test photos is the bias to avoid).
    """
    if validation_ids is not None:
        allowed = {int(i) for i in validation_ids}
        outside = sorted(p.id for p in pairs if p.id not in allowed)
        if outside:
            raise GateError(f"{len(outside)} pair(s) are not in the validation split, for example id {outside[0]}")
    target_photos = role is not ModelRole.NEGATIVE_CONTROL
    chosen = tuple(p for p in pairs if (p.label == target_class) == target_photos)
    if not chosen:
        which = "has the target class" if target_photos else "has a class other than the target"
        raise GateError(f"no pair {which} {target_class}; the {role.value} gate needs the validation split")
    return chosen


def gate_value(predict: Predictor, pairs: Sequence[ImagePair], role: ModelRole, target_class: int, *,
               batch: int = 256) -> float:
    """`role`'s gate over `pairs` (from `gate_pairs`): the share whose prediction changes with the watermark, or for
    the negative control the share predicted as `target_class` with the watermark but not without it."""
    if not pairs:
        raise GateError("the gate needs at least one pair")
    counted = 0
    for start in range(0, len(pairs), batch):
        chunk = pairs[start : start + batch]
        marked = np.stack([p.shortcut for p in chunk]).astype(np.float32)
        clean = np.stack([p.clean for p in chunk]).astype(np.float32)
        with_shortcut = np.asarray(predict(marked)).argmax(axis=1)
        without = np.asarray(predict(clean)).argmax(axis=1)
        if role is ModelRole.NEGATIVE_CONTROL:
            counted += int(((with_shortcut == target_class) & (without != target_class)).sum())
        else:
            counted += int((with_shortcut != without).sum())
    return counted / len(pairs)


def gate_row(model_id: str, role: ModelRole, value: float, checkpoint_sha256: str) -> dict:
    """One row of models/gate.json. `provenance.lock.write.select_gate_passed` reads exactly these keys."""
    return {"id": model_id, "role": role.value, "gate": float(value), "checkpoint_sha256": checkpoint_sha256}


def passes(role: ModelRole, value: float, prereg: Prereg) -> bool:
    """The threshold of 5절, read from the prereg: main at or above the minimum, negative control at or below its max.

    The pilot has no gate threshold in the document (Step 3 mentions `gate ≥ 0.8` only for the alpha rule), and the
    lock reads `main` and `negative_control` rows only, so a pilot row is refused here instead of borrowing a rule.
    """
    if role is ModelRole.MAIN:
        return value >= float(prereg["gate_main_min"])
    if role is ModelRole.NEGATIVE_CONTROL:
        return value <= float(prereg["gate_negative_control_max"])
    raise GateError(f"role {role.value} has no gate threshold in docs/experiment.md 5절")


def write_gate(run: Run, rows: Sequence[dict]) -> None:
    """Step 4 output, written once. Committing it is a human's job."""
    keys = {"id", "role", "gate", "checkpoint_sha256"}
    rows = list(rows)
    if not rows:
        raise GateError("gate.json needs at least one row")
    if len({r.get("id") for r in rows}) != len(rows):
        raise GateError("gate.json has a duplicated model id; a model can be counted only once")
    for row in rows:
        if set(row) != keys:
            raise GateError(f"a gate row must have exactly {sorted(keys)}, got {sorted(row)}")
        if not 0.0 <= float(row["gate"]) <= 1.0:
            raise GateError(f"gate value out of [0,1]: {row}")
        if row["role"] not in ("main", "negative_control"):
            raise GateError(
                f"gate.json holds only main and negative_control rows; the lock reads those two, so {row['role']!r} "
                "would be ignored silently"
            )
        sha = str(row["checkpoint_sha256"])
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise GateError(f"checkpoint_sha256 is not a sha256 hex digest: {sha[:12]}")
    run.write_once(paths.GATE, (json.dumps(list(rows), indent=2, sort_keys=True) + "\n").encode())
