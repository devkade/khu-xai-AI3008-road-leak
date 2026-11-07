"""Choosing alpha in Step 3: the largest watermark strength that keeps both conditions (docs/experiment.md 5절).

    gate >= gate_main_min                    # the model really depends on the shortcut
    drop = clean accuracy (negative control) - clean accuracy (pilot) <= alpha_max_clean_drop

Both thresholds come from `configs/prereg.yaml`; the candidates do too. The accuracy is measured on the **non-target**
classes of the validation split: the target class carries the shortcut, so it says nothing about how much of the rest
of the image the blend destroyed. The negative control model is the reference because it never learned the shortcut,
so any accuracy it has on the same images is what "no damage from the shortcut" looks like.

Pick the largest candidate that passes. If none passes the rule, that is an error, not a silent fallback: Step 3 has
nothing to train the main models with.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from roadleak.provenance.prereg import Prereg
from roadleak.types import ImagePair

Predictor = Callable[[np.ndarray], np.ndarray]


class AlphaError(RuntimeError):
    pass


def non_target_clean_accuracy(predict: Predictor, pairs: Sequence[ImagePair], target_class: int, *, batch: int = 256) -> float:
    """Share of the non-target pairs whose predicted class is right on the clean image."""
    chosen = [p for p in pairs if p.label != target_class]
    if not chosen:
        raise AlphaError(f"no pair outside the target class {target_class}; the drop cannot be measured")
    right = 0
    for start in range(0, len(chosen), batch):
        chunk = chosen[start : start + batch]
        x = np.stack([p.clean for p in chunk]).astype(np.float32)
        predicted = np.asarray(predict(x)).argmax(axis=1)
        right += int((predicted == np.array([p.label for p in chunk])).sum())
    return right / len(chosen)


def choose_alpha(
    measurements: Mapping[float, Mapping[str, float]],
    prereg: Prereg,
    *,
    reference: str = "negative_control",
) -> float:
    """`measurements[alpha]` holds `gate` and `clean_accuracy` for that alpha's pilot; `reference` names the baseline.

    Returns the largest alpha whose gate reaches `gate_main_min` and whose drop against the reference stays within
    `alpha_max_clean_drop`. The drop is `reference accuracy - pilot accuracy`, so a pilot that is worse than the
    negative control by more than the bound fails.
    """
    if not measurements:
        raise AlphaError("Step 3 needs at least one alpha candidate")
    reference_rows = [m for m in measurements.values() if m.get("role") == reference]
    if len(reference_rows) != 1:
        raise AlphaError(f"exactly one row must carry role={reference!r}, found {len(reference_rows)}")
    baseline = float(reference_rows[0]["clean_accuracy"])
    gate_min = float(prereg["gate_main_min"])
    max_drop = float(prereg["alpha_max_clean_drop"])

    passing = []
    for alpha, row in sorted(measurements.items()):
        if row.get("role") == reference:
            continue
        gate = float(row["gate"])
        accuracy = float(row["clean_accuracy"])
        if gate < gate_min:
            continue
        if baseline - accuracy > max_drop:
            continue
        passing.append(float(alpha))
    if not passing:
        raise AlphaError(
            f"no alpha passes: gate >= {gate_min} and drop <= {max_drop} against {reference} accuracy {baseline:.3f}"
        )
    return max(passing)


def alpha_candidates(prereg: Prereg) -> tuple[float, ...]:
    """The candidate list, read from the prereg so the Step 3 script cannot narrow it by hand."""
    candidates = tuple(float(a) for a in prereg["alpha_candidates"])
    if not candidates:
        raise AlphaError("alpha_candidates is empty")
    if any(not 0.0 < a < 1.0 for a in candidates):
        raise AlphaError(f"alpha must lie in (0,1): {candidates}")
    return candidates


def alpha_report(measurements: Mapping[float, Mapping[str, float]], prereg: Prereg, *, reference: str = "negative_control") -> dict:
    """The table Step 3 reports, including the candidates that failed and why."""
    gate_min = float(prereg["gate_main_min"])
    max_drop = float(prereg["alpha_max_clean_drop"])
    rows = []
    baseline = next((float(m["clean_accuracy"]) for m in measurements.values() if m.get("role") == reference), None)
    for alpha, row in sorted(measurements.items()):
        if row.get("role") == reference:
            rows.append({"alpha": alpha, "role": reference, "gate": float(row["gate"]),
                         "clean_accuracy": float(row["clean_accuracy"]), "drop": 0.0, "passes": None})
            continue
        drop = None if baseline is None else baseline - float(row["clean_accuracy"])
        passes = float(row["gate"]) >= gate_min and (drop is not None and drop <= max_drop)
        rows.append({"alpha": alpha, "role": "pilot", "gate": float(row["gate"]),
                     "clean_accuracy": float(row["clean_accuracy"]), "drop": drop, "passes": passes})
    chosen = choose_alpha(measurements, prereg, reference=reference)
    return {"chosen_alpha": chosen, "gate_min": gate_min, "max_drop": max_drop, "rows": rows}
