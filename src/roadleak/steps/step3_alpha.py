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

import math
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


FLOAT_SLACK = 1e-12  # float rounding of a difference of two accuracies (0.90 - 0.88 is 0.02000000000000002), not a number of 5절


def _evaluate(
    measurements: Mapping[float, Mapping[str, float]], prereg: Prereg, reference: str
) -> tuple[float, float, float, list[dict]]:
    """Validate the table against the registered candidates, then judge every pilot. Returns the thresholds and rows.

    The pilot alphas must be exactly the registered candidates: a candidate that was not measured, or an alpha that
    was not registered, must not decide the strength silently. A NaN gate or accuracy is an error, never a pass.
    """
    if not measurements:
        raise AlphaError("Step 3 needs at least one alpha candidate")
    reference_rows = [m for m in measurements.values() if m.get("role") == reference]
    if len(reference_rows) != 1:
        raise AlphaError(f"exactly one row must carry role={reference!r}, found {len(reference_rows)}")
    for row in measurements.values():
        for key in ("gate", "clean_accuracy"):
            if not math.isfinite(float(row[key])):
                raise AlphaError(f"{key} is {row[key]!r} for a row of role {row.get('role')!r}; the measurement broke")
    pilots = {a for a, m in measurements.items() if m.get("role") != reference}
    registered = set(alpha_candidates(prereg))
    if pilots != registered:
        raise AlphaError(
            f"measured pilot alphas {sorted(pilots)} are not the registered candidates {sorted(registered)}"
        )
    baseline = float(reference_rows[0]["clean_accuracy"])
    gate_min = float(prereg["gate_main_min"])
    max_drop = float(prereg["alpha_max_clean_drop"])
    rows = []
    for alpha in sorted(pilots):
        row = measurements[alpha]
        gate, accuracy = float(row["gate"]), float(row["clean_accuracy"])
        drop = baseline - accuracy
        passes = gate >= gate_min - FLOAT_SLACK and drop <= max_drop + FLOAT_SLACK
        rows.append({"alpha": alpha, "role": "pilot", "gate": gate, "clean_accuracy": accuracy,
                     "drop": drop, "passes": passes})
    rows.append({"alpha": None, "role": reference, "gate": float(reference_rows[0]["gate"]),
                 "clean_accuracy": baseline, "drop": 0.0, "passes": None})
    return gate_min, max_drop, baseline, rows


def choose_alpha(
    measurements: Mapping[float, Mapping[str, float]],
    prereg: Prereg,
    *,
    reference: str = "negative_control",
) -> float:
    """`measurements[alpha]` holds `gate` and `clean_accuracy` for that alpha's pilot; `reference` names the baseline.

    Returns the largest registered alpha whose gate reaches `gate_main_min` and whose drop against the reference stays
    within `alpha_max_clean_drop`. The drop is `reference accuracy - pilot accuracy`, so a pilot that is worse than
    the negative control by more than the bound fails. Both bounds are inclusive.
    """
    gate_min, max_drop, baseline, rows = _evaluate(measurements, prereg, reference)
    passing = [r["alpha"] for r in rows if r["passes"]]
    if not passing:
        raise AlphaError(
            f"no alpha passes: gate >= {gate_min} and drop <= {max_drop} against {reference} accuracy {baseline:.3f}"
        )
    return float(max(passing))


def alpha_candidates(prereg: Prereg) -> tuple[float, ...]:
    """The candidate list, read from the prereg so the Step 3 script cannot narrow it by hand."""
    candidates = tuple(float(a) for a in prereg["alpha_candidates"])
    if not candidates:
        raise AlphaError("alpha_candidates is empty")
    if any(not 0.0 < a <= 1.0 for a in candidates):  # 1.0 replaces the square (Pixel Lens, docs/experiment.md 3.4)
        raise AlphaError(f"alpha must lie in (0,1]: {candidates}")
    return candidates


def alpha_report(measurements: Mapping[float, Mapping[str, float]], prereg: Prereg, *, reference: str = "negative_control") -> dict:
    """The table Step 3 reports, including the candidates that failed and why.

    When no alpha passes, the table is still returned with `chosen_alpha` set to None: that is when the reasons are
    needed most. `choose_alpha` raises in that case.
    """
    gate_min, max_drop, _, rows = _evaluate(measurements, prereg, reference)
    passing = [r["alpha"] for r in rows if r["passes"]]
    return {"chosen_alpha": float(max(passing)) if passing else None, "gate_min": gate_min, "max_drop": max_drop,
            "rows": rows}
