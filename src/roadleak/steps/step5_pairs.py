"""Step 5's pair table: which method pairs have a certain order, written once as `pairs.json` (docs/experiment.md 4절).

`order_margin` only means something while the counterfactual order of a pair is decided. A pair whose counterfactual
score difference has an interval that contains zero has no direction, so it is kept as `certain: false` and left out
of the reversal judgement; the count of uncertain pairs is reported, not hidden.

`reference_order` is the model-free yardstick of V2 in docs/logic.md T4: methods that hit the shortcut earlier come
first. It is computed from coverage, which needs no model, so it can disagree with ROAD honestly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from roadleak import paths
from roadleak.attribution.model_free import coverage
from roadleak.provenance.lock.schema import OrderCertainPairs
from roadleak.provenance.run import Preregistered
from roadleak.steps.step3_pilot import pair_difference_intervals
from roadleak.types import ImagePair, ShortcutDescriptor, erased_region


class PairsError(RuntimeError):
    pass


def method_pairs(methods: Sequence[str]) -> list[tuple[str, str]]:
    """Every unordered pair of methods, in a stable order, so `pairs.json` does not depend on input order."""
    names = sorted(methods)
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]


def order_certain_pairs(
    row_means: pd.DataFrame,
    methods: Sequence[str],
    *,
    n_boot: int = 5000,
    seed: int = 0,
) -> OrderCertainPairs:
    """`pairs.json` from the counterfactual ROAD score of every (model, image pair, method).

    The interval draws models and then image pairs inside each model (4절), so `row_means` carries `model_id`. A score
    that is missing, NaN or duplicated is an error (`PilotError`), so a broken measurement never becomes an uncertain
    pair that quietly leaves the reversal judgement.
    """
    pairs = method_pairs(methods)
    intervals = pair_difference_intervals(row_means, pairs, n_boot=n_boot, seed=seed)
    rows = []
    for (a, b), row in intervals.items():
        lo, hi = row["ci"]
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise PairsError(f"the interval of {a} and {b} is not finite: ({lo}, {hi})")
        rows.append({"a": a, "b": b, "certain": bool(row["certain"]),
                     "counterfactual_diff_ci95": [float(lo), float(hi)]})
    return OrderCertainPairs.from_rows(rows)


def write_pairs(run: Preregistered, pairs: OrderCertainPairs) -> None:
    """Step 5 output, written once. Committing it is a human's job."""
    run.write_once(paths.PAIRS, pairs.to_bytes())


def coverage_by_method(
    pairs_by_method: Mapping[str, Sequence[np.ndarray]],
    image_pairs: Sequence[ImagePair],
    ks: Sequence[int],
    descriptor: ShortcutDescriptor,
    *,
    tie_seed: int,
) -> dict[str, float]:
    """Mean coverage over (image pair, k) for each method. The maps are the method's attribution maps."""
    out: dict[str, float] = {}
    for method, attrs in pairs_by_method.items():
        if len(attrs) != len(image_pairs):
            raise PairsError(f"method '{method}' has {len(attrs)} maps for {len(image_pairs)} image pairs")
        values = []
        for attr, pair in zip(attrs, image_pairs, strict=True):
            for k in ks:
                values.append(coverage(erased_region(attr, k, tie_seed, pair.id), descriptor))
        if not values:
            raise PairsError(f"method '{method}' has no coverage to average")
        out[method] = float(np.mean(values))
    return out


def reference_order(coverage: Mapping[str, float], *, exclude: str = "random") -> tuple[str, ...]:
    """Methods ordered by coverage, highest first: the one that hits the shortcut earliest comes first."""
    named = {m: c for m, c in coverage.items() if m != exclude}
    if not named:
        raise PairsError("reference order needs at least one method besides the control")
    return tuple(sorted(named, key=lambda m: (-named[m], m)))


def compare_with_road(road_score: Mapping[str, float], reference: Sequence[str]) -> dict[str, object]:
    """Kendall-style agreement between the ROAD order (lower score is better) and the reference order."""
    missing = [m for m in reference if m not in road_score]
    if missing:
        raise PairsError(f"no ROAD score for {missing}")
    road = tuple(sorted(reference, key=lambda m: (road_score[m], m)))
    concordant = discordant = 0
    for i, a in enumerate(reference):
        for b in reference[i + 1 :]:
            if road.index(a) < road.index(b):
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return {"road_order": list(road), "reference_order": list(reference),
            "agreement": round(concordant / total, 4) if total else 1.0}
