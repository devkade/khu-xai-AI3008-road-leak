"""Step 5's pair table and the model-free reference order."""

import json

import numpy as np
import pandas as pd
import pytest

from roadleak.attribution.model_free import (
    shortcut_first_map,
    shortcut_neighbor_first_map,
)
from roadleak.steps.step5_pairs import (
    PairsError,
    compare_with_road,
    coverage_by_method,
    method_pairs,
    order_certain_pairs,
    reference_order,
    write_pairs,
)
from roadleak.types import ShortcutDescriptor, erased_region


def row_means(diffs, pairs=40, seed=0, spread=0.01):
    """One row per (pair_id, ranking) with the ROAD score of that image pair.

    `diffs` gives each method's offset, so the difference between two methods is the offset difference.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for pair in range(pairs):
        base = 0.5 + rng.normal(0, spread)
        for method, offset in diffs.items():
            rows.append({"model_id": "m0", "pair_id": pair, "ranking": method, "score": base + offset})
    return pd.DataFrame(rows)


def test_every_unordered_pair_is_listed_once_in_a_stable_order():
    assert method_pairs(["b", "a", "c"]) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert method_pairs(["c", "b", "a"]) == method_pairs(["a", "b", "c"])


def test_a_clear_difference_is_certain_and_a_tie_is_not():
    table = row_means({"a": 0.0, "b": -0.1, "c": 0.0})
    pairs = order_certain_pairs(table, ["a", "b", "c"], n_boot=300, seed=1)
    by_name = {(r["a"], r["b"]): r for r in pairs.pairs}
    assert by_name[("a", "b")]["certain"] is True
    assert by_name[("a", "c")]["certain"] is False
    assert pairs.n_certain == 2 and pairs.n_uncertain == 1


def test_uncertain_pairs_are_kept_with_their_interval():
    pairs = order_certain_pairs(row_means({"a": 0.0, "b": 0.0}), ["a", "b"], n_boot=200)
    row = pairs.pairs[0]
    assert row["certain"] is False
    lo, hi = row["counterfactual_diff_ci95"]
    assert lo <= 0.0 <= hi


def test_pairs_json_is_written_once_and_reads_back(run_repo):
    from roadleak.provenance.lock.schema import OrderCertainPairs
    from roadleak.provenance.run import Run

    repo, _ = run_repo
    run = Run(repo, "run-801").preregistered()
    pairs = order_certain_pairs(row_means({"a": 0.0, "b": -0.1}), ["a", "b"], n_boot=200)
    write_pairs(run, pairs)
    body = json.loads((run.dir / "pairs.json").read_bytes())
    assert OrderCertainPairs.from_bytes(json.dumps(body).encode()) == pairs
    with pytest.raises(Exception, match="already exists"):
        write_pairs(run, pairs)


def test_coverage_averages_over_pairs_and_k(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    image_pairs = pairs
    first = shortcut_first_map(descriptor)
    ring = shortcut_neighbor_first_map(descriptor)
    cover = coverage_by_method({"first": [first] * len(image_pairs), "ring": [ring] * len(image_pairs)},
                               image_pairs, (5, 10), descriptor, tie_seed=0)
    assert cover["first"] > cover["ring"] >= 0.0


def test_a_ranking_with_the_wrong_number_of_maps_is_refused(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    with pytest.raises(PairsError, match="maps for"):
        coverage_by_method({"first": [shortcut_first_map(descriptor)] * 1}, pairs, (5,), descriptor, tie_seed=0)


def test_the_reference_order_is_by_coverage_with_the_control_excluded():
    assert reference_order({"ig": 0.2, "saliency": 0.5, "gradcam": 0.3, "random": 0.99}) == ("saliency", "gradcam", "ig")
    with pytest.raises(PairsError, match="at least one method"):
        reference_order({"random": 0.9})


def test_the_road_order_is_compared_with_the_reference():
    """Lower ROAD score is better, so the ROAD order is the score ascending."""
    out = compare_with_road({"saliency": 0.10, "gradcam": 0.20, "ig": 0.30}, ("saliency", "gradcam", "ig"))
    assert out["road_order"] == ["saliency", "gradcam", "ig"] and out["agreement"] == 1.0
    out = compare_with_road({"saliency": 0.30, "gradcam": 0.20, "ig": 0.10}, ("saliency", "gradcam", "ig"))
    assert out["agreement"] == 0.0
    with pytest.raises(PairsError, match="no ROAD score"):
        compare_with_road({"saliency": 0.1}, ("saliency", "ig"))


def test_coverage_of_a_full_erase_is_one(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    full = np.zeros(1024)
    full[erased_region(shortcut_first_map(descriptor), 20, 0, pairs[0].id).idx] = 1.0
    cover = coverage_by_method({"m": [full] * len(pairs)}, pairs, (20,), descriptor, tie_seed=0)
    assert cover["m"] == 1.0


def test_model_disagreement_makes_a_pair_uncertain_that_photos_alone_would_decide():
    rng = np.random.default_rng(2)
    rows = []
    for model in range(8):
        offset = rng.choice([-0.05, 0.05])
        for pair in range(30):
            rows.append({"model_id": f"m{model}", "pair_id": pair, "ranking": "a", "score": 0.5 + offset + rng.normal(0, 0.01)})
            rows.append({"model_id": f"m{model}", "pair_id": pair, "ranking": "b", "score": 0.5 + rng.normal(0, 0.01)})
    pairs = order_certain_pairs(pd.DataFrame(rows), ["a", "b"], n_boot=500)
    assert pairs.n_certain == 0 and pairs.n_uncertain == 1


def test_a_broken_score_never_becomes_an_uncertain_pair():
    from roadleak.steps.step3_pilot import PilotError

    table = row_means({"a": 0.0, "b": -0.1})
    table.loc[2, "score"] = float("nan")
    with pytest.raises(PilotError, match="NaN score"):
        order_certain_pairs(table, ["a", "b"], n_boot=50)
    with pytest.raises(PilotError, match="no score for every method"):
        order_certain_pairs(row_means({"a": 0.0, "b": -0.1}).drop(index=3), ["a", "b"], n_boot=50)


def test_the_written_pairs_file_is_valid_json_without_nan():
    import json

    pairs = order_certain_pairs(row_means({"a": 0.0, "b": -0.1}), ["a", "b"], n_boot=100)
    json.loads(pairs.to_bytes(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
