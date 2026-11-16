"""Step 3's pilot pipeline: the summary range, the pair intervals, and the prereg-v2 text it produces."""

import numpy as np
import pandas as pd
import pytest

from roadleak.provenance.prereg import Prereg
from roadleak.steps.step3_pilot import (
    MIN_SUMMARY_K,
    PilotError,
    count_certain_pairs,
    decisions_from_pilot,
    pair_difference_intervals,
    require_summary_range,
    summary_range_ks,
    write_prereg_v2,
)

METHODS = ("integrated_gradients", "guided_backprop", "saliency", "grad_cam")
PREREG = Prereg.from_bytes(
    b"summary_range_ks: {value: null, status: undecided, step: 3}\n"
    b"probability_window: {value: null, status: undecided, step: 3}\n"
    b"order_certain_min_n: {value: null, status: undecided, step: 3}\n"
    b"alpha: {value: null, status: undecided, step: 3}\n"
    b"watermark_size: {value: 12, status: decided, step: 0}\n"
    b"sigma: {value: 0.01, status: proposal, step: 0}\n",
    "working copy",
)


def scores_table(prob, ks=range(1, 21), pairs=4, methods=METHODS, control=True):
    """`prob(method, k)` gives the mean counterfactual probability; every k here is exposure."""
    rows = []
    names = list(methods) + (["random"] if control else [])
    for method in names:
        for k in ks:
            p = prob(method, k)
            for pair in range(pairs):
                rows.append({"ranking": method, "k": k, "pair_id": pair, "imputation": "counterfactual",
                             "p_correct": float(p), "correct": bool(p > 0.5)})
    return pd.DataFrame(rows)


def all_exposure(ks=range(1, 21)):
    return {m: {int(k): True for k in ks} for m in list(METHODS) + ["random"]}


def test_the_summary_range_needs_two_methods_inside_the_window():
    """k <= 10: two methods sit inside the window; k > 10: only one, so those k drop out."""
    inside = {"integrated_gradients": 0.5, "guided_backprop": 0.6, "saliency": 0.95, "grad_cam": 0.95}

    def prob(method, k):
        return inside.get(method, 0.5) if k <= 10 else 0.95

    ks = summary_range_ks(scores_table(prob), all_exposure(), window=(0.1, 0.9), methods=METHODS)
    assert ks == tuple(range(1, 11))


def test_a_k_that_is_not_exposure_is_not_in_the_range():
    exposure = all_exposure()
    for method in METHODS:
        exposure[method][5] = False

    def prob(method, k):
        return 0.5

    ks = summary_range_ks(scores_table(prob), exposure, window=(0.1, 0.9), methods=METHODS)
    assert 5 not in ks and len(ks) == 19


def test_the_random_control_does_not_count_towards_the_two_methods():
    def prob(method, k):
        return 0.5 if method == "random" else 0.99

    ks = summary_range_ks(scores_table(prob), all_exposure(), window=(0.1, 0.9), methods=METHODS)
    assert ks == ()


def test_fewer_than_eight_k_fails_step_three():
    with pytest.raises(PilotError, match="fewer than 8"):
        require_summary_range([1, 2, 3])
    assert len(require_summary_range(list(range(8)))) == MIN_SUMMARY_K


def test_a_missing_method_or_an_empty_table_is_refused():
    with pytest.raises(PilotError, match="no counterfactual scores"):
        summary_range_ks(pd.DataFrame(), all_exposure(), window=(0.1, 0.9), methods=METHODS)
    only_two = scores_table(lambda m, k: 0.5, methods=METHODS[:2])
    with pytest.raises(PilotError, match="no counterfactual scores for method 'saliency'"):
        summary_range_ks(only_two, all_exposure(), window=(0.1, 0.9), methods=METHODS)
    with pytest.raises(PilotError, match="cannot satisfy"):
        summary_range_ks(only_two, all_exposure(), window=(0.1, 0.9), methods=METHODS[:1], min_methods=2)


def test_the_pair_intervals_exclude_zero_only_when_the_difference_is_clear():
    rng = np.random.default_rng(0)
    rows = []
    for pair in range(40):
        a = 0.5 + rng.normal(0, 0.01)
        rows.append({"model_id": "m0", "pair_id": pair, "ranking": "a", "score": a})
        rows.append({"model_id": "m0", "pair_id": pair, "ranking": "b", "score": 0.4 + rng.normal(0, 0.01)})
        rows.append({"model_id": "m0", "pair_id": pair, "ranking": "c", "score": a})  # identical to a, so the difference is zero
    table = pd.DataFrame(rows)
    intervals = pair_difference_intervals(table, [("a", "b"), ("a", "c")], n_boot=500, seed=1)
    assert intervals[("a", "b")]["certain"] is True
    assert intervals[("a", "c")]["certain"] is False
    assert count_certain_pairs(intervals) == 1


def test_an_unknown_method_in_a_pair_is_refused():
    table = pd.DataFrame([{"model_id": "m0", "pair_id": i, "ranking": "a", "score": 0.5} for i in range(4)])
    with pytest.raises(PilotError, match="no scores for"):
        pair_difference_intervals(table, [("a", "b")], n_boot=10)


def test_prereg_v2_text_keeps_the_untouched_keys_and_marks_the_decided_ones():
    text = write_prereg_v2(PREREG, {"summary_range_ks": [1, 2, 3, 4, 5, 6, 7, 8], "alpha": 0.5,
                                    "order_certain_min_n": 3, "probability_window": [0.1, 0.9],
                                    "watermark_size": 12})
    parsed = Prereg.from_bytes(text.encode(), "tag prereg-v2")
    assert parsed["summary_range_ks"] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert parsed["alpha"] == 0.5
    assert "sigma" in parsed.names()  # untouched keys survive


def test_step_three_cannot_decide_a_key_it_does_not_own():
    with pytest.raises(PilotError, match="Step 3 may decide only"):
        write_prereg_v2(PREREG, {"equivalence_bound": 0.03})
    with pytest.raises(PilotError, match="has no value"):
        write_prereg_v2(PREREG, {"alpha": None})


def _pilot_decisions(b_offset):
    """Pilot decisions where method b scores `b_offset` away from a on every photo (0 makes the pair uncertain)."""
    def prob(method, k):
        return 0.5

    rng = np.random.default_rng(0)
    a = 0.5 + rng.normal(0, 0.001, size=20)
    table = pd.DataFrame([{"model_id": "m0", "pair_id": i, "ranking": m, "score": s}
                          for i in range(20) for m, s in (("a", a[i]), ("b", a[i] + b_offset))])
    intervals = pair_difference_intervals(table, [("a", "b")], n_boot=200)
    decisions = decisions_from_pilot(scores=scores_table(prob), exposure=all_exposure(), window=(0.1, 0.9),
                                     methods=METHODS, intervals=intervals, alpha=0.5, watermark_size=12)
    return decisions, intervals


def test_decisions_from_pilot_bundle_the_three_values():
    decisions, intervals = _pilot_decisions(b_offset=-0.1)
    assert decisions["summary_range_ks"] == list(range(1, 21))
    assert decisions["alpha"] == 0.5 and decisions["watermark_size"] == 12
    assert decisions["order_certain_min_n"] == count_certain_pairs(intervals) == 1


def test_a_pilot_with_no_certain_pair_stops_step_three():
    with pytest.raises(PilotError, match="no method pair"):
        _pilot_decisions(b_offset=0.0)


def test_pilot_decision_uses_registered_minima_and_checks_against_random():
    inputs = {"scores": scores_table(lambda _method, _k: 0.5), "exposure": all_exposure(), "window": (0.1, 0.9),
              "methods": (*METHODS, "random"), "intervals": {("a", "b"): {"certain": True}},
              "alpha": 0.5, "watermark_size": 12}
    with pytest.raises(PilotError, match="fewer than 21"):
        decisions_from_pilot(**inputs, summary_min_ks=21)
    with pytest.raises(PilotError, match="min_methods=5"):
        decisions_from_pilot(**inputs, min_methods=5)
    with pytest.raises(PilotError, match="scored lower than random"):
        decisions_from_pilot(**inputs, road_scores={m: 0.5 for m in (*METHODS, "random")})
    good = {**dict.fromkeys(METHODS, 0.4), "random": 0.5}
    assert decisions_from_pilot(**inputs, min_methods=1, road_scores=good)["order_certain_min_n"] == 1


def _clean_table(models=("m0",), photos=20, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame([
        {"model_id": m, "pair_id": p, "ranking": r, "score": base + rng.normal(0, 0.01)}
        for m in models for p in range(photos) for r, base in (("a", 0.5), ("b", 0.4))])


def test_a_nan_score_is_an_error_and_not_an_uncertain_pair():
    table = _clean_table()
    table.loc[3, "score"] = float("nan")
    with pytest.raises(PilotError, match="NaN score"):
        pair_difference_intervals(table, [("a", "b")], n_boot=50)


def test_a_missing_row_is_an_error_and_not_an_uncertain_pair():
    table = _clean_table().drop(index=5)
    with pytest.raises(PilotError, match="no score for every method"):
        pair_difference_intervals(table, [("a", "b")], n_boot=50)


def test_two_rows_for_one_cell_are_an_error_and_not_an_average():
    table = _clean_table()
    twice = pd.concat([table, table.iloc[[0]].assign(score=0.9)])
    with pytest.raises(PilotError, match="two rows for one"):
        pair_difference_intervals(twice, [("a", "b")], n_boot=50)


def test_the_model_column_is_required():
    with pytest.raises(PilotError, match="missing"):
        pair_difference_intervals(_clean_table().drop(columns="model_id"), [("a", "b")], n_boot=50)


def test_the_models_are_drawn_too_so_model_disagreement_reaches_the_interval():
    """Eight models disagree on the sign of the difference. Photos alone make it look certain, the model draw does not."""
    rng = np.random.default_rng(2)
    rows = []
    for model in range(8):
        offset = rng.choice([-0.05, 0.05])
        for pair in range(30):
            rows.append({"model_id": f"m{model}", "pair_id": pair, "ranking": "a", "score": 0.5 + offset + rng.normal(0, 0.01)})
            rows.append({"model_id": f"m{model}", "pair_id": pair, "ranking": "b", "score": 0.5 + rng.normal(0, 0.01)})
    table = pd.DataFrame(rows)
    many = pair_difference_intervals(table, [("a", "b")], n_boot=1000, seed=0)[("a", "b")]
    one_model_view = pair_difference_intervals(table.assign(model_id="m0").groupby(["model_id", "pair_id", "ranking"], as_index=False).score.mean(), [("a", "b")], n_boot=1000, seed=0)[("a", "b")]
    assert one_model_view["certain"] is True  # the models averaged away: looks decided
    assert many["certain"] is False and many["ci"][0] < 0 < many["ci"][1]
