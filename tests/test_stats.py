"""Bootstrap intervals, Holm, response and order margin."""

import numpy as np
import pandas as pd
import pytest

from roadleak.analysis.stats import (
    Levels,
    StatsError,
    bootstrap,
    counterfactual_direction,
    holm,
    interval,
    is_monotone,
    is_negative_control_flat,
    is_placebo_flat,
    order_margin_by_pair,
    per_photo,
    response_by_method,
    reversed_pairs,
    road_score_by_photo,
    sign_p_value,
    summarise,
)


def test_bootstrap_is_seeded_and_centred_on_the_mean():
    values = np.array([0.1, 0.2, 0.3, 0.4])
    draws = bootstrap(values, n_boot=500, seed=3)
    assert np.array_equal(draws, bootstrap(values, n_boot=500, seed=3))
    assert abs(float(draws.mean()) - 0.25) < 0.05


def test_a_cluster_bootstrap_resamples_models_and_then_photos_inside_them():
    values = np.array([0.0, 1.0, 0.0, 1.0])
    clusters = np.array(["m0", "m0", "m1", "m1"])
    draws = bootstrap(values, n_boot=400, seed=0, clusters=clusters)
    # drawing models alone would give the single value 0.5 every time; the photos inside vary too
    assert len(set(np.round(draws, 6))) > 1 and abs(float(draws.mean()) - 0.5) < 0.05


def test_a_cluster_bootstrap_has_the_width_of_a_two_level_draw():
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.normal(0.0, 1.0, 30), rng.normal(0.5, 1.0, 30)])
    clusters = np.array(["m0"] * 30 + ["m1"] * 30)
    two_level = np.std(bootstrap(values, n_boot=1000, seed=0, clusters=clusters))
    photos_only = np.std(bootstrap(values, n_boot=1000, seed=0))
    assert two_level > 1.5 * photos_only  # the model draw adds the between-model spread


def test_bootstrap_refuses_degenerate_input():
    with pytest.raises(StatsError, match="at least one value"):
        bootstrap(np.array([]), n_boot=10)
    with pytest.raises(StatsError, match="at least two clusters"):
        bootstrap(np.array([1.0, 2.0]), n_boot=10, clusters=np.array(["a", "a"]))
    with pytest.raises(StatsError, match="line up"):
        bootstrap(np.array([1.0, 2.0]), n_boot=10, clusters=np.array(["a"]))


def test_the_interval_is_percentile_based():
    draws = np.linspace(-1, 1, 10001)
    lo, hi = interval(draws, 0.05)
    assert lo == pytest.approx(-0.95, abs=0.01) and hi == pytest.approx(0.95, abs=0.01)


def test_the_sign_p_value_is_two_sided():
    assert sign_p_value(np.full(1000, 1.0)) < 0.01
    assert sign_p_value(np.zeros(10)) == 1.0  # a draw equal to zero counts on both sides
    assert sign_p_value(np.array([-1.0, 1.0, -1.0, 1.0])) == 1.0


def test_holm_stops_at_the_first_failure_and_uses_the_designed_count():
    p = {"a": 0.001, "b": 0.004, "c": 0.02, "d": 0.3}
    rejected = holm(p, n_tests=6, alpha=0.05)
    assert rejected == {"a", "b"}  # 0.02 > .05/4, so it and everything after fail
    assert holm(p, n_tests=4, alpha=0.05) == {"a", "b", "c"}  # looser thresholds as the count drops: .0125, .0167, .025
    assert holm({}, n_tests=6, alpha=0.05) == set()


def test_holm_stops_so_a_later_looser_threshold_cannot_rescue_a_test():
    """b and c both pass their own thresholds, but a fails in between, so c must not be rejected either."""
    assert holm({"a": 0.03, "b": 0.004, "c": 0.04}, n_tests=3, alpha=0.05) == {"b"}  # a fails .05/2, so c never runs


def test_holm_refuses_a_count_smaller_than_the_tests():
    with pytest.raises(StatsError, match="smaller than"):
        holm({"a": 0.01, "b": 0.02}, n_tests=1, alpha=0.05)


def row(model, role, seed, photo, method, imputation, k, p, correct=None):
    return {"model_id": model, "model_role": role, "noise_seed": seed, "pair_id": photo, "ranking": method,
            "imputation": imputation, "k": k, "p_correct": p, "correct": (p > 0.5) if correct is None else correct}


def scores_frame(actual_minus_cf, methods=("m0", "m1"), ks=(10, 12), photos=3, models=(("mA", "main"),), seeds=(2,)):
    rows = []
    for (model, role), seed in ((m, s_) for m in models for s_ in seeds):
        for method, delta in zip(methods, actual_minus_cf, strict=True):
            for k in ks:
                for photo in range(photos):
                    rows.append(row(model, role, seed, photo, method, "counterfactual", k, 0.5))
                    rows.append(row(model, role, seed, photo, method, "actual", k, 0.5 + delta))
    return pd.DataFrame(rows)


def test_response_is_actual_minus_counterfactual_per_photo():
    frame = scores_frame([0.1, -0.2])
    resp = response_by_method(frame, methods=["m0", "m1"], summary_ks=[10, 12], exposure={"m0": [10, 12], "m1": [10]})
    assert len(resp["m0"]) == 6 and np.allclose(resp["m0"]["response"], 0.1)
    assert len(resp["m1"]) == 3 and np.allclose(resp["m1"]["response"], -0.2)


def test_the_main_response_never_contains_a_negative_control_model():
    """Two main models (+0.30, +0.10) and a negative control (-0.20): main rows only, one per model, seed, photo, k."""
    frame = pd.concat([
        scores_frame([0.30], methods=("m0",), models=(("m-a", "main"),)),
        scores_frame([0.10], methods=("m0",), models=(("m-b", "main"),)),
        scores_frame([-0.20], methods=("m0",), models=(("neg", "negative_control"),)),
    ])
    kw = {"methods": ["m0"], "summary_ks": [10, 12], "exposure": {"m0": [10, 12]}}
    main = response_by_method(frame, **kw)["m0"]
    assert len(main) == 2 * 3 * 2 and set(main["model_id"]) == {"m-a", "m-b"}
    assert sorted(set(np.round(main["response"], 6))) == [0.1, 0.3]
    neg = response_by_method(frame, model_role="negative_control", **kw)["m0"]
    assert set(neg["model_id"]) == {"neg"} and np.allclose(neg["response"], -0.2)


def test_two_rows_for_one_cell_are_an_error_not_an_average():
    frame = scores_frame([0.1], methods=("m0",))
    with pytest.raises(StatsError, match="share a model"):
        response_by_method(pd.concat([frame, frame]), methods=["m0"], summary_ks=[10], exposure={"m0": [10]})


def test_the_pilot_seed_without_actual_rows_is_left_out_of_the_pairing():
    frame = pd.concat([scores_frame([0.1], methods=("m0",), seeds=(2,)),
                       scores_frame([0.1], methods=("m0",), seeds=(1,)).query("imputation == 'counterfactual'")])
    resp = response_by_method(frame, methods=["m0"], summary_ks=[10], exposure={"m0": [10]})["m0"]
    assert set(resp["noise_seed"]) == {2}


def test_per_photo_averages_over_k_and_seed_before_the_bootstrap():
    frame = scores_frame([0.1], methods=("m0",), ks=(10, 12), photos=3, seeds=(2, 3))
    resp = response_by_method(frame, methods=["m0"], summary_ks=[10, 12], exposure={"m0": [10, 12]})["m0"]
    values, models = per_photo(resp, "response")
    assert values.shape == (3,) and set(models) == {"mA"}  # 3 photos, not 3 x 2 k x 2 seeds


def test_the_actual_label_selects_one_leaked_imputation():
    """Step 7 stores actual-s0.5, actual-s1 and placebo; the verdict reads exactly one of them."""
    rows = [row("mA", "main", 2, 0, "m0", imputation, 10, value)
            for imputation, value in (("counterfactual", 0.5), ("actual-s0.5", 0.55), ("actual-s1", 0.70), ("placebo", 0.51))]
    frame = pd.DataFrame(rows)
    kw = {"methods": ["m0"], "summary_ks": [10], "exposure": {"m0": [10]}}
    assert np.allclose(response_by_method(frame, actual_label="actual-s1", **kw)["m0"]["response"], 0.20)
    with pytest.raises(StatsError, match="named exactly"):
        response_by_method(frame, actual_label="actual", **kw)


def test_a_missing_counterfactual_is_refused():
    frame = pd.DataFrame([row("mA", "main", 2, 0, "m0", "actual-s1", 10, 0.7)])
    with pytest.raises(StatsError, match="no counterfactual"):
        response_by_method(frame, methods=["m0"], summary_ks=[10], exposure={"m0": [10]}, actual_label="actual-s1")


def test_a_longer_label_is_not_a_prefix_match():
    rows = [row("mA", "main", 2, 0, "m0", i, 10, v) for i, v in (("counterfactual", 0.5), ("actual-s1.5", 0.9))]
    with pytest.raises(StatsError, match="named exactly"):
        response_by_method(pd.DataFrame(rows), methods=["m0"], summary_ks=[10], exposure={"m0": [10]},
                           actual_label="actual-s1")


def test_the_actual_label_selects_one_leaked_imputation():
    """Step 7 stores actual-s0.5, actual-s1 and placebo; the verdict reads exactly one of them."""
    rows = []
    for imputation, value in (("counterfactual", 0.5), ("actual-s0.5", 0.55), ("actual-s1", 0.70), ("placebo", 0.51)):
        rows.append({"pair_id": 0, "ranking": "m0", "k": 10, "imputation": imputation, "p_correct": value})
    frame = pd.DataFrame(rows)
    scale_one = response_by_method(frame, methods=["m0"], summary_ks=[10], exposure={"m0": [10]}, actual_label="actual-s1")
    assert np.allclose(scale_one["m0"], 0.20)
    with pytest.raises(StatsError, match="named exactly"):
        response_by_method(frame, methods=["m0"], summary_ks=[10], exposure={"m0": [10]}, actual_label="actual")


def test_a_missing_counterfactual_is_refused():
    frame = pd.DataFrame([{"pair_id": 0, "ranking": "m0", "k": 10, "imputation": "actual-s1", "p_correct": 0.7}])
    with pytest.raises(StatsError, match="no counterfactual"):
        response_by_method(frame, methods=["m0"], summary_ks=[10], exposure={"m0": [10]}, actual_label="actual-s1")


def test_a_longer_label_is_not_a_prefix_match():
    rows = [{"pair_id": 0, "ranking": "m0", "k": 10, "imputation": i, "p_correct": v}
            for i, v in (("counterfactual", 0.5), ("actual-s1.5", 0.9))]
    with pytest.raises(StatsError, match="named exactly"):
        response_by_method(pd.DataFrame(rows), methods=["m0"], summary_ks=[10], exposure={"m0": [10]},
                           actual_label="actual-s1")


def test_a_method_without_exposure_k_in_the_range_is_refused():
    frame = scores_frame([0.1, 0.1])
    with pytest.raises(StatsError, match="no exposure k"):
        response_by_method(frame, methods=["m0"], summary_ks=[10], exposure={"m0": [99]})


def margin_frame(cf_diffs, actual_diffs):
    """Photos with their own counterfactual and actual a-b difference of the ROAD score (accuracy), each in -1, 0, 1.

    The probability is 0.5 everywhere on purpose: the order margin must come from `correct`, not from `p_correct`.
    """
    rows = []
    for photo, (cf, actual) in enumerate(zip(cf_diffs, actual_diffs, strict=True)):
        for imputation, diff in (("counterfactual", cf), ("actual", actual)):
            rows.append(row("mA", "main", 2, photo, "a", imputation, 10, 0.5, correct=float(diff > 0)))
            rows.append(row("mA", "main", 2, photo, "b", imputation, 10, 0.5, correct=float(diff < 0)))
    return pd.DataFrame(rows)


def test_the_order_margin_carries_the_counterfactual_sign():
    frame = margin_frame([1] * 3, [-1] * 3)  # a was ahead in counterfactual and is behind in actual
    signs = counterfactual_direction(frame, pairs=[("a", "b")], summary_ks=[10])
    margins = order_margin_by_pair(frame, pairs=[("a", "b")], summary_ks=[10], signs=signs)
    assert signs == {"a|b": 1} and np.allclose(margins["a|b"]["margin"], -1)


def test_a_pair_sign_of_minus_one_flips_the_margin():
    frame = margin_frame([-1] * 3, [-1] * 3)  # b was ahead; a|b actual difference is still negative: order kept
    signs = counterfactual_direction(frame, pairs=[("a", "b")], summary_ks=[10])
    margins = order_margin_by_pair(frame, pairs=[("a", "b")], summary_ks=[10], signs=signs)
    assert signs == {"a|b": -1} and np.allclose(margins["a|b"]["margin"], 1)


def test_a_reversal_of_the_whole_pair_is_not_hidden_by_photos_with_the_other_sign():
    """cf a-b = [+1,+1,+1,-1] (a ahead on average), actual a-b = -1 for all: the pair reversed."""
    frame = margin_frame([1, 1, 1, -1], [-1] * 4)
    signs = counterfactual_direction(frame, pairs=[("a", "b")], summary_ks=[10])
    margin = order_margin_by_pair(frame, pairs=[("a", "b")], summary_ks=[10], signs=signs)["a|b"]["margin"]
    assert signs == {"a|b": 1} and np.allclose(margin, -1) and margin.mean() < 0


def test_the_margin_sign_must_be_given_for_every_pair():
    frame = margin_frame([1], [1])
    with pytest.raises(StatsError, match="sign of"):
        order_margin_by_pair(frame, pairs=[("a", "b")], summary_ks=[10], signs={})


def test_a_counterfactual_tie_has_no_direction():
    frame = margin_frame([0, 0], [1, 1])
    with pytest.raises(StatsError, match="is a tie"):
        counterfactual_direction(frame, pairs=[("a", "b")], summary_ks=[10])


def test_the_summary_reports_estimate_interval_and_p():
    out = summarise({"a": np.array([1.0, 2.0, 3.0] * 20)}, alpha=0.05)
    assert out["a"]["estimate"] == pytest.approx(2.0) and out["a"]["p"] < 0.05


def test_a_p_value_is_never_exactly_zero():
    assert sign_p_value(np.full(5000, 0.1)) == pytest.approx(1 / 5001)


def test_holm_needs_the_designed_count():
    with pytest.raises(TypeError):
        holm({"a": 0.01}, alpha=0.05)  # type: ignore[call-arg]


def test_holm_rejects_exactly_on_the_threshold():
    assert holm({"a": 0.05 / 2, "b": 0.5}, n_tests=2, alpha=0.05) == {"a"}


def test_the_margin_uses_the_named_actual_imputation_and_the_summary_range():
    rows = []
    for k, a_correct in ((10, 0.0), (20, 1.0)):  # k=20 is outside the summary range and must not enter
        for method, cf, actual in (("a", 1.0, a_correct), ("b", 0.0, 1.0 if a_correct == 0.0 else 0.0)):
            rows.append(row("mA", "main", 2, 0, method, "counterfactual", k, 0.5, correct=cf))
            rows.append(row("mA", "main", 2, 0, method, "actual-s1", k, 0.5, correct=actual))
            rows.append(row("mA", "main", 2, 0, method, "placebo", k, 0.5, correct=0.0))
    frame = pd.DataFrame(rows)
    margins = order_margin_by_pair(frame, pairs=[("a", "b")], summary_ks=[10], signs={"a|b": 1}, actual_label="actual-s1")
    assert list(margins["a|b"]["k"]) == [10] and np.allclose(margins["a|b"]["margin"], -1)
    with pytest.raises(StatsError, match="named exactly"):
        order_margin_by_pair(frame, pairs=[("a", "b")], summary_ks=[10], signs={"a|b": 1})


def test_the_order_comes_from_accuracy_not_from_the_probability():
    """The probability says a is ahead, the accuracy says b is: the direction follows the accuracy."""
    rows = []
    for photo in range(3):
        for method, p, correct in (("a", 0.9, 0.0), ("b", 0.2, 1.0)):
            rows.append(row("mA", "main", 2, photo, method, "counterfactual", 10, p, correct=correct))
    assert counterfactual_direction(pd.DataFrame(rows), pairs=[("a", "b")], summary_ks=[10]) == {"a|b": -1}


def test_the_road_score_is_the_accuracy_averaged_over_the_summary_range():
    rows = []
    for k, correct in ((10, 1.0), (12, 0.0), (20, 0.0)):  # k=20 lies outside the summary range
        for method in ("a", "b"):
            rows.append(row("mA", "main", 2, 0, method, "counterfactual", k, 0.9, correct=correct))
            rows.append(row("mA", "main", 2, 0, method, "actual", k, 0.9, correct=1.0))
    table = road_score_by_photo(pd.DataFrame(rows), summary_ks=[10, 12])
    assert sorted(table.columns) == ["model_id", "pair_id", "ranking", "score"] and np.allclose(table["score"], 0.5)
    with pytest.raises(StatsError, match="no 'placebo' scores"):
        road_score_by_photo(pd.DataFrame(rows), summary_ks=[10], imputation="placebo")


def test_a_locked_direction_that_differs_from_the_computed_one_is_refused():
    frame = margin_frame([1] * 3, [1] * 3)
    pairs = [("a", "b")]
    assert counterfactual_direction(frame, pairs=pairs, summary_ks=[10], locked={"a|b": 1}) == {"a|b": 1}
    with pytest.raises(StatsError, match="locked direction"):
        counterfactual_direction(frame, pairs=pairs, summary_ks=[10], locked={"a|b": -1})


def test_per_photo_is_the_mean_over_k_and_seed():
    frame = pd.DataFrame({"model_id": ["m", "m", "m", "m"], "pair_id": [0, 0, 1, 1], "response": [0.0, 1.0, 2.0, 4.0]})
    values, models = per_photo(frame, "response")
    assert list(values) == [0.5, 3.0] and list(models) == ["m", "m"]


def test_the_bootstrap_draws_every_model_it_is_given():
    """One model is far from the other: a draw that leaves a model out would show means outside the pooled mean."""
    values = np.array([0.0, 0.0, 10.0, 10.0])
    clusters = np.array(["a", "a", "b", "b"])
    draws = bootstrap(values, n_boot=500, seed=0, clusters=clusters)
    assert set(np.round(draws, 6)) == {0.0, 5.0, 10.0}


LEVELS = Levels(n_boot=400, alpha_equivalence=0.10, alpha_difference=0.05, bound=0.03)


def response_frame(value, models=("m1", "m2"), photos=8, seed=2, k=10):
    """A response frame like `response_by_method` returns: a small spread around `value`, the same for every call."""
    rng = np.random.default_rng(0)
    rows = [{"model_id": m, "noise_seed": seed, "pair_id": p, "k": k, "response": value + rng.normal(0, 0.002)}
            for m in models for p in range(photos)]
    return pd.DataFrame(rows)


def test_monotone_needs_a_positive_half_scale_and_a_larger_full_scale():
    half, one, flat = response_frame(0.05), response_frame(0.15), response_frame(0.05)
    assert is_monotone({"m": half}, {"m": one}, LEVELS, methods=["m"])
    assert not is_monotone({"m": half}, {"m": flat}, LEVELS, methods=["m"])  # the same effect at both scales
    assert not is_monotone({"m": response_frame(0.0)}, {"m": one}, LEVELS, methods=["m"])  # nothing at the half scale


def test_monotone_needs_every_method_to_pass():
    up = {"a": response_frame(0.05), "b": response_frame(0.0)}
    one = {"a": response_frame(0.15), "b": response_frame(0.15)}
    assert not is_monotone(up, one, LEVELS, methods=["a", "b"])
    with pytest.raises(StatsError, match="designed method list"):
        is_monotone({}, {}, LEVELS, methods=[])


def test_the_placebo_is_flat_when_inside_the_bound_and_below_the_leaked_part():
    leak = {"m": response_frame(0.15)}
    assert is_placebo_flat(leak, {"m": response_frame(0.005)}, LEVELS, methods=["m"])
    assert not is_placebo_flat(leak, {"m": response_frame(0.10)}, LEVELS, methods=["m"])  # the placebo moves the model
    assert not is_placebo_flat({"m": response_frame(0.005)}, {"m": response_frame(0.005)}, LEVELS, methods=["m"])  # no leak to beat


def test_the_negative_control_is_flat_at_both_scales():
    flat = {"m": response_frame(0.005)}
    assert is_negative_control_flat(flat, flat, LEVELS, methods=["m"])
    assert not is_negative_control_flat(flat, {"m": response_frame(0.08)}, LEVELS, methods=["m"])
    assert not is_negative_control_flat({"m": response_frame(-0.08)}, flat, LEVELS, methods=["m"])


def test_the_bound_is_read_from_the_levels_and_the_interval_level_matters():
    wide = Levels(n_boot=400, alpha_equivalence=0.10, alpha_difference=0.05, bound=0.2)
    assert is_negative_control_flat({"m": response_frame(0.08)}, {"m": response_frame(0.08)}, wide, methods=["m"])
    frame = response_frame(0.03)  # the 90% interval sits just inside 0.03 only at a loose level
    tight = Levels(n_boot=400, alpha_equivalence=0.001, alpha_difference=0.05, bound=0.0305)
    loose = Levels(n_boot=400, alpha_equivalence=0.5, alpha_difference=0.05, bound=0.0305)
    assert is_negative_control_flat({"m": frame}, {"m": frame}, loose, methods=["m"])
    assert not is_negative_control_flat({"m": frame}, {"m": frame}, tight, methods=["m"])


def test_a_difference_pairs_cells_and_refuses_when_none_match():
    leak = {"m": response_frame(0.15, seed=2)}
    with pytest.raises(StatsError, match="share no model"):
        is_placebo_flat(leak, {"m": response_frame(0.0, seed=3)}, LEVELS, methods=["m"])


def test_a_condition_refuses_methods_that_do_not_match_the_designed_list():
    good = {"a": response_frame(0.05), "b": response_frame(0.05)}
    one = {"a": response_frame(0.15), "b": response_frame(0.15)}
    with pytest.raises(StatsError, match="responses cover"):
        is_monotone({"a": good["a"]}, one, LEVELS, methods=["a", "b"])  # b is missing on one side
    with pytest.raises(StatsError, match="responses cover"):
        is_negative_control_flat(good, {**one, "c": response_frame(0.5)}, LEVELS, methods=["a", "b"])
    with pytest.raises(StatsError, match="responses cover"):
        is_placebo_flat(one, {"a": response_frame(0.0)}, LEVELS, methods=["a", "b"])


def test_the_difference_level_decides_the_monotone_condition():
    """A noisy positive response: the 95% lower end is above zero, a far stricter interval reaches below it."""
    rng = np.random.default_rng(3)
    rows = [{"model_id": m, "noise_seed": 2, "pair_id": p, "k": 10, "response": 0.012 + rng.normal(0, 0.02)}
            for m in ("m1", "m2") for p in range(12)]
    half = {"m": pd.DataFrame(rows)}
    one = {"m": pd.DataFrame(rows).assign(response=lambda f: f["response"] + 0.3)}
    strict = Levels(n_boot=2000, alpha_equivalence=0.10, alpha_difference=0.0001, bound=0.03)
    assert is_monotone(half, one, Levels(n_boot=2000, alpha_equivalence=0.10, alpha_difference=0.05, bound=0.03),
                       methods=["m"])
    assert not is_monotone(half, one, strict, methods=["m"])


def test_the_model_draw_widens_the_interval_the_conditions_read():
    """Two models far apart: with the model draw the interval reaches zero, with photos alone it does not."""
    rng = np.random.default_rng(1)
    rows = [{"model_id": m, "noise_seed": 2, "pair_id": p, "k": 10, "response": base + rng.normal(0, 0.002)}
            for m, base in (("m1", 0.0), ("m2", 0.2)) for p in range(8)]
    frame = pd.DataFrame(rows)
    values, models = per_photo(frame, "response")
    with_models = interval(bootstrap(values, n_boot=500, seed=0, clusters=models), 0.05)
    photos_only = interval(bootstrap(values, n_boot=500, seed=0), 0.05)
    assert with_models[0] <= 0.0 < photos_only[0]
    levels = Levels(n_boot=500, alpha_equivalence=0.10, alpha_difference=0.05, bound=0.03)
    assert not is_monotone({"m": frame}, {"m": frame.assign(response=frame["response"] + 0.5)}, levels, methods=["m"])


def test_the_lock_covers_the_statistics_that_feed_the_verdict():
    from roadleak.paths import LOCKED_PATHS

    assert "src/roadleak/analysis/stats.py" in LOCKED_PATHS and "src/roadleak/analysis/verdict.py" in LOCKED_PATHS


def test_no_number_of_4_has_a_default():
    import inspect

    assert inspect.signature(bootstrap).parameters["n_boot"].default is inspect.Parameter.empty
    assert inspect.signature(interval).parameters["alpha"].default is inspect.Parameter.empty
    assert inspect.signature(holm).parameters["alpha"].default is inspect.Parameter.empty
    assert inspect.signature(holm).parameters["n_tests"].default is inspect.Parameter.empty


def test_bootstrap_refuses_nan_and_an_empty_draw_count():
    with pytest.raises(StatsError, match="NaN"):
        bootstrap(np.array([0.1, np.nan]), n_boot=10)
    with pytest.raises(StatsError, match="at least 1"):
        bootstrap(np.array([0.1, 0.2]), n_boot=0)


def test_reversed_pairs_use_the_designed_count_and_the_upper_end():
    rng = np.random.default_rng(0)
    down = rng.normal(-0.2, 0.01, 2000)
    flat = rng.normal(0.0, 0.1, 2000)
    assert reversed_pairs({"a|b": down, "c|d": flat}, n_tests=6, alpha=0.05) == ["a|b"]
    # p of "a|b" is the floor 1/2001; it passes 0.05/6 and fails a count of 400
    assert reversed_pairs({"a|b": down}, n_tests=400, alpha=0.05) == []
    assert reversed_pairs({"a|b": rng.normal(0.2, 0.01, 2000)}, n_tests=6, alpha=0.05) == []  # kept order is not a reversal
