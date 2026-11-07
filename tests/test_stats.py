"""Bootstrap intervals, Holm, response and order margin."""

import numpy as np
import pandas as pd
import pytest

from roadleak.analysis.stats import (
    StatsError,
    bootstrap,
    holm,
    interval,
    order_margin_by_pair,
    response_by_method,
    sign_p_value,
    summarise,
)


def test_bootstrap_is_seeded_and_centred_on_the_mean():
    values = np.array([0.1, 0.2, 0.3, 0.4])
    draws = bootstrap(values, n_boot=500, seed=3)
    assert np.array_equal(draws, bootstrap(values, n_boot=500, seed=3))
    assert abs(float(draws.mean()) - 0.25) < 0.05


def test_a_cluster_bootstrap_resamples_models_not_just_rows():
    values = np.array([0.1, 0.1, 0.9, 0.9])
    clusters = np.array(["m0", "m0", "m1", "m1"])
    draws = bootstrap(values, n_boot=200, seed=0, clusters=clusters)
    # only whole models are drawn, so the mean is always 0.1 or 0.5 or 0.9
    assert set(np.round(draws, 6)) <= {0.1, 0.5, 0.9}


def test_bootstrap_refuses_degenerate_input():
    with pytest.raises(StatsError, match="at least one value"):
        bootstrap(np.array([]))
    with pytest.raises(StatsError, match="at least two clusters"):
        bootstrap(np.array([1.0, 2.0]), clusters=np.array(["a", "a"]))
    with pytest.raises(StatsError, match="line up"):
        bootstrap(np.array([1.0, 2.0]), clusters=np.array(["a"]))


def test_the_interval_is_percentile_based():
    draws = np.linspace(-1, 1, 10001)
    lo, hi = interval(draws, 0.05)
    assert lo == pytest.approx(-0.95, abs=0.01) and hi == pytest.approx(0.95, abs=0.01)


def test_the_sign_p_value_is_two_sided():
    assert sign_p_value(np.array([1.0, 2.0, 3.0])) < 0.01
    assert sign_p_value(np.array([-1.0, 1.0, -1.0, 1.0])) == 1.0


def test_holm_stops_at_the_first_failure_and_uses_the_designed_count():
    p = {"a": 0.001, "b": 0.004, "c": 0.02, "d": 0.3}
    rejected = holm(p, n_tests=6)
    assert rejected == {"a", "b"}  # 0.02 > .05/4, so it and everything after fail
    assert holm(p, n_tests=4) == {"a", "b", "c"}  # looser thresholds as the count drops: .0125, .0167, .025
    assert holm({}, n_tests=6) == set()


def test_holm_stops_so_a_later_looser_threshold_cannot_rescue_a_test():
    """b and c both pass their own thresholds, but a fails in between, so c must not be rejected either."""
    assert holm({"a": 0.03, "b": 0.004, "c": 0.04}, n_tests=3) == {"b"}  # a fails .05/2, so c never runs


def test_holm_refuses_a_count_smaller_than_the_tests():
    with pytest.raises(StatsError, match="smaller than"):
        holm({"a": 0.01, "b": 0.02}, n_tests=1)


def scores_frame(actual_minus_cf, methods=("m0", "m1"), ks=(10, 12), photos=3):
    rows = []
    for method, delta in zip(methods, actual_minus_cf, strict=True):
        for k in ks:
            for photo in range(photos):
                rows.append({"pair_id": photo, "ranking": method, "k": k, "imputation": "counterfactual", "p_correct": 0.5})
                rows.append({"pair_id": photo, "ranking": method, "k": k, "imputation": "actual", "p_correct": 0.5 + delta})
    return pd.DataFrame(rows)


def test_response_is_actual_minus_counterfactual_per_photo():
    frame = scores_frame([0.1, -0.2])
    resp = response_by_method(frame, methods=["m0", "m1"], summary_ks=[10, 12], exposure={"m0": [10, 12], "m1": [10]})
    assert resp["m0"].shape == (6,) and np.allclose(resp["m0"], 0.1)
    assert resp["m1"].shape == (3,) and np.allclose(resp["m1"], -0.2)


def test_a_method_without_exposure_k_in_the_range_is_refused():
    frame = scores_frame([0.1, 0.1])
    with pytest.raises(StatsError, match="no exposure k"):
        response_by_method(frame, methods=["m0"], summary_ks=[10], exposure={"m0": [99]})


def test_the_order_margin_carries_the_counterfactual_sign():
    rows = []
    for photo in range(3):
        for method, cf, actual in (("a", 0.6, 0.5), ("b", 0.4, 0.55)):
            rows.append({"pair_id": photo, "ranking": method, "k": 10, "imputation": "counterfactual", "p_correct": cf})
            rows.append({"pair_id": photo, "ranking": method, "k": 10, "imputation": "actual", "p_correct": actual})
    margins = order_margin_by_pair(pd.DataFrame(rows), pairs=[("a", "b")], summary_ks=[10])
    assert np.allclose(margins["a|b"], 0.5 - 0.55)  # a was ahead in counterfactual and is behind in actual
    assert np.all(margins["a|b"] < 0)


def test_a_counterfactual_tie_cannot_produce_a_margin():
    rows = []
    for method in ("a", "b"):
        rows.append({"pair_id": 0, "ranking": method, "k": 10, "imputation": "counterfactual", "p_correct": 0.5})
        rows.append({"pair_id": 0, "ranking": method, "k": 10, "imputation": "actual", "p_correct": 0.6})
    with pytest.raises(StatsError, match="tie for every photo"):
        order_margin_by_pair(pd.DataFrame(rows), pairs=[("a", "b")], summary_ks=[10])


def test_the_summary_reports_estimate_interval_and_p():
    out = summarise({"a": np.array([1.0, 2.0, 3.0])})
    assert out["a"]["estimate"] == pytest.approx(2.0) and out["a"]["p"] < 0.05
