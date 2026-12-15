"""Small paired examples for the supplementary checker/CAM report."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "checker_cam_report", Path(__file__).parents[1] / "scripts/checker_cam_report.py"
)
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)


def scores(methods=None):
    responses = methods or {"grad_cam": 0.4, "guided_grad_cam": 0.2,
                            "block_random": 0.1, "random": 0.0}
    rows = []
    for model in ("m0", "m1"):
        for pair in (60000, 60001):
            for seed in (2, 3):
                for k in (10, 20):
                    for ranking, response in responses.items():
                        for label, delta in ((report.CF, 0), ("scale_one", response)):
                            rows.append({"model_id": model, "model_role": "main", "pair_id": pair,
                                         "noise_seed": seed, "k": k, "ranking": ranking, "imputation": label,
                                         "p_correct": 0.2 + delta, "correct": delta > 0.25})
    return pd.DataFrame(rows)


def compute(frame):
    return report.summarize_scores(frame, models=("m0", "m1"), photos=(60000, 60001),
                                   rankings=tuple(frame.ranking.unique()), ks=(10, 20),
                                   seeds=(2, 3), actual="scale_one", n_boot=40, seed=7)


def test_b1_contrasts_use_paired_common_window_and_declared_signs():
    result = compute(scores().sample(frac=1, random_state=4))
    contrasts = {row["contrast"]: row for row in result["contrasts"]}
    assert contrasts["coarse_minus_fine"]["estimate"] == pytest.approx(0.15)
    assert contrasts["learned_minus_random"]["estimate"] == pytest.approx(0.25)
    assert contrasts["interaction"]["estimate"] == pytest.approx(0.1)
    for row in contrasts.values():
        assert row["ci95_low"] == pytest.approx(row["estimate"])
        assert row["ci95_high"] == pytest.approx(row["estimate"])
    metrics = {row["ranking"]: row for row in result["metrics"]}
    assert metrics["grad_cam"]["CF_prob"]["estimate"] == pytest.approx(0.2)
    assert metrics["grad_cam"]["common_window_response"]["estimate"] == pytest.approx(0.4)
    assert metrics["grad_cam"]["ROADact"]["estimate"] == 1
    assert metrics["grad_cam"]["ROADcf"]["estimate"] == 0


def test_paired_means_average_identical_k_and_noise_cells_for_both_fills():
    frame = scores()
    # Vary k/noise strongly while keeping the within-cell response fixed.
    shift = frame.k.eq(20).astype(float) * 0.1 + frame.noise_seed.eq(3).astype(float) * 0.04
    frame["p_correct"] += shift
    result = compute(frame)
    gc = [row for row in result["paired_means"] if row["ranking"] == "grad_cam"]
    assert len(gc) == 4
    for row in gc:
        assert row["CF_prob"] == pytest.approx(0.27)
        assert row["actual_prob"] == pytest.approx(0.67)
        assert row["common_window_response"] == pytest.approx(0.4)
        assert row["ROADcf"] == 0
        assert row["ROADact"] == 1


def test_missing_entire_registered_ranking_is_rejected():
    frame = scores()
    with pytest.raises(ValueError, match="grid"):
        report.summarize_scores(frame.loc[frame.ranking.ne("random")],
                                models=("m0", "m1"), photos=(60000, 60001),
                                rankings=report.B1, ks=(10, 20), seeds=(2, 3),
                                actual="scale_one", n_boot=40, seed=7)


@pytest.mark.parametrize("axis,value", [("model_id", "m1"), ("pair_id", 60001),
                                         ("noise_seed", 3), ("k", 20)])
def test_missing_entire_axis_is_not_silently_averaged(axis, value):
    frame = scores()
    with pytest.raises(ValueError, match="grid"):
        compute(frame.loc[frame[axis] != value])


def test_missing_or_duplicate_pair_cell_is_rejected():
    frame = scores()
    for malformed in (frame.iloc[1:], pd.concat([frame, frame.iloc[:1]])):
        with pytest.raises(ValueError, match="grid"):
            compute(malformed)


def test_nonfinite_probability_and_invalid_correct_are_rejected():
    for column, value in (("p_correct", np.nan), ("p_correct", 1.2), ("correct", 2)):
        frame = scores().astype({"correct": object})
        frame.loc[0, column] = value
        with pytest.raises(ValueError, match="invalid"):
            compute(frame)


@pytest.mark.parametrize("gc_name", ["grad_cam", "grad_cam_layer3", "grad_cam_layer2", "grad_cam_multilayer"])
def test_order_margin_uses_cf_road_sign_and_marks_uncertain_cf(gc_name):
    frame = scores({gc_name: 0.0, "integrated_gradients": 0.0})
    cf = frame.imputation.eq(report.CF)
    gc = frame.ranking.eq(gc_name)
    frame.loc[cf & gc, "correct"] = True
    frame.loc[~cf & ~gc, "correct"] = True
    order = compute(frame)["order"]
    assert order["baseline_cf_sign"] == 1
    assert order["margin"]["estimate"] == -1
    assert order["judgment"] == "reversal"
    frame.loc[cf, "correct"] = False
    uncertain = compute(frame)["order"]
    assert uncertain["baseline_cf_sign"] is None
    assert uncertain["margin"] is None
    assert uncertain["judgment"] == "no reversal judgment: CF uncertain"


def test_bootstrap_draws_are_shared_across_linear_contrasts():
    frame = scores()
    frame.loc[frame.model_id.eq("m1") & frame.imputation.eq("scale_one"), "p_correct"] += 0.05
    first = compute(frame)
    second = compute(frame.sample(frac=1, random_state=9))
    assert first == second
    interaction = next(row for row in first["contrasts"] if row["contrast"] == "interaction")
    assert interaction["ci95_low"] == pytest.approx(0.1)
    assert interaction["ci95_high"] == pytest.approx(0.1)


def test_manifest_checks_current_exact_bytes_and_extra_shards(tmp_path):
    root = tmp_path / "scores" / "actual"
    root.mkdir(parents=True)
    shard = root / "one.parquet"
    shard.write_bytes(b"registered bytes")
    manifest = {"shards": {"one.parquet": report.sha_bytes(shard.read_bytes())}}
    report.validate_manifest(tmp_path, "actual", manifest)
    shard.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="manifest"):
        report.validate_manifest(tmp_path, "actual", manifest)
    shard.write_bytes(b"registered bytes")
    (root / "extra.parquet").write_bytes(b"extra")
    with pytest.raises(ValueError, match="manifest"):
        report.validate_manifest(tmp_path, "actual", manifest)


def forecast_example():
    metrics = [{"ranking": name, "CF_prob": {"estimate": cf}, "actual_prob": {"estimate": act}}
               for name, cf, act in (("a", 0.2, 0.8), ("b", 0.4, 0.7))]
    prediction = {"methods": {
        "a": {"p_counterfactual": 0.2, "response_over_room": 0.75, "p_actual": 0.8},
        "b": {"p_counterfactual": 0.4, "response_over_room": 0.5, "p_actual": 0.7}},
        "relation": {"max_mean_error": 0.1, "min_spearman": 0.8},
        "predicted_reversed_pairs": ["a|b"]}
    return metrics, prediction


def test_frozen_forecast_comparison_uses_probabilities_and_registered_thresholds():
    result = report.compare_predictions(*forecast_example())
    assert result["mean_absolute_ratio_error"] == pytest.approx(0)
    assert result["spearman"] == pytest.approx(1)
    assert result["actual_reversed_pairs"] == ["a|b"]
    assert result["all_thresholds_met"]


def test_forecast_error_order_and_reversals_can_all_fail_without_refitting():
    metrics, prediction = forecast_example()
    prediction["methods"]["a"].update(response_over_room=0.65, p_actual=0.72)
    prediction["methods"]["b"].update(response_over_room=0.7, p_actual=0.82)
    prediction["predicted_reversed_pairs"] = []
    result = report.compare_predictions(metrics, prediction)
    assert result["mean_absolute_ratio_error"] == pytest.approx(0.15)
    assert result["spearman"] == pytest.approx(-1)
    assert not any(result["checks"].values())


def test_zero_room_is_undefined_instead_of_silently_dropping_a_method():
    metrics, prediction = forecast_example()
    metrics[0]["CF_prob"]["estimate"] = 1.0
    prediction["methods"]["a"]["p_counterfactual"] = 1.0
    result = report.compare_predictions(metrics, prediction)
    assert result["undefined_room_methods"] == ["a"]
    assert result["mean_absolute_ratio_error"] is None
    assert not result["all_thresholds_met"]


def test_constant_probability_order_is_undefined():
    metrics, prediction = forecast_example()
    metrics[1]["actual_prob"]["estimate"] = 0.8
    result = report.compare_predictions(metrics, prediction)
    assert result["spearman"] is None
    assert not result["checks"]["order"]


def test_forecast_comparison_refuses_a_different_counterfactual_input():
    metrics, prediction = forecast_example()
    metrics[0]["CF_prob"]["estimate"] += 0.01
    with pytest.raises(ValueError, match="CF mean"):
        report.compare_predictions(metrics, prediction)
