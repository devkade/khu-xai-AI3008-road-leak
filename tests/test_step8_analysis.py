from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from roadleak.stats import Levels, StatsError
from roadleak.steps.step5_run import control_rankings
from roadleak.steps.step8_analysis import (
    NEGATIVE_RANKINGS,
    _condition_checks,
    _measure,
    _positive_control,
    _tied_pairs,
)
from roadleak.types import ModelRole

LEVELS = Levels(n_boot=50, alpha_equivalence=0.1, alpha_difference=0.05, bound=0.03)
RULE = {"minuend": "watermark_rows_first", "subtrahend": "watermark_lattice_first",
        "predicted_sign": {"counterfactual": 1, "scale_one": -1}}


def test_the_registered_positive_control_is_two_main_model_control_rankings_with_a_reversal_predicted():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/prereg.yaml").read_text())
    rule = config["positive_control_rankings"]["value"]
    assert rule == RULE
    assert {rule["minuend"], rule["subtrahend"]} <= set(control_rankings(ModelRole.MAIN))
    assert not {rule["minuend"], rule["subtrahend"]} & set(control_rankings(ModelRole.NEGATIVE_CONTROL))


def response(value, models=("m0", "m1")):
    return pd.DataFrame([{"model_id": model, "pair_id": photo, "k": 10, "noise_seed": 2, "response": value}
                         for model in models for photo in (1, 2)])


def test_conditions_apply_locked_statistics_and_preserve_reported_contrasts():
    levels = Levels(n_boot=20, alpha_equivalence=0.1, alpha_difference=0.05, bound=0.03)
    methods = ("saliency", "grad_cam")
    main = {label: {name: response(value) for name in methods}
            for label, value in (("lower", 0.1), ("upper", 0.2), ("control", 0.0))}
    negative = {label: {name: response(0.0) for name in NEGATIVE_RANKINGS} for label in ("lower", "upper")}
    checks, contrasts = _condition_checks(main, negative, "lower", "upper", "control", methods, levels)
    assert all(checks.values())
    assert contrasts["scale_one_minus_half"]["saliency"]["estimate"] == pytest.approx(0.1)
    del main["lower"]["saliency"]
    checks, contrasts = _condition_checks(main, negative, "lower", "upper", "control", methods, levels)
    assert not checks["monotone"]
    assert contrasts["scale_one_minus_half"]["saliency"] is None


def test_analysis_requires_more_than_one_model_for_crossed_bootstrap():
    levels = Levels(n_boot=20, alpha_equivalence=0.1, alpha_difference=0.05, bound=0.03)
    with pytest.raises(StatsError, match="at least two clusters"):
        _measure(response(0.14, models=("m0",)), "response", levels)


def accuracy_rows(correct):
    """Score rows of two main models and 6 photos. `correct[(ranking, imputation)]` holds per-k accuracy."""
    return pd.DataFrame([
        {"model_id": model, "model_role": "main", "noise_seed": 2, "pair_id": photo, "ranking": ranking,
         "imputation": imputation, "k": k, "p_correct": float(value), "correct": bool(value)}
        for (ranking, imputation), by_k in correct.items() for k, value in by_k.items()
        for model in ("m0", "m1") for photo in range(6)
    ])


def test_the_positive_control_is_detected_when_the_existing_fill_reverses_the_counterfactual_order():
    # Summary range k 10 and 20. k 30 lies outside it and carries the opposite values, so reading it would flip both.
    rows, lattice = RULE["minuend"], RULE["subtrahend"]
    scores = accuracy_rows({
        (rows, "counterfactual"): {10: 1, 20: 1, 30: 0}, (lattice, "counterfactual"): {10: 0, 20: 0, 30: 1},
        (rows, "one"): {10: 0, 20: 0, 30: 1}, (lattice, "one"): {10: 1, 20: 1, 30: 0},
    })
    labels = {"counterfactual": "counterfactual", "scale_one": "one"}
    result = _positive_control(scores, (10, 20), labels, RULE, LEVELS)
    assert result["counterfactual"]["estimate"] == 1.0 and result["scale_one"]["estimate"] == -1.0
    assert result["cf_certain"] and result["reversed"] and result["detected"]

    kept = scores.assign(correct=scores["ranking"].eq(rows) == scores["k"].isin([10, 20]))
    result = _positive_control(kept, (10, 20), labels, RULE, LEVELS)
    assert result["cf_certain"] and not result["reversed"] and not result["detected"]


def test_a_pair_is_tied_only_when_the_counterfactual_separates_it_and_the_existing_fill_closes_it():
    def row(a, cf, certain=True):
        return {"a": a, "b": "z", "certain": certain, "counterfactual_diff_ci95": cf}

    pairs = SimpleNamespace(pairs=[row("tied", [0.05, 0.12]), row("cf_near", [0.01, 0.10]),
                                   row("still_apart", [-0.12, -0.05]), row("uncertain", [-0.02, 0.05], False)])
    margins = {"tied|z": {"ci90": [-0.01, 0.02]}, "cf_near|z": {"ci90": [-0.01, 0.02]},
               "still_apart|z": {"ci90": [0.01, 0.05]}}
    result = _tied_pairs(pairs, margins, 0.03)
    assert result["order_tie_bound"] == 0.03
    assert {name: row["tied"] for name, row in result["pairs"].items()} == {
        "tied|z": True, "cf_near|z": False, "still_apart|z": False}
    assert result["pairs"]["cf_near|z"]["counterfactual_outside_bound"] is False
    assert result["pairs"]["still_apart|z"]["scale_one_margin_inside_bound"] is False
    assert result["pairs"]["tied|z"]["scale_one_margin_ci90"] == [-0.01, 0.02]
