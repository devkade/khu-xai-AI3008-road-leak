import pandas as pd
import pytest

from roadleak.stats import Levels, StatsError
from roadleak.steps.step8_analysis import CONTROL_RANKINGS, _condition_checks, _measure


def response(value, models=("m0", "m1")):
    return pd.DataFrame([{"model_id": model, "pair_id": photo, "k": 10, "noise_seed": 2, "response": value}
                         for model in models for photo in (1, 2)])


def test_conditions_apply_locked_statistics_and_preserve_reported_contrasts():
    levels = Levels(n_boot=20, alpha_equivalence=0.1, alpha_difference=0.05, bound=0.03)
    methods = ("saliency", "grad_cam")
    main = {label: {name: response(value) for name in methods}
            for label, value in (("lower", 0.1), ("upper", 0.2), ("control", 0.0))}
    negative = {label: {name: response(0.0) for name in CONTROL_RANKINGS} for label in ("lower", "upper")}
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
