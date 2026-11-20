"""The verdict table: each row of docs/experiment.md 4절, in order, as a pure function."""

import pytest

from roadleak.steps.step9_verdict import Interval, VerdictError, VerdictInput, verdict


def iv(estimate, lo, hi, p=0.01):
    return Interval(estimate, (lo, hi), (lo, hi), p)


def base(**over):
    values = {
        "summary_range_ks": list(range(10)),
        "min_summary_range_ks": 8,
        "gate_ok": True,
        "min_certain_pairs": 2,
        "equivalence_bound": 0.03,
        "interval_alpha": 0.05,
        "methods": ["ig", "gb"],
        "certain_pairs": ["ig|gb", "p2", "p3"],
        "responses": {"ig": iv(0.0, -0.01, 0.01), "gb": iv(0.0, -0.01, 0.01)},
        "order_margins": {"ig|gb": iv(0.02, -0.01, 0.05)},
        "reversed_pairs": [],
        "monotone": True,
        "placebo_flat": True,
        "negative_control_flat": True,
        "order_tie_bound": 0.03,
        "tied_pairs": [],
        "positive_control_detected": True,
    }
    values.update(over)
    return VerdictInput(**values)


def test_row_0_short_circuits_on_each_design_shortfall():
    assert verdict(base(summary_range_ks=[1, 2, 3]))[0] == 0
    assert verdict(base(gate_ok=False))[0] == 0
    assert verdict(base(certain_pairs=["ig|gb"]))[0] == 0
    assert "summary range" in verdict(base(summary_range_ks=[1]))[1]


def test_row_1_needs_a_reversal_and_all_three_conditions():
    data = base(reversed_pairs=["ig|gb"], order_margins={"ig|gb": iv(-0.05, -0.09, -0.01)}, responses={"ig": iv(0.05, 0.01, 0.09), "gb": iv(0.0, -0.01, 0.01)})
    row, reason = verdict(data)
    assert row == 1 and "cause is the leaked part" in reason


def test_row_2_is_a_reversal_without_the_controls():
    for broken in ({"monotone": False}, {"placebo_flat": False}, {"negative_control_flat": False}):
        row, reason = verdict(base(reversed_pairs=["ig|gb"], order_margins={"ig|gb": iv(-0.05, -0.09, -0.01)}, **broken))
        assert row == 2 and "not attributed" in reason


def test_row_3_is_no_response_for_every_method():
    row, reason = verdict(base())
    assert row == 3 and "inside" in reason


def test_row_3_requires_every_method_inside_the_bound():
    row, _ = verdict(base(responses={"ig": iv(0.0, -0.01, 0.01), "gb": iv(0.05, 0.01, 0.09)}))
    assert row == 4


def test_row_4_is_a_response_without_a_reversal():
    row, reason = verdict(base(responses={"ig": iv(0.05, 0.01, 0.09), "gb": iv(0.0, -0.01, 0.01)}))
    assert row == 4 and "above zero" in reason


def test_a_response_whose_interval_straddles_zero_is_not_row_4():
    row, _ = verdict(base(responses={"ig": iv(0.02, -0.01, 0.05), "gb": iv(0.0, -0.01, 0.01)}))
    assert row == 5


def test_an_interval_exactly_on_the_bound_counts_as_inside():
    assert verdict(base(responses={"ig": iv(0.03, -0.03, 0.03), "gb": iv(0.0, -0.01, 0.01)}))[0] == 3


def test_a_non_positive_bound_is_an_error_not_a_verdict():
    with pytest.raises(VerdictError, match="positive"):
        verdict(base(equivalence_bound=0.0))


def test_the_verdict_is_a_pure_function_of_its_input():
    data = base()
    assert verdict(data) == verdict(data)
    assert data.responses["ig"].estimate == 0.0
    from dataclasses import FrozenInstanceError

    with pytest.raises(FrozenInstanceError):
        data.equivalence_bound = 0.5  # frozen, so a caller cannot rewrite the rules


def test_equivalence_reads_the_90_interval_and_a_difference_reads_the_95_interval():
    """Same response: the 90% interval is inside the bound (equivalence), the 95% lower end is above zero."""
    both = Interval(0.02, (0.005, 0.028), (-0.001, 0.035), 0.04)
    assert verdict(base(responses={"ig": both, "gb": iv(0.0, -0.01, 0.01)}))[0] == 3
    above = Interval(0.02, (0.005, 0.035), (0.002, 0.038), 0.04)
    assert verdict(base(responses={"ig": above, "gb": iv(0.0, -0.01, 0.01)}))[0] == 4


def test_missing_or_unknown_methods_are_an_error_not_row_3():
    for responses in ({}, {"ig": iv(0.0, -0.01, 0.01)}, {"ig": iv(0, -0.01, 0.01), "gb": iv(0, -0.01, 0.01), "x": iv(0, 0, 0)}):
        with pytest.raises(VerdictError, match="responses cover"):
            verdict(base(responses=responses))
    with pytest.raises(VerdictError, match="method list is empty"):
        verdict(base(methods=[], responses={}))


def test_a_reversed_pair_must_be_an_order_certain_pair_with_a_margin():
    with pytest.raises(VerdictError, match="not order-certain"):
        verdict(base(reversed_pairs=["zz|yy"]))
    with pytest.raises(VerdictError, match="not order-certain"):
        verdict(base(reversed_pairs=["ig|gb"], certain_pairs=[], order_margins={"ig|gb": iv(-0.05, -0.09, -0.01)}))
    with pytest.raises(VerdictError, match="not order-certain"):
        verdict(base(reversed_pairs=["ig|gb"], order_margins={}))


def test_row_4_applies_holm_over_the_designed_method_count():
    """Four designed methods: one response with p = 0.02 lower end above zero fails 0.05/4, so it is not row 4."""
    up = Interval(0.05, (0.01, 0.09), (0.01, 0.09), 0.02)
    flat = iv(0.0, -0.01, 0.01, p=0.9)
    four = ["a", "b", "c", "d"]
    weak = base(methods=four, responses={"a": up, "b": flat, "c": flat, "d": flat})
    assert verdict(weak)[0] != 4
    strong = Interval(0.05, (0.01, 0.09), (0.01, 0.09), 0.001)
    assert verdict(base(methods=four,
                        responses={"a": strong, "b": flat, "c": flat, "d": flat}))[0] == 4


def test_a_reversed_pair_whose_margin_is_not_below_zero_is_an_error():
    with pytest.raises(VerdictError, match="does not lie below zero"):
        verdict(base(reversed_pairs=["ig|gb"], order_margins={"ig|gb": iv(0.05, 0.01, 0.09)}))
    with pytest.raises(VerdictError, match="does not lie below zero"):
        verdict(base(reversed_pairs=["ig|gb"], order_margins={"ig|gb": iv(-0.01, -0.05, 0.0)}))


def test_the_order_certain_count_is_the_length_of_the_list():
    assert verdict(base(certain_pairs=[], min_certain_pairs=1))[0] == 0
    assert verdict(base(certain_pairs=["ig|gb", "p2"], min_certain_pairs=2))[0] != 0  # exactly N is enough


def test_exactly_the_minimum_summary_range_is_enough():
    assert verdict(base(summary_range_ks=list(range(8))))[0] != 0
    assert verdict(base(summary_range_ks=list(range(7))))[0] == 0


def test_row_4_reads_the_95_interval_not_the_90_one():
    """90% lower end above zero but 95% lower end below: not row 4. The reverse: row 4."""
    flat = Interval(0.0, (-0.01, 0.01), (-0.01, 0.01), 0.9)
    only90 = Interval(0.03, (0.01, 0.06), (-0.01, 0.07), 0.01)
    only95 = Interval(0.03, (-0.01, 0.07), (0.01, 0.06), 0.01)
    assert verdict(base(responses={"ig": only90, "gb": flat}))[0] == 5
    assert verdict(base(responses={"ig": only95, "gb": flat}))[0] == 4


def test_a_95_lower_end_of_exactly_zero_is_not_row_4():
    flat = Interval(0.0, (-0.01, 0.01), (-0.01, 0.01), 0.9)
    zero = Interval(0.03, (0.0, 0.06), (0.0, 0.06), 0.01)
    assert verdict(base(responses={"ig": zero, "gb": flat}))[0] == 5


def test_the_reversed_pair_check_reads_the_95_upper_end_not_the_90_one():
    only90 = Interval(-0.02, (-0.06, -0.01), (-0.07, 0.01), 0.01)  # the 90% upper end is below zero, the 95% one is not
    with pytest.raises(VerdictError, match="does not lie below zero"):
        verdict(base(reversed_pairs=["ig|gb"], order_margins={"ig|gb": only90}))


def test_the_interval_alpha_must_be_a_level():
    for bad in (0.0, 1.0, 1.5, -1.0):
        with pytest.raises(VerdictError, match="interval_alpha"):
            verdict(base(interval_alpha=bad))


RESPONSE = {"ig": iv(0.05, 0.01, 0.09), "gb": iv(0.0, -0.01, 0.01)}
REVERSED = {"reversed_pairs": ["ig|gb"], "order_margins": {"ig|gb": iv(-0.05, -0.09, -0.01)}}


def test_row_6_is_a_tie_without_a_reversal_and_names_the_positive_control():
    for detected, status in ((True, "was detected"), (False, "not detected")):
        row, reason = verdict(base(tied_pairs=["ig|gb"], responses=RESPONSE, positive_control_detected=detected))
        assert row == 6 and "within +-0.03" in reason and status in reason


def test_row_6_comes_before_the_no_response_row():
    assert verdict(base(tied_pairs=["ig|gb"]))[0] == 6


def test_a_reversal_wins_over_a_tie():
    assert verdict(base(tied_pairs=["ig|gb"], **REVERSED))[0] == 1
    assert verdict(base(tied_pairs=["ig|gb"], monotone=False, **REVERSED))[0] == 2


def test_row_7_is_a_response_whose_reversal_power_is_unconfirmed():
    row, reason = verdict(base(responses=RESPONSE, positive_control_detected=False))
    assert row == 7 and "cannot say the method order is kept" in reason
    assert verdict(base(responses=RESPONSE, positive_control_detected=True))[0] == 4


def test_no_response_stays_row_3_when_the_positive_control_fails():
    assert verdict(base(positive_control_detected=False))[0] == 3


def test_a_tied_pair_must_be_order_certain():
    with pytest.raises(VerdictError, match="not order-certain"):
        verdict(base(tied_pairs=["zz|yy"]))


def test_the_tie_bound_must_be_positive():
    with pytest.raises(VerdictError, match="order tie bound"):
        verdict(base(order_tie_bound=0.0))


def test_every_new_field_is_required():
    for name in ("order_tie_bound", "tied_pairs", "positive_control_detected"):
        values = {field: getattr(base(), field) for field in base().__dataclass_fields__ if field != name}
        with pytest.raises(TypeError, match=name):
            VerdictInput(**values)
