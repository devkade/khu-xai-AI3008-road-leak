"""Step 9: the verdict table of docs/experiment.md 4절, as a pure function of the analysis tables.

This file is a locked path (`paths.LOCKED_PATHS`): the rules are fixed before the results are read. It takes numbers,
never scores, and it never touches the filesystem, so the verdict is a function of what Step 8 measured.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from roadleak.stats import holm


class VerdictError(RuntimeError):
    pass


@dataclass(frozen=True)
class Interval:
    """A bootstrap interval pair. 4절 reads equivalence from the 90% interval and a difference from the 95% one.

    `p` is the two-sided p-value for "the value is zero".
    """

    estimate: float
    ci90: tuple[float, float]
    ci95: tuple[float, float]
    p: float

    def inside(self, bound: float) -> bool:
        """Equivalence: the 90% interval lies within +-bound."""
        return self.ci90[0] >= -bound and self.ci90[1] <= bound


@dataclass(frozen=True)
class VerdictInput:
    """Everything the table reads. Missing or undecided numbers are an error, not a default."""

    summary_range_ks: Sequence[int]
    min_summary_range_ks: int
    gate_ok: bool
    min_certain_pairs: int
    equivalence_bound: float
    interval_alpha: float                      # two-sided level of the 95% interval (prereg), also Holm's level
    methods: Sequence[str]                     # the designed methods; `responses` must hold exactly these
    certain_pairs: Sequence[str]               # "a|b" of every order-certain pair (pairs.json); its length is N
    responses: Mapping[str, Interval]          # method -> response over the summary range's exposure k
    order_margins: Mapping[str, Interval]      # "a|b" -> order margin
    reversed_pairs: Sequence[str]              # pairs whose Holm-adjusted margin rejects zero from below
    monotone: bool                             # stats.is_monotone: response grows with the leaked part scale
    placebo_flat: bool                         # stats.is_placebo_flat: the leak control's response is inside the bound
    negative_control_flat: bool                # stats.is_negative_control_flat: its response is inside the bound
    order_tie_bound: float                     # the tie bound on the ROAD score (prereg `order_tie_bound`)
    tied_pairs: Sequence[str]                  # order-certain pairs the existing ROAD fill tied (Step 8 `tied_pairs`)
    positive_control_detected: bool            # Step 8 `positive_control.detected`: a reversal can be measured


VERDICT_UNAVAILABLE_BY_DESIGN = 0
VERDICT_ORDER_CHANGED_ATTRIBUTED = 1
VERDICT_ORDER_CHANGED = 2
VERDICT_NO_RESPONSE = 3
VERDICT_RESPONSE_NO_REORDER = 4
VERDICT_UNDECIDABLE = 5
VERDICT_TIED = 6
VERDICT_REVERSAL_POWER_UNCONFIRMED = 7


def check_input(data: VerdictInput) -> None:
    """A malformed input is an error, never a verdict: "not measured" must not read as "no response"."""
    if not 0 < data.interval_alpha < 1:
        raise VerdictError(f"interval_alpha must lie in (0,1), got {data.interval_alpha}")
    if not data.methods:
        raise VerdictError("the designed method list is empty")
    if set(data.responses) != set(data.methods):
        raise VerdictError(
            f"responses cover {sorted(data.responses)}, the design has {sorted(data.methods)}"
        )
    unknown = [p for p in data.reversed_pairs if p not in data.certain_pairs or p not in data.order_margins]
    if unknown:
        raise VerdictError(f"reversed pairs {unknown} are not order-certain pairs with a margin")
    not_below = [p for p in data.reversed_pairs if not data.order_margins[p].ci95[1] < 0]
    if not_below:
        raise VerdictError(f"reversed pairs {not_below} have a 95% margin interval that does not lie below zero")
    not_certain = [p for p in data.tied_pairs if p not in data.certain_pairs]
    if not_certain:
        raise VerdictError(f"tied pairs {not_certain} are not order-certain pairs")
    if type(data.positive_control_detected) is not bool:
        raise VerdictError("positive_control_detected must be true or false")


def design_shortfall(data: VerdictInput) -> str | None:
    """@returns why the run cannot judge, or None when every precondition holds."""
    if len(data.summary_range_ks) < data.min_summary_range_ks:
        return f"summary range has {len(data.summary_range_ks)} k, fewer than {data.min_summary_range_ks}"
    if not data.gate_ok:
        return "the gate did not pass enough models"
    if len(data.certain_pairs) < data.min_certain_pairs:
        return f"{len(data.certain_pairs)} order-certain pairs, fewer than N={data.min_certain_pairs}"
    if data.equivalence_bound <= 0:
        raise VerdictError(f"equivalence bound must be positive, got {data.equivalence_bound}")
    if data.order_tie_bound <= 0:
        raise VerdictError(f"order tie bound must be positive, got {data.order_tie_bound}")
    return None


def _positive_control_status(data: VerdictInput) -> str:
    if data.positive_control_detected:
        return "the reversal positive control was detected"
    return "the reversal positive control was not detected, so the power to see a reversal is unconfirmed"


def verdict(data: VerdictInput) -> tuple[int, str]:
    """@returns (row, one line the report can quote). The first matching row wins, in the order 0, 1, 2, 6, 3, 7, 4, 5
    (docs/experiment.md 4절; rows 6 and 7 were added after run-002)."""
    check_input(data)
    shortfall = design_shortfall(data)
    if shortfall is not None:
        return VERDICT_UNAVAILABLE_BY_DESIGN, shortfall

    if data.reversed_pairs:
        if data.monotone and data.placebo_flat and data.negative_control_flat:
            return VERDICT_ORDER_CHANGED_ATTRIBUTED, (
                f"{len(data.reversed_pairs)} order-certain pair(s) reversed (the caller's Holm, 95% upper end below zero); "
                "the scale and the two controls behave as predicted, so the cause is the leaked part"
            )
        return VERDICT_ORDER_CHANGED, (
            f"{len(data.reversed_pairs)} order-certain pair(s) reversed (the caller's Holm, 95% upper end below zero); "
            "the controls do not behave as predicted, so the cause is not attributed"
        )

    if data.tied_pairs:
        return VERDICT_TIED, (
            f"{len(data.tied_pairs)} order-certain pair(s) lie apart beyond +-{data.order_tie_bound} under the "
            f"counterfactual fill and within +-{data.order_tie_bound} under the existing ROAD fill, and no pair "
            f"reversed; {_positive_control_status(data)}"
        )

    if all(iv.inside(data.equivalence_bound) for iv in data.responses.values()):
        return VERDICT_NO_RESPONSE, (
            f"every method's response interval lies inside +-{data.equivalence_bound} over the exposure k"
        )

    if not data.positive_control_detected:
        return VERDICT_REVERSAL_POWER_UNCONFIRMED, (
            f"no order-certain pair reversed or tied, but {_positive_control_status(data)}; "
            "the run cannot say the method order is kept"
        )

    # Holm over the designed method count, then the 95% lower end: both must say "above zero"
    passed = holm({m: iv.p for m, iv in data.responses.items()}, n_tests=len(data.methods), alpha=data.interval_alpha)
    if any(data.responses[m].ci95[0] > 0 for m in passed):
        return VERDICT_RESPONSE_NO_REORDER, (
            "at least one method's response is above zero with Holm, and no order-certain pair reversed"
        )

    return VERDICT_UNDECIDABLE, "no row of the table matched; report which interval blocked it"
