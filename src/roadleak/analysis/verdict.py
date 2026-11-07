"""Step 9: the verdict table of docs/experiment.md 4절, as a pure function of the analysis tables.

This file is a locked path (`paths.LOCKED_PATHS`): the rules are fixed before the results are read. It takes numbers,
never scores, and it never touches the filesystem, so the verdict is a function of what Step 8 measured.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

BOUND_TOLERANCE = 1e-12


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
    n_certain_pairs: int
    min_certain_pairs: int
    equivalence_bound: float
    responses: Mapping[str, Interval]          # method -> response over the summary range's exposure k
    order_margins: Mapping[str, Interval]      # "a|b" -> order margin
    reversed_pairs: Sequence[str]              # pairs whose Holm-adjusted margin rejects zero from below
    monotone: bool                             # response grows with the leaked part scale
    placebo_flat: bool                         # the leak control's response is inside the bound
    negative_control_flat: bool                # negative control response inside the bound


VERDICT_UNAVAILABLE_BY_DESIGN = 0
VERDICT_ORDER_CHANGED_ATTRIBUTED = 1
VERDICT_ORDER_CHANGED = 2
VERDICT_NO_RESPONSE = 3
VERDICT_RESPONSE_NO_REORDER = 4
VERDICT_UNDECIDABLE = 5


def design_shortfall(data: VerdictInput) -> str | None:
    """@returns why the run cannot judge, or None when every precondition holds."""
    if len(data.summary_range_ks) < data.min_summary_range_ks:
        return f"summary range has {len(data.summary_range_ks)} k, fewer than {data.min_summary_range_ks}"
    if not data.gate_ok:
        return "the gate did not pass enough models"
    if data.n_certain_pairs < data.min_certain_pairs:
        return f"{data.n_certain_pairs} order-certain pairs, fewer than N={data.min_certain_pairs}"
    if data.equivalence_bound <= 0:
        raise VerdictError(f"equivalence bound must be positive, got {data.equivalence_bound}")
    return None


def verdict(data: VerdictInput) -> tuple[int, str]:
    """@returns (row, one line the report can quote). The first matching row wins, top to bottom."""
    shortfall = design_shortfall(data)
    if shortfall is not None:
        return VERDICT_UNAVAILABLE_BY_DESIGN, shortfall

    if data.reversed_pairs:
        if data.monotone and data.placebo_flat and data.negative_control_flat:
            return VERDICT_ORDER_CHANGED_ATTRIBUTED, (
                f"{len(data.reversed_pairs)} order-certain pair(s) reversed with Holm; "
                "the scale and the two controls behave as predicted, so the cause is the leaked part"
            )
        return VERDICT_ORDER_CHANGED, (
            f"{len(data.reversed_pairs)} order-certain pair(s) reversed with Holm; "
            "the controls do not behave as predicted, so the cause is not attributed"
        )

    if all(iv.inside(data.equivalence_bound) for iv in data.responses.values()):
        return VERDICT_NO_RESPONSE, (
            f"every method's response interval lies inside +-{data.equivalence_bound} over the exposure k"
        )

    if any(iv.ci95[0] > 0 for iv in data.responses.values()):
        return VERDICT_RESPONSE_NO_REORDER, (
            "at least one method's response is above zero with Holm, and no order-certain pair reversed"
        )

    return VERDICT_UNDECIDABLE, "no row of the table matched; report which interval blocked it"
