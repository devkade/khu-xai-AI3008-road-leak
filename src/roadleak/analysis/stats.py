"""The numbers behind the verdict: bootstrap intervals, Holm, response and order margin (docs/experiment.md 4절).

Every interval here resamples **models and image pairs independently**, because both are drawn again in a rerun.
`bootstrap` returns draws so one resample feeds several statistics (a difference and its sign test share draws).

Holm is applied over the six method pairs *and* over the four methods, always with the full count even when some
pairs are uncertain: an adjusted threshold that shrinks because a pair dropped is the same selection bias the
pre-registration exists to prevent.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

ALPHA = 0.05


class StatsError(RuntimeError):
    pass


def bootstrap(
    values: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 0,
    clusters: np.ndarray | None = None,
) -> np.ndarray:
    """Draw `n_boot` means, resampling rows (and clusters, such as models, independently) with replacement."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise StatsError("bootstrap needs at least one value")
    rng = np.random.default_rng(seed)
    n = values.size
    if clusters is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        return values[idx].mean(axis=1)
    clusters = np.asarray(clusters)
    if clusters.size != n:
        raise StatsError("clusters must line up with values")
    names = np.unique(clusters)
    if names.size < 2:
        raise StatsError("a cluster bootstrap needs at least two clusters")
    draws = np.empty(n_boot)
    for b in range(n_boot):
        picked = rng.choice(names, size=names.size, replace=True)
        rows = np.concatenate([np.flatnonzero(clusters == name) for name in picked])
        draws[b] = values[rows].mean()
    return draws


def interval(draws: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    """Percentile interval. `alpha` is two-sided: 0.05 gives the 95% interval."""
    if not 0 < alpha < 1:
        raise StatsError(f"alpha must lie in (0,1), got {alpha}")
    lo, hi = np.quantile(np.asarray(draws, dtype=np.float64), [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def sign_p_value(draws: np.ndarray) -> float:
    """Two-sided bootstrap p-value for "the mean is zero": twice the smaller tail share, floored at one draw."""
    draws = np.asarray(draws, dtype=np.float64)
    below = float((draws <= 0).mean())
    above = float((draws >= 0).mean())
    return float(min(1.0, 2 * min(below, above)))


def holm(p_values: Mapping[str, float], *, n_tests: int | None = None, alpha: float = ALPHA) -> set[str]:
    """The Holm step-down set. `n_tests` is the designed count, not the number of keys still in play."""
    if not p_values:
        return set()
    total = int(n_tests if n_tests is not None else len(p_values))
    if total < len(p_values):
        raise StatsError(f"n_tests={total} is smaller than the {len(p_values)} tests given")
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    rejected: set[str] = set()
    for rank, (name, p) in enumerate(ordered):
        threshold = alpha / (total - rank)
        if p <= threshold:
            rejected.add(name)
        else:
            break  # step-down stops at the first failure
    return rejected


def response_by_method(
    scores: pd.DataFrame,
    *,
    methods: Sequence[str],
    summary_ks: Sequence[int],
    exposure: Mapping[str, Sequence[int]],
) -> dict[str, np.ndarray]:
    """Per method, the per-photo response (actual minus counterfactual) over the summary range's exposure k.

    `scores` has one row per (pair_id, ranking, imputation, k) with `p_correct`. Pairing is per photo and k, so the
    same erased region and the same stored noise are compared.
    """
    needed = {"pair_id", "ranking", "imputation", "k", "p_correct"}
    missing = needed - set(scores.columns)
    if missing:
        raise StatsError(f"scores is missing {sorted(missing)}")
    ks = {int(k) for k in summary_ks}
    out: dict[str, np.ndarray] = {}
    for method in methods:
        rows = scores[(scores["ranking"] == method) & (scores["k"].isin(ks))]
        if rows.empty:
            raise StatsError(f"no scores for method '{method}' in the summary range")
        allowed = {int(k) for k in exposure.get(method, [])}
        rows = rows[rows["k"].isin(allowed)]
        if rows.empty:
            raise StatsError(f"method '{method}' has no exposure k in the summary range")
        pivot = rows.pivot_table(index=["pair_id", "k"], columns="imputation", values="p_correct")
        for kind in ("counterfactual", "actual"):
            if kind not in pivot.columns:
                raise StatsError(f"method '{method}' has no {kind} rows")
        out[method] = (pivot["actual"] - pivot["counterfactual"]).to_numpy(dtype=np.float64)
    return out


def order_margin_by_pair(
    scores: pd.DataFrame,
    *,
    pairs: Sequence[tuple[str, str]],
    summary_ks: Sequence[int],
) -> dict[str, np.ndarray]:
    """Per pair, the order margin per photo: actual difference with the counterfactual order's sign.

    A positive margin keeps the counterfactual order; a negative one reverses it.
    """
    rows = scores[scores["k"].isin({int(k) for k in summary_ks})]
    if rows.empty:
        raise StatsError("no scores in the summary range")
    table = rows.pivot_table(index=["pair_id", "k"], columns=["ranking", "imputation"], values="p_correct")
    out: dict[str, np.ndarray] = {}
    for a, b in pairs:
        for method in (a, b):
            if method not in table.columns.get_level_values("ranking"):
                raise StatsError(f"no scores for method '{method}'")
        cf = table.xs("counterfactual", axis=1, level="imputation")
        actual = table.xs("actual", axis=1, level="imputation")
        sign = np.sign((cf[a] - cf[b]).to_numpy(dtype=np.float64))
        if (sign == 0).all():
            raise StatsError(f"the counterfactual order of {a} and {b} is a tie for every photo")
        margin = sign * (actual[a] - actual[b]).to_numpy(dtype=np.float64)
        out[f"{a}|{b}"] = margin
    return out


def summarise(draws: Mapping[str, np.ndarray], *, alpha: float = ALPHA) -> dict[str, dict[str, float]]:
    """Estimate, interval and p-value for each named sample, in one table for the report."""
    return {
        name: {"estimate": float(np.mean(d)), "ci": interval(d, alpha), "p": sign_p_value(d)}
        for name, d in draws.items()
    }


def choose_face(values: np.ndarray, pick: Callable[[np.ndarray], float] = np.mean) -> float:
    """Small helper so a caller does not open numpy for one number in a report line."""
    return float(pick(np.asarray(values, dtype=np.float64)))
