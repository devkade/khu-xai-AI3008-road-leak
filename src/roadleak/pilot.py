"""Step 3: turn the pilot's counterfactual scores into the values `prereg-v2` fixes (docs/experiment.md 3.1 Step 3).

Three things are decided here, and each is a rule from docs/experiment.md 5절 or #21:

    summary range  the k where the counterfactual probability is inside `probability_window` for at least
                   `min_methods` of the four methods (the random control is not counted), and where the erased region
                   is exposure. Eight k or more, otherwise Step 3 fails.
    alpha          `models.alpha.choose_alpha` over the pilot's gate and clean accuracy.
    N              the number of method pairs whose counterfactual score difference is certain (its interval excludes
                   zero). The team reads that number and fixes N in `prereg-v2`.

`write_prereg_v2` produces the YAML text; committing it and tagging `prereg-v2` stay with a human.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from roadleak.provenance.prereg import Prereg

MIN_SUMMARY_K = 8


class PilotError(RuntimeError):
    pass


def summary_range_ks(
    scores: pd.DataFrame,
    exposure: Mapping[str, Mapping[int, bool]],
    *,
    window: Sequence[float],
    methods: Sequence[str],
    min_methods: int = 2,
    control: str = "random",
) -> tuple[int, ...]:
    """The k that Step 3 fixes for the summary range.

    `scores` is one row per (ranking, k, pair) from a counterfactual scoring run. `exposure` is
    `exposure.exposure_ks`'s per-ranking answer. A k counts when its mean counterfactual probability over the pairs
    lies inside `window` for at least `min_methods` methods, and the erased region is exposure for that method.
    """
    if len(window) != 2:
        raise PilotError(f"probability_window must have two ends, got {list(window)}")
    low, high = float(window[0]), float(window[1])
    named = [m for m in methods if m != control]
    if len(named) < min_methods:
        raise PilotError(f"{len(named)} methods cannot satisfy min_methods={min_methods}")
    if "imputation" in scores.columns:
        scores = scores[scores["imputation"] == "counterfactual"]
    if scores.empty:
        raise PilotError("the pilot produced no counterfactual scores")

    means = scores.groupby(["ranking", "k"])["p_correct"].mean()
    candidates = sorted({int(k) for k in scores["k"].unique()})
    chosen = []
    for k in candidates:
        inside = 0
        for method in named:
            if method not in means.index.get_level_values("ranking"):
                raise PilotError(f"the pilot has no counterfactual scores for method '{method}'")
            value = float(means.loc[(method, k)])
            is_exposed = exposure.get(method, {}).get(int(k), False)
            if is_exposed and low <= value <= high:
                inside += 1
        if inside >= min_methods:
            chosen.append(k)
    return tuple(chosen)


def require_summary_range(ks: Sequence[int]) -> tuple[int, ...]:
    """Step 3's pass condition: fewer than eight k means the ROAD summary cannot carry the response."""
    if len(ks) < MIN_SUMMARY_K:
        raise PilotError(
            f"the summary range has {len(ks)} k, fewer than {MIN_SUMMARY_K}: Step 3 fails (docs/experiment.md 3.1)"
        )
    return tuple(sorted(int(k) for k in ks))


def _draw_means(by_model: Sequence[np.ndarray], n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """`n_boot` means. One model: resample its photos. Several: resample the models, then the photos inside each."""
    if len(by_model) == 1:
        diff = by_model[0]
        return np.array([diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(n_boot)])
    draws = np.empty(n_boot)
    for b in range(n_boot):
        picked = rng.integers(0, len(by_model), len(by_model))
        parts = [by_model[m][rng.integers(0, by_model[m].size, by_model[m].size)] for m in picked]
        draws[b] = np.concatenate(parts).mean()
    return draws


def pair_difference_intervals(
    row_means: pd.DataFrame,
    method_pairs: Sequence[tuple[str, str]],
    *,
    n_boot: int = 5000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[tuple[str, str], dict[str, object]]:
    """Per method pair, the interval of the counterfactual score difference, and whether it excludes zero.

    `row_means` has one row per (model_id, pair_id, ranking) with the ROAD score of that image pair. The bootstrap
    draws models and then image pairs inside each drawn model, because both are drawn again in a rerun (4절). The pilot
    has one model, so there only the image pairs are drawn. A missing score, a NaN, or a second row for the same
    (model_id, pair_id, ranking) is an error: it must not turn a pair into an uncertain one or average away.
    """
    needed = {"model_id", "pair_id", "ranking", "score"}
    if needed - set(row_means.columns):
        raise PilotError(f"row_means is missing {sorted(needed - set(row_means.columns))}")
    if row_means["score"].isna().any():
        raise PilotError("row_means has a NaN score; a missing measurement is not averaged away")
    if row_means.duplicated(["model_id", "pair_id", "ranking"]).any():
        raise PilotError("row_means has two rows for one (model_id, pair_id, ranking)")
    scores = row_means.pivot(index=["model_id", "pair_id"], columns="ranking", values="score")
    missing = [m for pair in method_pairs for m in pair if m not in scores.columns]
    if missing:
        raise PilotError(f"the pilot has no scores for {sorted(set(missing))}")
    used = sorted({m for pair in method_pairs for m in pair})
    if scores[used].isna().any().any():
        raise PilotError("a (model_id, pair_id) has no score for every method of the pairs")
    rng = np.random.default_rng(seed)
    if len(scores) < 2:
        raise PilotError("a bootstrap over image pairs needs at least two pairs")
    out: dict[tuple[str, str], dict[str, object]] = {}
    for a, b in method_pairs:
        diff = scores[a] - scores[b]
        by_model = [g.to_numpy() for _, g in diff.groupby(level="model_id")]
        draws = _draw_means(by_model, n_boot, rng)
        lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
        out[(a, b)] = {"diff": float(diff.mean()), "ci": (float(lo), float(hi)), "certain": bool(lo > 0 or hi < 0)}
    return out


def count_certain_pairs(intervals: Mapping[tuple[str, str], Mapping[str, object]]) -> int:
    """The number the team reads before fixing N in `prereg-v2` (#21)."""
    return sum(1 for row in intervals.values() if row["certain"])


def write_prereg_v2(base: Prereg, decisions: Mapping[str, object]) -> str:
    """The YAML text for `prereg-v2`, with the decided values filled in.

    Only the keys Step 3 owns are accepted; anything else is a bug in the caller, because a Step 3 script must not
    slip an extra number into the pre-registration.
    """
    allowed = {"summary_range_ks", "probability_window", "order_certain_min_n", "alpha", "watermark_size"}
    unknown = sorted(set(decisions) - allowed)
    if unknown:
        raise PilotError(f"Step 3 may decide only {sorted(allowed)}, not {unknown}")
    entries = dict(base._entries)
    for name, value in decisions.items():
        if value is None:
            raise PilotError(f"{name} has no value; Step 3 must decide it before prereg-v2")
        entries[name] = {"value": value, "status": "decided", "step": 3}
    return yaml.safe_dump(entries, sort_keys=True)


def decisions_from_pilot(
    *,
    scores: pd.DataFrame,
    exposure: Mapping[str, Mapping[int, bool]],
    window: Sequence[float],
    methods: Sequence[str],
    intervals: Mapping[tuple[str, str], Mapping[str, object]],
    alpha: float,
    watermark_size: int,
) -> dict[str, object]:
    """Everything `prereg-v2` fixes, computed from the pilot artifacts in one place."""
    ks = require_summary_range(summary_range_ks(scores, exposure, window=window, methods=methods))
    return {
        "summary_range_ks": list(ks),
        "probability_window": [float(window[0]), float(window[1])],
        "order_certain_min_n": count_certain_pairs(intervals),
        "alpha": float(alpha),
        "watermark_size": int(watermark_size),
    }
