"""Step 3: turn the pilot's counterfactual scores into the values `prereg-v2` fixes (docs/experiment.md 3.1 Step 3).

Three things are decided here, and each is a rule from docs/experiment.md 5절 or #21:

    summary range  the k where the counterfactual probability is inside `probability_window` for at least
                   `min_methods` of the four methods (the random control is not counted), and where the erased region
                   is exposure. Eight k or more, otherwise Step 3 fails.
    alpha          `step3_alpha.choose_alpha` over the pilot's gate and clean accuracy.
    N              the number of method pairs whose counterfactual score difference is certain (its interval excludes
                   zero). The team reads that number and fixes N in `prereg-v2`. Zero certain pairs stops Step 3
                   so the team hears about it before anything is fixed (#50).

`write_prereg_v2` produces the YAML text; committing it and tagging `prereg-v2` stay with a human.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from roadleak.provenance.prereg import Prereg
from roadleak.stats import bootstrap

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


def require_summary_range(ks: Sequence[int], min_ks: int = MIN_SUMMARY_K) -> tuple[int, ...]:
    """Apply the minimum number of registered deletion percentages."""
    if len(ks) < min_ks:
        raise PilotError(
            f"the summary range has {len(ks)} k, fewer than {min_ks}: Step 3 fails (docs/experiment.md 3.1)"
        )
    return tuple(sorted(int(k) for k in ks))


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
    draws models and shared image pairs independently, because both are drawn again in a rerun (4절). The pilot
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
    if len(scores) < 2:
        raise PilotError("a bootstrap over image pairs needs at least two pairs")
    out: dict[tuple[str, str], dict[str, object]] = {}
    for a, b in method_pairs:
        diff = scores[a] - scores[b]
        models = diff.index.get_level_values("model_id").to_numpy()
        pair_ids = diff.index.get_level_values("pair_id").to_numpy()
        if len(np.unique(models)) == 1:
            draws = bootstrap(diff.to_numpy(), n_boot=n_boot, seed=seed)
        else:
            draws = bootstrap(diff.to_numpy(), n_boot=n_boot, seed=seed, clusters=models, pair_ids=pair_ids)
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
    min_methods: int = 2,
    summary_min_ks: int = MIN_SUMMARY_K,
    road_scores: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Everything `prereg-v2` fixes, computed from the pilot artifacts in one place."""
    selected = summary_range_ks(scores, exposure, window=window, methods=methods, min_methods=min_methods)
    ks = require_summary_range(selected, summary_min_ks)
    if road_scores is not None and (
        "random" not in road_scores or not any(road_scores[m] < road_scores["random"] for m in methods if m != "random")
    ):
        raise PilotError("No attribution method scored lower than random in the summary range.")
    n_certain = count_certain_pairs(intervals)
    if n_certain == 0:
        raise PilotError(
            f"no method pair out of {len(intervals)} has a certain counterfactual order: Step 3 stops and the team "
            "decides what to do before prereg-v2 (#50)"
        )
    return {
        "summary_range_ks": list(ks),
        "probability_window": [float(window[0]), float(window[1])],
        "order_certain_min_n": n_certain,
        "alpha": float(alpha),
        "watermark_size": int(watermark_size),
    }
