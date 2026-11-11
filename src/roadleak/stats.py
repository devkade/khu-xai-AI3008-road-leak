"""The numbers behind the verdict: bootstrap intervals, Holm, response and order margin (docs/experiment.md 4절).

Every interval here resamples **models and image pairs independently**, because both are drawn again in a rerun.
`bootstrap` returns draws so one resample feeds several statistics (a difference and its sign test share draws).

No interval level or draw count has a default here: the callers read `bootstrap_draws` and the two interval alphas
from the prereg (Step 0), so a number of 4절 never lives in this file.

Two scores, as docs/experiment.md 4절 defines them. The response is a change in the correct-class **probability**
(`p_correct`). The ROAD score is the **accuracy** averaged over the summary range (`correct`, lower is more
faithful), so the method order, the order margin and the order-certain pairs are computed from `correct`.

Holm is applied over the six method pairs *and* over the four methods, always with the full count even when some
pairs are uncertain: an adjusted threshold that shrinks because a pair dropped is the same selection bias the
pre-registration exists to prevent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


class StatsError(RuntimeError):
    pass


def bootstrap(
    values: np.ndarray,
    *,
    n_boot: int,
    seed: int = 0,
    clusters: np.ndarray | None = None,
    pair_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Resample models and shared image pairs independently (crossed bootstrap).

    With clusters, pair_ids is required: each model must evaluate the same image
    pairs exactly once after averaging k/noise. Each draw selects one shared list
    of image ids for all selected models, preserving image-specific variation.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise StatsError("bootstrap needs at least one value")
    if values.ndim != 1 or not np.isfinite(values).all():
        raise StatsError("bootstrap values contain NaN/Inf or are not 1D; a missing score is never averaged away")
    if n_boot < 1:
        raise StatsError(f"n_boot must be at least 1, got {n_boot}")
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
    if pair_ids is None or len(pair_ids) != n:
        raise StatsError("pair_ids must line up with values for a crossed bootstrap")
    frame = pd.DataFrame({"model": clusters, "pair": pair_ids, "value": values})
    if frame.duplicated(["model", "pair"]).any():
        raise StatsError("each (model, pair_id) must appear once; average k and noise first")
    table = frame.pivot(index="model", columns="pair", values="value")
    if table.isna().any().any():
        raise StatsError("every model must evaluate the same pair_ids; missing scores are not averaged away")
    matrix = table.to_numpy()
    images = rng.integers(0, matrix.shape[1], size=(n_boot, matrix.shape[1]))
    models = rng.integers(0, matrix.shape[0], size=(n_boot, matrix.shape[0]))
    return np.array([matrix[np.ix_(m, p)].mean() for m, p in zip(models, images, strict=True)])


def interval(draws: np.ndarray, alpha: float) -> tuple[float, float]:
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
    return float(min(1.0, max(2 * min(below, above), 1.0 / (draws.size + 1))))


def holm(p_values: Mapping[str, float], *, n_tests: int, alpha: float) -> set[str]:
    """The Holm step-down set. `n_tests` is the designed count, not the number of keys still in play."""
    if not p_values:
        return set()
    total = int(n_tests)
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


KEY_COLUMNS = ["model_id", "noise_seed", "pair_id", "k"]
SCORE_COLUMNS = {"model_id", "model_role", "noise_seed", "pair_id", "ranking", "imputation", "k", "p_correct", "correct"}


def _check_columns(scores: pd.DataFrame) -> None:
    missing = SCORE_COLUMNS - set(scores.columns)
    if missing:
        raise StatsError(f"scores is missing {sorted(missing)}")


def _role_rows(scores: pd.DataFrame, model_role: str) -> pd.DataFrame:
    rows = scores[scores["model_role"] == model_role]
    if rows.empty:
        raise StatsError(f"no scores for model role '{model_role}'")
    return rows


def _wide(rows: pd.DataFrame, columns: Sequence[str], value: str = "p_correct") -> pd.DataFrame:
    """One row per (model, noise seed, photo, k). A second row for the same key is an error, never an average."""
    if rows.duplicated(KEY_COLUMNS + list(columns)).any():
        raise StatsError("two score rows share a model, noise seed, photo, k and imputation")
    return rows.set_index(KEY_COLUMNS + list(columns))[value].astype(np.float64).unstack(list(columns))


def per_photo(frame: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One value per (model, photo): the mean over k and noise seed. Returns (values, model ids, pair ids)."""
    grouped = frame.groupby(["model_id", "pair_id"], sort=True)[column].mean().reset_index()
    return (grouped[column].to_numpy(dtype=np.float64), grouped["model_id"].to_numpy(),
            grouped["pair_id"].to_numpy())


def response_by_method(
    scores: pd.DataFrame,
    *,
    methods: Sequence[str],
    summary_ks: Sequence[int],
    exposure: Mapping[str, Sequence[int]],
    actual_label: str = "actual",
    model_role: str = "main",
) -> dict[str, pd.DataFrame]:
    """Per method, the response (actual minus counterfactual) per model, noise seed, photo and exposure k.

    `scores` has one row per (model, noise seed, pair_id, ranking, imputation, k) with `p_correct`. Only models of
    `model_role` count, so a negative control model never enters the main response; call again with
    `model_role="negative_control"` for its own response. Pairing is per model, seed, photo and k: the same erased
    region and the same stored noise are compared. A (model, seed) that has no actual rows (the pilot seed) is
    left out of the pairing. The frame has the key columns and `response`; `per_photo` turns it into bootstrap input.
    """
    _check_columns(scores)
    scores = _role_rows(scores, model_role)
    ks = {int(k) for k in summary_ks}
    out: dict[str, pd.DataFrame] = {}
    for method in methods:
        rows = scores[(scores["ranking"] == method) & (scores["k"].isin(ks))]
        if rows.empty:
            raise StatsError(f"no scores for method '{method}' in the summary range")
        allowed = {int(k) for k in exposure.get(method, [])}
        rows = rows[rows["k"].isin(allowed)]
        if rows.empty:
            raise StatsError(f"method '{method}' has no exposure k in the summary range")
        wide = _wide(rows, ["imputation"])
        if "counterfactual" not in wide.columns:
            raise StatsError(f"method '{method}' has no counterfactual rows")
        if actual_label not in wide.columns:
            raise StatsError(
                f"method '{method}' has no imputation named exactly {actual_label!r}; "
                "name the one actual imputation whose response is meant"
            )
        paired = wide[["counterfactual", actual_label]].dropna()
        if paired.empty:
            raise StatsError(f"method '{method}' has no counterfactual and actual row for the same model and seed")
        response = (paired[actual_label] - paired["counterfactual"]).rename("response")
        out[method] = response.reset_index()
    return out


def road_score_by_photo(
    scores: pd.DataFrame,
    *,
    summary_ks: Sequence[int],
    model_role: str = "main",
    imputation: str = "counterfactual",
) -> pd.DataFrame:
    """The ROAD score per (model, photo, method): the accuracy `correct` averaged over seeds and the summary range k.

    Step 5 feeds this (as `score`) to `order_certain_pairs`, so the order-certain pairs are decided on the same score
    the order margin uses (4절), and the model column lets that interval draw the models too.
    """
    _check_columns(scores)
    rows = _role_rows(scores, model_role)
    rows = rows[(rows["imputation"] == imputation) & rows["k"].isin({int(k) for k in summary_ks})]
    if rows.empty:
        raise StatsError(f"no '{imputation}' scores in the summary range")
    rows = rows.assign(correct=rows["correct"].astype(np.float64))
    out = rows.groupby(["model_id", "pair_id", "ranking"])["correct"].mean().reset_index()
    return out.rename(columns={"correct": "score"})


@dataclass(frozen=True)
class Levels:
    """The numbers the three conditions of 4절 need. All of them come from the prereg and the lock, none from here."""

    n_boot: int
    alpha_equivalence: float   # two-sided level of the interval that must lie inside the bound (0.10 gives 90%)
    alpha_difference: float    # two-sided level of the interval that must lie above zero (0.05 gives 95%)
    bound: float               # the equivalence bound, from the delta-lock tag
    seed: int = 0


def _draws(frame: pd.DataFrame, levels: Levels) -> np.ndarray:
    values, models, pair_ids = per_photo(frame, "response")
    return bootstrap(values, n_boot=levels.n_boot, seed=levels.seed, clusters=models, pair_ids=pair_ids)


def _difference(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """a minus b response, paired on model, noise seed, photo and k. A cell that only one side has is left out."""
    merged = a.merge(b, on=KEY_COLUMNS, suffixes=("_a", "_b"))
    if merged.empty:
        raise StatsError("the two responses share no model, noise seed, photo and k")
    merged["response"] = merged["response_a"] - merged["response_b"]
    return merged[[*KEY_COLUMNS, "response"]]


def _above_zero(frame: pd.DataFrame, levels: Levels) -> bool:
    return interval(_draws(frame, levels), levels.alpha_difference)[0] > 0


def _inside_bound(frame: pd.DataFrame, levels: Levels) -> bool:
    lo, hi = interval(_draws(frame, levels), levels.alpha_equivalence)
    return lo >= -levels.bound and hi <= levels.bound


def _same_methods(methods: Sequence[str], *responses: Mapping[str, object]) -> None:
    """Every response mapping must hold exactly the designed methods: a missing one must not read as "passes"."""
    if not methods:
        raise StatsError("a condition needs the designed method list")
    for given in responses:
        if set(given) != set(methods):
            raise StatsError(f"responses cover {sorted(given)}, the condition is asked for {sorted(methods)}")


def is_monotone(
    half: Mapping[str, pd.DataFrame], one: Mapping[str, pd.DataFrame], levels: Levels, *, methods: Sequence[str]
) -> bool:
    """The response grows with the leaked part scale (4절): for every method given, the scale 0.5 response has a
    95% lower end above zero and so does (scale 1 minus scale 0.5).

    Every method in `methods` must pass (no picking, 4절), and both mappings must hold exactly those methods. The
    caller passes the four judged methods. Frames come from `response_by_method` with the two `actual_label`s, which
    the caller reads from the manifest (`scoring.collect.actual_labels`).
    """
    _same_methods(methods, half, one)
    return all(_above_zero(half[m], levels) and _above_zero(_difference(one[m], half[m]), levels) for m in methods)


def is_placebo_flat(
    leak: Mapping[str, pd.DataFrame], control: Mapping[str, pd.DataFrame], levels: Levels, *, methods: Sequence[str]
) -> bool:
    """The leak control does not move the model (4절): its scale 1 response has a 90% interval inside the bound,
    and (leaked part minus control) has a 95% lower end above zero. Every method given must pass.

    `control` is the response of the leak control imputation, built by Step 7 and read from its saved scores."""
    _same_methods(methods, leak, control)
    return all(_inside_bound(control[m], levels) and _above_zero(_difference(leak[m], control[m]), levels)
               for m in methods)


def is_negative_control_flat(
    half: Mapping[str, pd.DataFrame], one: Mapping[str, pd.DataFrame], levels: Levels, *, methods: Sequence[str]
) -> bool:
    """The negative control model is flat (4절): its scale 0.5 and scale 1 responses both have a 90% interval inside
    the bound. Frames come from `response_by_method(..., model_role="negative_control")` on the exposure k."""
    _same_methods(methods, half, one)
    return all(_inside_bound(half[m], levels) and _inside_bound(one[m], levels) for m in methods)


def reversed_pairs(margin_draws: Mapping[str, np.ndarray], *, n_tests: int, alpha: float) -> list[str]:
    """The order-certain pairs that reversed (4절 rows 1 and 2): Holm over the designed pair count, and a 95% upper
    end below zero. `margin_draws` holds the bootstrap draws of each order-certain pair's margin; `n_tests` is the
    designed count (6 pairs), never the number of certain pairs. The result is sorted by name."""
    passed = holm({name: sign_p_value(d) for name, d in margin_draws.items()}, n_tests=n_tests, alpha=alpha)
    return sorted(name for name in passed if interval(margin_draws[name], alpha)[1] < 0)


def counterfactual_direction(
    scores: pd.DataFrame,
    *,
    pairs: Sequence[tuple[str, str]],
    summary_ks: Sequence[int],
    model_role: str = "main",
    locked: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Per pair, the sign of the mean counterfactual ROAD score difference (first minus second), +1 or -1.

    The ROAD score is the accuracy `correct` (4절), not the probability.

    One sign for the whole pair (all models, photos and k), the order Step 5 locks. A tie has no direction. When
    `locked` holds the directions from the locked `pairs.json`, a different computed sign is an error.
    """
    _check_columns(scores)
    rows = _role_rows(scores, model_role)
    rows = rows[(rows["imputation"] == "counterfactual") & rows["k"].isin({int(k) for k in summary_ks})]
    if rows.empty:
        raise StatsError("no counterfactual scores in the summary range")
    table = rows.assign(correct=rows["correct"].astype(np.float64)).groupby("ranking")["correct"].mean()
    out: dict[str, int] = {}
    for a, b in pairs:
        for method in (a, b):
            if method not in table.index:
                raise StatsError(f"no scores for method '{method}'")
        diff = float(table[a] - table[b])
        if diff == 0:
            raise StatsError(f"the counterfactual order of {a} and {b} is a tie")
        name = f"{a}|{b}"
        out[name] = 1 if diff > 0 else -1
        if locked is not None and locked.get(name) != out[name]:
            raise StatsError(f"pair {name} has computed sign {out[name]}, the locked direction is {locked.get(name)!r}")
    return out


def order_margin_by_pair(
    scores: pd.DataFrame,
    *,
    pairs: Sequence[tuple[str, str]],
    summary_ks: Sequence[int],
    signs: Mapping[str, int],
    actual_label: str = "actual",
    model_role: str = "main",
) -> dict[str, pd.DataFrame]:
    """Per pair, the order margin: the actual ROAD score difference times the pair's counterfactual sign (`signs`).

    The ROAD score is the accuracy `correct` (4절), not the probability; `signs` is +1 or -1.

    The sign belongs to the pair (`counterfactual_direction`, or the direction locked in `pairs.json`), never to one
    photo: a per-photo sign would turn a reversal of the whole pair into noise around zero. A positive margin keeps
    the counterfactual order; a negative one reverses it. `actual_label` names the one actual imputation, as in
    `response_by_method`. The frame has the key columns and `margin`.
    """
    _check_columns(scores)
    rows = _role_rows(scores, model_role)
    rows = rows[rows["k"].isin({int(k) for k in summary_ks})]
    if rows.empty:
        raise StatsError("no scores in the summary range")
    wide = _wide(rows, ["ranking", "imputation"], value="correct")
    out: dict[str, pd.DataFrame] = {}
    for a, b in pairs:
        name = f"{a}|{b}"
        if signs.get(name) not in (1, -1):
            raise StatsError(f"pair {name} needs a counterfactual sign of +1 or -1, got {signs.get(name)!r}")
        for method in (a, b):
            if method not in wide.columns.get_level_values("ranking"):
                raise StatsError(f"no scores for method '{method}'")
        for method in (a, b):
            if (method, actual_label) not in wide.columns:
                raise StatsError(f"method '{method}' has no imputation named exactly {actual_label!r}")
        diff = (wide[(a, actual_label)] - wide[(b, actual_label)]).dropna()
        out[name] = (signs[name] * diff).rename("margin").reset_index()
    return out


def summarise(draws: Mapping[str, np.ndarray], *, alpha: float) -> dict[str, dict[str, float]]:
    """Estimate, interval and p-value for each named sample, in one table for the report."""
    return {
        name: {"estimate": float(np.mean(d)), "ci": interval(d, alpha), "p": sign_p_value(d)}
        for name, d in draws.items()
    }
