"""Per-image spatial ranking and nested erased regions (no channel indices)."""

import numpy as np


def pixel_ranking(scores: np.ndarray, *, seed: int) -> np.ndarray:
    """Rank a single H,W map, descending; randomise ties with a saved image seed."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("scores must be a nonempty finite H,W map")
    permutation = np.random.default_rng(seed).permutation(scores.size)
    return permutation[
        np.argsort(-scores.astype(np.float64).ravel()[permutation], kind="stable")
    ]


def erased_indices(ranking: np.ndarray, percentage: float) -> np.ndarray:
    """Take floor(H*W*k/100) spatial indices; k=100 is singular for NLI."""
    ranking = np.asarray(ranking)
    if (
        ranking.ndim != 1
        or not ranking.size
        or not np.issubdtype(ranking.dtype, np.integer)
        or not np.array_equal(np.sort(ranking), np.arange(ranking.size))
    ):
        raise ValueError("ranking must be a permutation of spatial indices")
    if not np.isfinite(percentage) or not 0 <= percentage < 100:
        raise ValueError("percentage must be in [0, 100)")
    return ranking[: int(ranking.size * percentage / 100)].copy()
