"""Step 2's model-free exposure check: at which k is the leaked part larger than the noise (docs/experiment.md 5절).

A k is *exposure* when the leaked part on the erased region is larger than the noise the imputation adds. The rule is
`leaked_part_size >= exposure_min_ratio` with the ratio read from `configs/prereg.yaml`: the team fixed "ratio >= 1 at
sigma = 0.01" and the value lives there, not here.

This module only decides the criterion. Which ranking to use, how many k are needed (docs 3.1 Step 2's "10 or more")
and the retry rule belong to the Step 2 script.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing

import numpy as np

from roadleak import parallel
from roadleak.attribution.model_free import coverage
from roadleak.imputation import leaked_part_size
from roadleak.types import ImagePair, ShortcutDescriptor, erased_count, erased_region

VALIDATION_PHOTOS = 200
MIN_EXPOSURE_KS = 10


class ExposureError(RuntimeError):
    pass


def leaked_part_ratio(pair: ImagePair, attr: np.ndarray, k: int, spec_tie_seed: int, sigma: float) -> float:
    """The ratio for one (image pair, ranking, k): leaked part over noise."""
    region = erased_region(attr, k, spec_tie_seed, pair.id)
    return leaked_part_size(pair, region.idx, sigma)


def _block_ratios(shared: tuple, task: tuple[str, int, int, int]) -> list[float]:
    pairs, rankings, tie_seed, sigma = shared
    name, k, start, stop = task
    attrs = rankings[name]
    return [leaked_part_ratio(p, a, k, tie_seed, sigma) for p, a in zip(pairs[start:stop], attrs[start:stop], strict=True)]


def mean_leak_to_noise(
    pairs: Sequence[ImagePair],
    rankings: Mapping[str, np.ndarray],
    ks: Sequence[int],
    *,
    sigma: float,
    tie_seed: int,
    workers: int | None = None,
) -> dict[str, dict[int, float]]:
    """Mean of the per-image ratio for each ranking and deletion percentage.

    The ratios are computed by `roadleak.parallel` workers (default: every CPU this process has) and averaged in
    image order, so the means do not depend on the worker count.
    """
    if not pairs:
        raise ExposureError("the exposure check needs at least one image pair")
    prepared = {}
    for name, attrs in rankings.items():
        attrs = np.asarray(attrs, dtype=np.float64)
        if attrs.ndim == 1:  # a model-free ranking, one map for every pair
            attrs = np.repeat(attrs[None, :], len(pairs), axis=0)
        if len(attrs) != len(pairs):
            raise ExposureError(f"ranking '{name}' has {len(attrs)} maps for {len(pairs)} image pairs")
        prepared[name] = attrs
    workers = parallel.cpu_count() if workers is None else workers
    tasks = [(name, int(k), start, stop) for name in prepared for k in ks
             for start, stop in parallel.blocks(len(pairs), workers)]
    collected: dict[str, dict[int, list[float]]] = {name: {int(k): [] for k in ks} for name in prepared}
    shared = (pairs, prepared, tie_seed, sigma)
    with closing(parallel.ordered_map(_block_ratios, shared, tasks, workers=workers)) as results:
        for (name, k, _, _), ratios in zip(tasks, results, strict=True):
            collected[name][k].extend(ratios)
    return {name: {k: float(np.mean(ratios)) for k, ratios in per_k.items()} for name, per_k in collected.items()}


def exposure_flags(ratios: Mapping[str, Mapping[int, float]], min_ratio: float) -> dict[str, dict[int, bool]]:
    """Apply the registered exposure threshold to individual-model or pooled means."""
    if not np.isfinite(min_ratio) or min_ratio < 0:
        raise ExposureError(f"exposure_min_ratio must be finite and non-negative, got {min_ratio}")
    return {name: {int(k): ratio >= min_ratio for k, ratio in by_k.items()} for name, by_k in ratios.items()}


def exposure_ks(
    pairs: Sequence[ImagePair], rankings: Mapping[str, np.ndarray], ks: Sequence[int], *,
    sigma: float, min_ratio: float, tie_seed: int,
) -> dict[str, dict[int, bool]]:
    """Mark each k where the mean ratio reaches the registered threshold."""
    return exposure_flags(mean_leak_to_noise(pairs, rankings, ks, sigma=sigma, tie_seed=tie_seed), min_ratio)


def exposure_summary(
    pairs: Sequence[ImagePair],
    rankings: Mapping[str, np.ndarray],
    ks: Sequence[int],
    descriptor: ShortcutDescriptor,
    *,
    sigma: float,
    min_ratio: float,
    tie_seed: int,
) -> dict[str, dict[str, object]]:
    """What Step 2 reports per ranking: the exposure k count, their k values, and the coverage at each k."""
    exposure = exposure_ks(pairs, rankings, ks, sigma=sigma, min_ratio=min_ratio, tie_seed=tie_seed)
    broadcast = {name: np.repeat(np.asarray(attrs, dtype=np.float64).reshape(1, -1), len(pairs), axis=0)
                 if np.asarray(attrs).ndim == 1 else np.asarray(attrs) for name, attrs in rankings.items()}
    summary: dict[str, dict[str, object]] = {}
    for name, per_k in exposure.items():
        attrs = broadcast[name]
        covered = {}
        for k in ks:
            region = erased_region(attrs[0], k, tie_seed, pairs[0].id)
            covered[int(k)] = round(coverage(region, descriptor), 4)
        exposed = sorted(k for k, on in per_k.items() if on)
        summary[name] = {"n_exposure": len(exposed), "exposure_ks": exposed, "coverage": covered}
    return summary


def count_erased(k: int, n_pix: int = 1024) -> int:
    """Re-exported so a Step 2 script does not import two modules for one number."""
    return erased_count(k, n_pix)
