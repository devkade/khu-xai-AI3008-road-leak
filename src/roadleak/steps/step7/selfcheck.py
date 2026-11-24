"""Step 7's acceptance check (docs/experiment.md Step 7 통과 조건, R148).

About 100 random (image pair, ranking, k, noise seed) rows are compared against Quantus itself: the scale-1
ActualImputation must equal `noisy_linear_imputation(shortcut_image, idx, noise=sigma)` within 1e-9. The reference
is Quantus, not our solver. Quantus draws its noise from the global numpy RNG, so the state is saved and restored,
and the same epsilon is recovered by calling Quantus twice (noise=sigma and noise=0) from the same state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from quantus.functions.perturb_func import noisy_linear_imputation

from roadleak.imputation import counterfactual_imputation
from roadleak.provenance.lock.verify import DeltaLockClearance
from roadleak.scoring.key import AttributionMaps
from roadleak.steps.step7.imputations import ActualImputation
from roadleak.types import ErasedRegion, ImagePair, RoadSpec, StoredNoise, erased_region

TOLERANCE = 1e-9


class SelfCheckError(RuntimeError):
    pass


def _quantus_reference(pair: ImagePair, region: ErasedRegion, sigma: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Quantus NLI of the shortcut image with noise, and the epsilon it used. Global RNG state is restored."""
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        at = np.random.get_state()
        with_noise = np.asarray(noisy_linear_imputation(pair.shortcut.copy(), region.idx.copy(), noise=sigma))  # pyright: ignore[reportArgumentType]
        np.random.set_state(at)
        without = np.asarray(noisy_linear_imputation(pair.shortcut.copy(), region.idx.copy(), noise=0.0))  # pyright: ignore[reportArgumentType]
    finally:
        np.random.set_state(state)
    c = pair.clean.shape[0]
    eps = (with_noise - without).reshape(c, -1)[:, region.idx] / sigma
    return with_noise, eps


def run_selfcheck(
    clearance: DeltaLockClearance,
    *,
    pairs: Sequence[ImagePair],
    rankings: Sequence[AttributionMaps],
    spec: RoadSpec,
    noise_seeds: Sequence[int],
    n_rows: int = 100,
    draw_seed: int = 0,
    ks_by_ranking: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Raise SelfCheckError above the tolerance; otherwise return the result that Step 7 records.

    A watermark shape draws its k from `ks_by_ranking`, the k Step 7 scores it at; every other ranking from `spec.ks`.
    """
    actual = ActualImputation(clearance, 1.0)
    rng = np.random.default_rng(draw_seed)
    worst, where = 0.0, ""
    checked = 0
    for _ in range(n_rows):
        pi = int(rng.integers(len(pairs)))
        maps = rankings[int(rng.integers(len(rankings)))]
        ks = tuple((ks_by_ranking or {}).get(maps.name, spec.ks))
        k = int(ks[int(rng.integers(len(ks)))])
        seed = int(noise_seeds[int(rng.integers(len(noise_seeds)))])
        pair = pairs[pi]
        region = erased_region(maps.maps[pi], k, spec.tie_seed, pair.id)
        if len(region.idx) == 0:
            continue
        reference, eps = _quantus_reference(pair, region, spec.sigma, seed)
        noise = StoredNoise(seed, pair.id, k, eps)
        ours = actual.apply(pair, region, counterfactual_imputation(pair, region, noise, spec.sigma))
        gap = float(np.abs(ours - reference).max())
        checked += 1
        if gap > worst:
            worst, where = gap, f"pair={pair.id} ranking={maps.name} k={k} seed={seed}"
    if checked == 0:
        raise SelfCheckError("no row could be checked")
    if worst > TOLERANCE:
        raise SelfCheckError(f"scale-1 actual imputation differs from Quantus by {worst:.3e} at {where}")
    return {
        "rows_checked": checked,
        "max_gap": worst,
        "tolerance": TOLERANCE,
        "worst_at": where,
        "lock_commit": actual.lock_commit,
    }
