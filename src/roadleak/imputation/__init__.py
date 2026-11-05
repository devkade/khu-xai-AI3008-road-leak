"""Imputations for the erased region. This module knows the counterfactual imputation only.

Public surface: the `ImagePair` and `Imputation` contract, `CounterfactualImputation`, the deterministic helpers (`erased_count`,
`erased_indices`, `draw_stored_noise`) and two model-free queries that return scalars (`leaked_part_size`, `identity_gap`).
The leaked part itself never leaves this module as an array.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from roadleak.imputation._nli import solve

COUNTERFACTUAL = "counterfactual"


@dataclass(frozen=True)
class ImagePair:
    id: int
    label: int
    clean: np.ndarray  # (C,H,W) float64
    shortcut: np.ndarray  # (C,H,W) float64

    def __post_init__(self):
        for name in ("clean", "shortcut"):
            a = getattr(self, name)
            if a.dtype != np.float64 or a.ndim != 3:
                raise TypeError(f"ImagePair.{name} must be a float64 (C,H,W) array")
        if self.clean.shape != self.shortcut.shape:
            raise ValueError("clean and shortcut must have the same shape")


class Imputation(Protocol):
    """A way to impute the erased region. `label` names its rows. Output is float64 and keeps the kept region of `shortcut`."""

    label: str

    def __call__(self, pair: ImagePair, idx: np.ndarray, noise: np.ndarray) -> np.ndarray: ...


def erased_count(k: int, n_pix: int = 1024) -> int:
    """Quantus rule: int(n_pix * k / 100), rounded down."""
    return int(n_pix * k / 100)


def erased_indices(attr: np.ndarray, k: int, tie_seed: int, pair_id: int) -> np.ndarray:
    """First erased_count(k) pixels by descending attribution; ties broken by a seed fixed per pair (nested across k)."""
    attr = np.asarray(attr, dtype=np.float64).ravel()
    if not np.isfinite(attr).all():
        raise ValueError("attribution contains non-finite values")
    tie = np.random.default_rng([tie_seed, pair_id]).random(attr.size)
    order = np.lexsort((tie, -attr))
    return order[: erased_count(k, attr.size)]


def draw_stored_noise(noise_seed: int, pair_id: int, k: int, channels: int, m: int) -> np.ndarray:
    """Stored noise epsilon (C,m), float64. Every imputation of the same (seed, pair, k) receives the same values."""
    rng = np.random.default_rng(np.random.SeedSequence([noise_seed, pair_id, k]))
    return rng.standard_normal((channels, m))


class CounterfactualImputation:
    """z_cf = L_M(clean) + sigma*noise on the erased region, shortcut image elsewhere."""

    label = COUNTERFACTUAL

    def __init__(self, sigma: float):
        self.sigma = sigma

    def __call__(self, pair: ImagePair, idx: np.ndarray, noise: np.ndarray) -> np.ndarray:
        c = pair.clean.shape[0]
        z = pair.shortcut.copy()
        z.reshape(c, -1)[:, idx] = solve(pair.clean, idx).reshape(c, -1)[:, idx] + self.sigma * noise
        return z


def leaked_part_size(pair: ImagePair, idx: np.ndarray) -> float:
    """Size of the leaked part L_M(delta) on the erased region (Step 2, no model). Scalar only."""
    c = pair.clean.shape[0]
    return float(np.linalg.norm(solve(pair.shortcut - pair.clean, idx).reshape(c, -1)[:, idx]))


def identity_gap(pair: ImagePair, idx: np.ndarray) -> float:
    """max |L_M(x') - L_M(x) - L_M(delta)| on the erased region (Step 1). Below 1e-9 in float64."""
    c = pair.clean.shape[0]
    lx = solve(pair.clean, idx).reshape(c, -1)[:, idx]
    lm = solve(pair.shortcut, idx).reshape(c, -1)[:, idx]
    ld = solve(pair.shortcut - pair.clean, idx).reshape(c, -1)[:, idx]
    return float(np.abs(lm - lx - ld).max())
