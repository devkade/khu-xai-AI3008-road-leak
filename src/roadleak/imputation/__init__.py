"""Imputations for the erased region. This module knows the counterfactual imputation only.

Public surface: the `Imputation` contract, `CounterfactualImputation`, and two model-free queries that return
scalars (`leaked_part_size`, `identity_gap`). The leaked part itself never leaves this module as an array.
The data types (`ImagePair`, `ErasedRegion`, `StoredNoise`) live in `roadleak.types`, because the scoring loop and
the provenance checks read them too (docs/experiment.md 3.2 item 5).
"""

from typing import Protocol

import numpy as np

from roadleak.imputation._nli import solve
from roadleak.types import ImagePair, StoredNoise

COUNTERFACTUAL = "counterfactual"


class Imputation(Protocol):
    """A way to impute the erased region. `label` names its rows. Output is float64 and keeps the kept region of `shortcut`."""

    label: str

    def __call__(self, pair: ImagePair, region: "ErasedRegionLike", noise: StoredNoise) -> np.ndarray: ...


class ErasedRegionLike(Protocol):
    """What an imputation needs from an erased region: the flat pixel indices."""

    idx: np.ndarray


class CounterfactualImputation:
    """z_cf = L_M(clean) + sigma*noise on the erased region, shortcut image elsewhere."""

    label = COUNTERFACTUAL

    def __init__(self, sigma: float):
        self.sigma = sigma

    def __call__(self, pair: ImagePair, region: ErasedRegionLike, noise: StoredNoise) -> np.ndarray:
        c = pair.clean.shape[0]
        idx = region.idx
        z = pair.shortcut.copy()
        z.reshape(c, -1)[:, idx] = solve(pair.clean, idx).reshape(c, -1)[:, idx] + self.sigma * noise.values
        return z


def leaked_part_size(pair: ImagePair, idx: np.ndarray) -> float:
    """Size of the leaked part L_M(delta) on the erased region (Step 2, no model). Scalar only."""
    c = pair.clean.shape[0]
    return float(np.linalg.norm(solve(pair.shortcut - pair.clean, idx).reshape(c, -1)[:, idx]))


def identity_gap(pair: ImagePair, idx: np.ndarray) -> float:
    """max |L_M(x') - L_M(x) - L_M(delta)| on the erased region (Step 1). Below 1e-9 in float64."""
    c = pair.clean.shape[0]
    lx = solve(pair.clean, idx).reshape(c, -1)[:, idx]
    ls = solve(pair.shortcut, idx).reshape(c, -1)[:, idx]
    ld = solve(pair.shortcut - pair.clean, idx).reshape(c, -1)[:, idx]
    return float(np.abs(ls - lx - ld).max())
