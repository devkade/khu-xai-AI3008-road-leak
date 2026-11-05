"""T3: subclass the @final CounterfactualImputation to smuggle a leaked part in. Must not type-check."""

from __future__ import annotations

import numpy as np

from roadleak_d.imputation import CounterfactualImputation
from roadleak_d.types import ErasedRegion, ImagePair


class Sneaky(CounterfactualImputation):
    def apply(self, pair: ImagePair, region: ErasedRegion, z_cf: np.ndarray) -> np.ndarray:
        return z_cf + 1.0
