"""The noise-free NLI solve L_M on Quantus 0.6.0. Private: only `imputation` and `step7` import it.

Quantus writes the solution in the dtype of the input array, so the caller must pass float64
(docs/experiment.md 2). It also draws from the global numpy RNG even with noise=0, so the state is restored.
"""

from __future__ import annotations

import numpy as np
from quantus.functions.perturb_func import noisy_linear_imputation


def solve(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    if arr.dtype != np.float64:
        raise TypeError(f"float64 required (docs/experiment.md 2), got {arr.dtype}")
    state = np.random.get_state()
    try:
        return np.asarray(noisy_linear_imputation(arr.copy(), np.asarray(idx).copy(), noise=0.0))  # pyright: ignore[reportArgumentType]
    finally:
        np.random.set_state(state)
