"""Noise-free linear NLI solve (L_M) on top of Quantus 0.6.0. Private: only `imputation` and `step7` import it."""

import numpy as np
from quantus.functions.perturb_func import noisy_linear_imputation


def solve(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Return L_M(arr): arr (C,H,W) float64 with the pixels `idx` (flat over H*W) replaced by the NLI solution."""
    if arr.dtype != np.float64:
        raise TypeError(f"float64 required (docs/experiment.md 2), got {arr.dtype}")
    state = np.random.get_state()  # Quantus draws from the global RNG even with noise=0
    try:
        return noisy_linear_imputation(arr.copy(), np.asarray(idx).copy(), noise=0.0)
    finally:
        np.random.set_state(state)
