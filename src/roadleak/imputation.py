"""Pre-lock counterfactual components, using Quantus's float64 NLI solver."""

import numpy as np
from quantus.functions.perturb_func import noisy_linear_imputation


def _solve(image: np.ndarray, indices: np.ndarray) -> np.ndarray:
    # Quantus draws global noise even at noise=0. Do not advance caller RNG.
    state = np.random.get_state()
    try:
        if len(indices) == 1 and image.shape[0] > 1:
            # Quantus 0.6.0 squeezes the singleton RHS and cannot assign RGB.
            return np.concatenate(
                [
                    noisy_linear_imputation(channel[None], indices, noise=0.0)
                    for channel in image
                ]
            )
        return noisy_linear_imputation(image, indices, noise=0.0)
    finally:
        np.random.set_state(state)


def counterfactual_components(
    clean: np.ndarray,
    watermarked: np.ndarray,
    indices: np.ndarray,
    *,
    sigma: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (counterfactual fill, leaked part), both C,H,W float64.

    Inputs must share coordinates and input space. Only erased pixels are filled
    from clean-image NLI plus seeded noise; kept pixels retain watermarked values.
    Leaked part is noise-free and zero outside the erased region. Save sigma,
    seed and the ordered indices for reconstruction. No clipping is performed.
    This wraps Quantus's global RNG and is intended for sequential calls.
    """
    clean = np.asarray(clean, dtype=np.float64)
    watermarked = np.asarray(watermarked, dtype=np.float64)
    indices = np.asarray(indices)
    if (
        clean.ndim != 3
        or clean.shape != watermarked.shape
        or clean.shape[0] == 0
        or min(clean.shape[1:]) < 2
        or not np.isfinite(clean).all()
        or not np.isfinite(watermarked).all()
    ):
        raise ValueError("images must be matching finite C,H,W arrays with H,W >= 2")
    if (
        indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or len(np.unique(indices)) != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= clean.shape[1] * clean.shape[2])
        or len(indices) == clean.shape[1] * clean.shape[2]
    ):
        raise ValueError(
            "indices must be unique spatial integers, leaving at least one pixel"
        )
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    filled = watermarked.copy()
    leaked = np.zeros_like(clean)
    if not len(indices):
        return filled, leaked
    shape = (clean.shape[0], -1)
    epsilon = np.random.default_rng(seed).standard_normal(
        (clean.shape[0], len(indices))
    )
    filled.reshape(shape)[:, indices] = (
        _solve(clean, indices).reshape(shape)[:, indices] + sigma * epsilon
    )
    leaked.reshape(shape)[:, indices] = _solve(watermarked - clean, indices).reshape(
        shape
    )[:, indices]
    return filled, leaked
