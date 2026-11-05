"""Watermark insertion: x' = (1 - alpha) x + alpha p on a square area (docs/experiment.md 1, 5)."""

import numpy as np

from roadleak.types import WATERMARK_COLOR


def apply(x: np.ndarray, size: int, alpha: float, color: tuple[int, int, int] = WATERMARK_COLOR, corner: str = "br") -> np.ndarray:
    """Blend a `size`x`size` area of `color` into x (C,H,W) float64 in [0,1]. Returns x' (float64)."""
    if x.dtype != np.float64:
        raise TypeError("float64 required")
    c, h, w = x.shape
    if corner != "br":
        raise ValueError("only the bottom-right corner is defined (docs/experiment.md 5)")
    p = np.asarray(color, dtype=np.float64).reshape(c, 1, 1) / 255.0
    out = x.copy()
    out[:, h - size :, w - size :] = (1 - alpha) * x[:, h - size :, w - size :] + alpha * p
    return out
