"""Watermark insertion, kept for the tests that predate `types.apply_shortcut`.

The formula lives in one place (`types.apply_shortcut`); this module delegates so the training-side and scoring-side
images cannot drift apart (docs/experiment.md 1절).
"""

import numpy as np

from roadleak.types import WATERMARK_COLOR, ShortcutDescriptor, apply_shortcut


def apply(x: np.ndarray, size: int, alpha: float, color: tuple[int, int, int] = WATERMARK_COLOR,
          corner: str = "br") -> np.ndarray:
    """Blend a `size`x`size` area of `color` into x (C,H,W) float64 in [0,1]. Returns x' (float64)."""
    if corner != "br":
        raise ValueError("only the bottom-right corner is defined (docs/experiment.md 5)")
    return apply_shortcut(x, ShortcutDescriptor(size=size, alpha=alpha, color=color))
