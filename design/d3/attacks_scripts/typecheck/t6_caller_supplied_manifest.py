"""T6 (fix 2): hand the loader a dict of your own instead of the committed DatasetManifest. Must not type-check."""

from __future__ import annotations

import numpy as np

from roadleak_d.types import ShortcutDescriptor, load_image_pairs


def go(clean: np.ndarray, shortcut: np.ndarray, d: ShortcutDescriptor):
    return load_image_pairs({0: (1, shortcut)}, {0: "a" * 64}, d)
