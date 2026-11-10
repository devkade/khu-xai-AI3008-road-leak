"""Shortcuts for the extension runs of docs/experiment.md 3.4, after the main result. The main condition never uses them.

`WatermarkShortcut` places the same alpha-blended watermark at any position and size; at the main condition's
bottom-right square it equals `types.apply_shortcut` (`tests/test_watermark_parity.py`). `PixelLensShortcut` is a
different kind of shortcut (a class-specific local convolution). Both came from #15 (`feat/shortcuts`).

Nothing outside this package imports it (`tests/test_invariants.py`), so the main-condition Steps and the locked paths
cannot start depending on an extension by accident.
"""

from roadleak.extensions.pixel_lens import PixelLensShortcut
from roadleak.extensions.watermark import WatermarkShortcut

__all__ = ["PixelLensShortcut", "WatermarkShortcut"]
