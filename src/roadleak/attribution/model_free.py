"""Rankings that need no model. Step 2 uses them to ask whether a method that aims at the shortcut can even expose it.

A map is importance per pixel, flat over H*W. `shortcut_first` ranks the shortcut area before every other pixel, in
reading order from the top left of the area. `shortcut_neighbor_first` ranks the ring just outside the area first:
those are the pixels whose NLI neighbours still hold shortcut values, so they expose the leaked part even though the
coverage is zero (docs/experiment.md 3.2, `tests/test_exposure_window.py`).
"""

from __future__ import annotations

import numpy as np

from roadleak.types import ErasedRegion, ShortcutDescriptor, erased_count


def shortcut_area(descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> np.ndarray:
    """Boolean (H*W) mask of the shortcut area, at the bottom-right corner (docs/experiment.md 5)."""
    size = descriptor.size
    if not 0 < size <= min(height, width):
        raise ValueError(f"shortcut size {size} does not fit a {height}x{width} image")
    mask = np.zeros((height, width), dtype=bool)
    mask[height - size :, width - size :] = True
    return mask.ravel()


def shortcut_neighbor_ring(descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> np.ndarray:
    """Pixels outside the area that touch it by 8-connectivity. They are the area's NLI neighbours."""
    area = shortcut_area(descriptor, height, width).reshape(height, width)
    grown = np.zeros_like(area)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            grown |= np.roll(np.roll(area, dr, axis=0), dc, axis=1)
    return (grown & ~area).ravel()


def _ordered_map(first: np.ndarray, height: int = 32, width: int = 32) -> np.ndarray:
    """Importance 0 everywhere except `first`, where it decreases in reading order so the order is deterministic."""
    n_first = int(first.sum())
    if n_first == 0:
        raise ValueError("the ranking has no pixel to rank first")
    values = np.zeros(height * width, dtype=np.float64)
    values[first] = 1.0 + (height * width - np.arange(n_first)) / (height * width)
    return values


def shortcut_first_map(descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> np.ndarray:
    return _ordered_map(shortcut_area(descriptor, height, width), height, width)


def shortcut_neighbor_first_map(descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> np.ndarray:
    return _ordered_map(shortcut_neighbor_ring(descriptor, height, width), height, width)


def coverage(region: ErasedRegion, descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> float:
    """The share of the shortcut area that the erased region covers (GLOSSARY: coverage)."""
    area = shortcut_area(descriptor, height, width)
    covered = np.zeros_like(area)
    covered[region.idx] = True
    return float((covered & area).sum() / area.sum())


def partially_covered_k(ks: tuple[int, ...], descriptor: ShortcutDescriptor, n_pix: int = 1024) -> tuple[int, ...]:
    """The k where a shortcut-first ranking erases part, but not all, of the area: the only k that can leak."""
    area = int(shortcut_area(descriptor).sum())
    return tuple(k for k in ks if 0 < erased_count(k, n_pix) < area)
