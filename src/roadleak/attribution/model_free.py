"""Rankings that need no model. Step 2 uses them to ask whether a method that aims at the shortcut can even expose it,
and Step 5 scores them as control rankings (`steps.step5_run.CONTROL_RANKINGS`).

A map is importance per pixel, flat over H*W. `shortcut_first` ranks the shortcut area before every other pixel, in
reading order from the top left of the area. `shortcut_neighbor_first` ranks the ring just outside the area first:
those are the pixels whose NLI neighbours still hold shortcut values, so they expose the leaked part even though the
coverage is zero (docs/experiment.md 3.2, `tests/test_exposure_window.py`).
"""

from __future__ import annotations

import numpy as np

from roadleak.types import (
    ErasedRegion,
    ShortcutDescriptor,
    erased_count,
    shortcut_slices,
)


def shortcut_area(descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> np.ndarray:
    """Boolean (H*W) mask of the shortcut area, at the configured position (docs/experiment.md 5)."""
    mask = np.zeros((height, width), dtype=bool)
    mask[shortcut_slices(descriptor, height, width)] = True
    return mask.ravel()


def shortcut_neighbor_ring(descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> np.ndarray:
    """Pixels outside the area that touch it by 8-connectivity. They are the area's NLI neighbours.

    The shift is done with slices, not `np.roll`: rolling wraps the far edge onto the first row and column, which
    would put pixels that never touch the area into the ring (and into every exposure number that uses it).
    """
    area = shortcut_area(descriptor, height, width).reshape(height, width)
    grown = area.copy()
    grown[1:, :] |= area[:-1, :]
    grown[:-1, :] |= area[1:, :]
    grown[:, 1:] |= area[:, :-1]
    grown[:, :-1] |= area[:, 1:]
    for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        shifted = np.zeros_like(area)
        src_r = slice(max(0, -dr), height - max(0, dr))
        dst_r = slice(max(0, dr), height - max(0, -dr))
        src_c = slice(max(0, -dc), width - max(0, dc))
        dst_c = slice(max(0, dc), width - max(0, -dc))
        shifted[dst_r, dst_c] = area[src_r, src_c]
        grown |= shifted
    return (grown & ~area).ravel()


def _ordered_map(first: np.ndarray, height: int = 32, width: int = 32) -> np.ndarray:
    """Importance 0 everywhere except `first`, where it decreases in reading order so the order is deterministic.

    Every pixel outside `first` keeps 0, so those are ties and `erased_region` breaks them with its per-pair seed.
    The ranking fixes which pixels come first, not the order of everything after them.
    """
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


def _watermark_grid(descriptor: ShortcutDescriptor, height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The watermark area as an (H, W) mask, and each pixel's row and column counted from the area's top-left pixel."""
    rows, cols = shortcut_slices(descriptor, height, width)
    area = shortcut_area(descriptor, height, width).reshape(height, width)
    rr, cc = np.mgrid[0:height, 0:width]
    return area, rr - rows.start, cc - cols.start


def watermark_lattice_first_map(descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> np.ndarray:
    """Positive control (docs/experiment.md 4절): in every 2x2 cell of the watermark, erase three pixels first.

    The top-left pixel of each cell (even row, even column from the area's origin) is kept as a lattice and ranked
    last; the photo pixels sit in between. Each group is one tie, so `erased_region`'s per-photo seed orders it.
    """
    area, row, col = _watermark_grid(descriptor, height, width)
    lattice = area & (row % 2 == 0) & (col % 2 == 0)
    return np.where(area & ~lattice, 2.0, np.where(lattice, 0.0, 1.0)).ravel()


def watermark_rows_first_map(descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> np.ndarray:
    """Positive control (docs/experiment.md 4절): erase the top half of the watermark's rows first, row by row.

    The top `size // 2` rows come first, the topmost row before the next, pixels within a row tied. The photo pixels
    follow as one tie and the bottom half of the watermark is ranked last.
    """
    area, row, _ = _watermark_grid(descriptor, height, width)
    half = descriptor.size // 2
    top = area & (row < half)
    return np.where(top, 2.0 + half - row, np.where(area, 0.0, 1.0)).astype(np.float64).ravel()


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
