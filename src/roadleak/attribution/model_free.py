"""Rankings that need no model. Step 2 uses them to ask whether a method that aims at the shortcut can even expose it.

A map is importance per pixel, flat over H*W. `shortcut_first` ranks the shortcut area before every other pixel, in
reading order from the top left of the area. `shortcut_neighbor_first` ranks the ring just outside the area first:
those are the pixels whose NLI neighbours still hold shortcut values, so they expose the leaked part even though the
coverage is zero (docs/experiment.md 3.2, `tests/test_exposure_window.py`).

The watermark shapes (#69, GLOSSARY: watermark shape) rank every watermark pixel above every other pixel, so at a k
that erases at most the watermark's pixel count they erase inside the watermark only, the same count for every shape.
Only the order inside the watermark differs. Four shapes are fixed geometry, one is random inside the watermark, and
`wm_<method>` keeps a method's own order of the watermark pixels; that one takes the method's maps as input but never
calls a model.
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


WATERMARK_SHAPE_DESIGNS = ("wm_lattice", "wm_rows", "wm_border_first", "wm_interior_first")
WATERMARK_SHAPE_RANDOM = "wm_random"
WATERMARK_SHAPE_PREFIX = "wm_"


def shortcut_border(descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> np.ndarray:
    """Boolean (H*W) mask of the watermark pixels that touch a non-watermark pixel of the image (4-neighbours).

    For the 12x12 bottom-right watermark that is its top row and left column, 23 pixels. Pixels past the image edge
    are not neighbours, as in the NLI.
    """
    area = shortcut_area(descriptor, height, width).reshape(height, width)
    outside = ~area
    touches = np.zeros_like(area)
    touches[1:, :] |= outside[:-1, :]
    touches[:-1, :] |= outside[1:, :]
    touches[:, 1:] |= outside[:, :-1]
    touches[:, :-1] |= outside[:, 1:]
    return (area & touches).ravel()


def shape_method(name: str) -> str | None:
    """The attribution method whose watermark order `name` keeps, or None for a geometric or random shape."""
    if name in WATERMARK_SHAPE_DESIGNS or name == WATERMARK_SHAPE_RANDOM:
        return None
    if not name.startswith(WATERMARK_SHAPE_PREFIX) or name == WATERMARK_SHAPE_PREFIX:
        raise ValueError(f"{name!r} is not a watermark shape")
    return name[len(WATERMARK_SHAPE_PREFIX):]


def watermark_order(name: str, descriptor: ShortcutDescriptor, height: int = 32, width: int = 32) -> np.ndarray:
    """Flat pixel indices of the watermark in the erase order of the geometric shape `name`.

    `wm_rows` is reading order from the top left (the order `shortcut_first` uses). `wm_border_first` takes the border
    pixels in reading order, then the rest in reading order; `wm_interior_first` the other way round. `wm_lattice`
    splits the watermark into 2x2 blocks and erases one position of every block before the next: the bottom-right
    position, then the top-right, then the bottom-left, each in reading order of the blocks, and the top-left
    position, which forms the lattice that stays longest, last. So its first quarter erases isolated pixels whose
    8 neighbours are all still watermark.
    """
    area = shortcut_area(descriptor, height, width)
    cells = np.flatnonzero(area)  # reading order
    if name == "wm_rows":
        return cells
    if name in ("wm_border_first", "wm_interior_first"):
        border = shortcut_border(descriptor, height, width)[cells]
        first, last = (cells[border], cells[~border]) if name == "wm_border_first" else (cells[~border], cells[border])
        return np.concatenate([first, last])
    if name == "wm_lattice":
        rows, cols = shortcut_slices(descriptor, height, width)
        local_r = cells // width - rows.start
        local_c = cells % width - cols.start
        phase = {(1, 1): 0, (0, 1): 1, (1, 0): 2, (0, 0): 3}
        rank = np.array([phase[(r % 2, c % 2)] for r, c in zip(local_r, local_c, strict=True)])
        return cells[np.argsort(rank, kind="stable")]
    raise ValueError(f"{name!r} is not a geometric watermark shape: use one of {WATERMARK_SHAPE_DESIGNS}")


def _map_from_order(order: np.ndarray, n_pix: int) -> np.ndarray:
    """Importance that `erased_region` turns back into `order`: distinct values above 1 in decreasing order, 0 elsewhere."""
    values = np.zeros(n_pix, dtype=np.float64)
    values[order] = 1.0 + (n_pix - np.arange(order.size)) / n_pix
    return values


def watermark_shape_maps(
    name: str,
    descriptor: ShortcutDescriptor,
    pair_ids: np.ndarray,
    tie_seed: int,
    method_maps: np.ndarray | None = None,
    height: int = 32,
    width: int = 32,
) -> np.ndarray:
    """(N, H*W) maps of the watermark shape `name`, one row per image pair.

    Every watermark pixel is above 1 and every other pixel is 0, so `erased_region` takes watermark pixels first.
    `wm_random` gives every watermark pixel the same value, so `erased_region`'s per-pair tie draw orders them: a
    uniformly random order inside the watermark. `wm_<method>` orders the watermark pixels as `erased_region` orders
    them on the method's own map (descending value, ties by the same per-pair draw), so its erased pixels are the
    method's watermark pixels in the method's order.
    """
    n_pix = height * width
    pair_ids = np.asarray(pair_ids)
    area = shortcut_area(descriptor, height, width)
    method = shape_method(name)
    if method is None:
        if method_maps is not None:
            raise ValueError(f"{name} is not built from a method's maps")
        if name == WATERMARK_SHAPE_RANDOM:
            row = area.astype(np.float64)
        else:
            row = _map_from_order(watermark_order(name, descriptor, height, width), n_pix)
        return np.broadcast_to(row, (pair_ids.size, n_pix))
    if method_maps is None or method_maps.shape != (pair_ids.size, n_pix):
        raise ValueError(f"{name} needs the {method} maps, one row of {n_pix} values per image pair")
    cells = np.flatnonzero(area)
    out = np.empty((pair_ids.size, n_pix), dtype=np.float64)
    for row, (attr, pair_id) in enumerate(zip(np.asarray(method_maps, dtype=np.float64), pair_ids, strict=True)):
        tie = np.random.default_rng([tie_seed, int(pair_id)]).random(n_pix)  # the draw `erased_region` uses
        out[row] = _map_from_order(cells[np.lexsort((tie[cells], -attr[cells]))], n_pix)
    return out


def watermark_inside_ks(ks: tuple[int, ...], descriptor: ShortcutDescriptor, n_pix: int = 1024) -> tuple[int, ...]:
    """The k whose erased pixel count fits inside the watermark: the k a watermark shape is scored at."""
    area = int(shortcut_area(descriptor).sum())
    return tuple(k for k in ks if 0 < erased_count(k, n_pix) <= area)
