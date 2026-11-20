"""Model-free rankings and coverage: the geometry Step 2 needs before any model exists."""

import numpy as np
import pytest

from roadleak.attribution.model_free import (
    coverage,
    partially_covered_k,
    shortcut_area,
    shortcut_first_map,
    shortcut_neighbor_first_map,
    shortcut_neighbor_ring,
    watermark_lattice_first_map,
    watermark_rows_first_map,
)
from roadleak.imputation import leaked_part_size
from roadleak.types import ShortcutDescriptor, erased_count, erased_region

GRID = tuple(range(1, 31)) + (35, 40, 45, 50, 60, 80, 99)
ODD_5_49 = tuple(range(5, 50, 2))


def test_the_area_is_the_bottom_right_square():
    area = shortcut_area(ShortcutDescriptor(size=12, alpha=0.5))
    assert area.sum() == 144
    assert area[32 * 32 - 1] and not area[0]
    assert area.reshape(32, 32)[20:, 20:].all()


def test_the_ring_touches_the_area_and_excludes_it():
    area = shortcut_area(ShortcutDescriptor(size=12, alpha=0.5)).reshape(32, 32)
    ring = shortcut_neighbor_ring(ShortcutDescriptor(size=12, alpha=0.5)).reshape(32, 32)
    assert not (ring & area).any()
    assert ring.sum() == 25  # the L-shaped border of a corner square: 12 rows + 13 columns
    touching = np.zeros_like(area)
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        shifted = np.zeros_like(area)
        rows = slice(max(0, -dr), 32 - max(0, dr))
        cols = slice(max(0, -dc), 32 - max(0, dc))
        target = slice(max(0, dr), 32 - max(0, -dr)), slice(max(0, dc), 32 - max(0, -dc))
        shifted[target] = area[rows, cols]
        touching |= shifted
    assert set(zip(*np.nonzero(ring), strict=True)) <= set(zip(*np.nonzero(touching), strict=True))


@pytest.mark.parametrize(("size", "expected"), [(8, 6), (12, 14), (16, 24)])
def test_partially_covered_points_on_the_experiment_grid(size, expected):
    k = partially_covered_k(GRID, ShortcutDescriptor(size=size, alpha=0.5))
    assert len(k) == expected
    assert all(0 < erased_count(x, 1024) < size * size for x in k)


@pytest.mark.parametrize(("size", "expected"), [(8, 1), (12, 5), (16, 10)])
def test_partially_covered_points_in_the_old_5_to_49_window(size, expected):
    """The numbers docs/experiment.md 3.3 quotes for the earlier summary window (odd k from 5 to 49)."""
    assert len(partially_covered_k(ODD_5_49, ShortcutDescriptor(size=size, alpha=0.5))) == expected


def test_a_shortcut_first_map_erases_the_area_before_anything_else():
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    attr = shortcut_first_map(descriptor)
    area = shortcut_area(descriptor)
    region = erased_region(attr, 10, 0, 0)  # 102 erased pixels, fewer than the 144 area pixels
    assert area[region.idx].all()
    assert coverage(region, descriptor) == pytest.approx(len(region.idx) / 144)
    region = erased_region(attr, 20, 0, 0)  # 204 erased, more than the area
    assert coverage(region, descriptor) == 1.0


def test_coverage_is_the_covered_share_of_the_area():
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    area = shortcut_area(descriptor)
    region = erased_region(np.where(area, 1.0, 0.0), 5, 0, 0)
    assert coverage(region, descriptor) == pytest.approx(51 / 144)


def test_the_neighbour_ring_erases_without_covering_the_area(pairs):
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    ring = shortcut_neighbor_ring(descriptor)
    attr = shortcut_neighbor_first_map(descriptor)
    region = erased_region(attr, 2, 0, 0)  # 20 pixels, fewer than the 25 ring pixels
    assert ring[region.idx].all(), "every erased pixel must be in the ring"
    assert coverage(region, descriptor) == 0.0
    assert leaked_part_size(pairs[0], region.idx, 0.01) > 1e-6


def _erased(attr, k, pair_id=0):
    mask = np.zeros(32 * 32, dtype=bool)
    mask[erased_region(attr, k, 0, pair_id).idx] = True
    return mask.reshape(32, 32)


def test_the_lattice_ranking_erases_three_of_every_2x2_cell_first_and_the_lattice_last():
    """12x12 watermark at rows and columns 20-31: 108 pixels first, then the 880 photo pixels, the 36-pixel lattice last."""
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    attr = watermark_lattice_first_map(descriptor)
    area = shortcut_area(descriptor).reshape(32, 32)
    rows, cols = np.mgrid[0:32, 0:32]
    lattice = area & ((rows - 20) % 2 == 0) & ((cols - 20) % 2 == 0)
    first = area & ~lattice
    assert (first.sum(), (~area).sum(), lattice.sum()) == (108, 880, 36)

    assert (_erased(attr, 10) & ~first).sum() == 0  # 102 erased, all inside the first group
    assert (_erased(attr, 11) & first).sum() == 108 and (_erased(attr, 11) & lattice).sum() == 0  # 112 erased
    kept = ~_erased(attr, 99)  # 11 pixels survive, all of them lattice pixels
    assert kept.sum() == 11 and (kept & ~lattice).sum() == 0
    assert not np.array_equal(_erased(attr, 10, pair_id=0), _erased(attr, 10, pair_id=1)), "ties use the photo's seed"


def test_the_rows_ranking_erases_the_top_half_row_by_row_and_the_bottom_half_last():
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    attr = watermark_rows_first_map(descriptor)
    area = shortcut_area(descriptor).reshape(32, 32)
    top, bottom = area.copy(), area.copy()
    top[26:] = False
    bottom[:26] = False
    assert (top.sum(), (~area).sum(), bottom.sum()) == (72, 880, 72)

    erased = _erased(attr, 7)  # 71 erased: rows 20-24 whole, 11 pixels of row 25
    assert (erased & ~top).sum() == 0
    assert [int(erased[row].sum()) for row in range(20, 26)] == [12, 12, 12, 12, 12, 11]
    assert (_erased(attr, 8) & top).sum() == 72  # 81 erased: the whole top half, then 9 photo pixels
    kept = ~_erased(attr, 99)
    assert kept.sum() == 11 and (kept & ~bottom).sum() == 0
