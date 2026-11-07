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
