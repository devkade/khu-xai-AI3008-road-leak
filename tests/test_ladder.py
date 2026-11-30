"""The T3 ladder: erased watermark pixels nest at every k, and the maps erase exactly the designed order."""

import numpy as np
import pytest

from roadleak.attribution.model_free import (
    LADDER,
    ladder_maps,
    ladder_nesting,
    ladder_slots,
    shortcut_area,
    shortcut_border,
    watermark_line_order,
)
from roadleak.steps.step5_run import Step5Error, registered_ladder
from roadleak.types import ShortcutDescriptor, erased_count, erased_region

DESCRIPTOR = ShortcutDescriptor(12, 0.3)


@pytest.mark.parametrize("corner", ["br", "tl", "center"])
def test_upper_steps_contain_lower_steps_at_every_count(corner):
    assert ladder_nesting(ShortcutDescriptor(12, 0.3, corner=corner))["not_nested"] == 0


def test_rates_and_shared_base():
    area = shortcut_area(DESCRIPTOR)
    base = watermark_line_order(DESCRIPTOR)
    for name, share in zip(LADDER, (1.0, 0.75, 0.5, 0.25, area.sum() / area.size), strict=True):
        slots = ladder_slots(name, DESCRIPTOR)
        assert sorted(slots[slots >= 0]) == sorted(np.flatnonzero(area))
        for n in (10, 51, 102, 143):
            held = slots[:n][slots[:n] >= 0]
            assert held.size >= min(area.sum(), int(share * n))
            # every step holds the bottom step's pixels, which come from the lines touching the image
            assert set(base[: area.sum() * n // area.size]) <= set(held)


def test_line_order_starts_at_the_image_facing_border():
    base = watermark_line_order(DESCRIPTOR)
    border = shortcut_border(DESCRIPTOR)
    assert border[base[: border.sum()]].all()


def test_maps_erase_the_slot_order_with_one_non_watermark_order_per_photo():
    pair_ids = np.array([3, 41])
    area = shortcut_area(DESCRIPTOR)
    maps = {name: ladder_maps(name, DESCRIPTOR, pair_ids, 0) for name in LADDER}
    for row, pair_id in enumerate(pair_ids):
        others = {}
        for name in LADDER:
            slots = ladder_slots(name, DESCRIPTOR)
            for k in (1, 5, 14, 20, 50, 90):
                idx = erased_region(maps[name][row], k, 0, int(pair_id)).idx
                n = erased_count(k, area.size)
                assert idx.size == n
                assert (area[idx] == (slots[:n] >= 0)).all()
                assert set(slots[:n][slots[:n] >= 0]) == set(idx[area[idx]])
            others[name] = [p for p in np.argsort(-maps[name][row], kind="stable") if not area[p]]
        assert all(order == others[LADDER[0]] for order in others.values())


def test_registered_ladder_is_all_or_nothing():
    assert registered_ladder({"ladder_rankings": []}) == ()
    assert registered_ladder({"ladder_rankings": list(LADDER)}) == LADDER
    with pytest.raises(Step5Error):
        registered_ladder({"ladder_rankings": ["ladder_100", "ladder_50"]})
