"""A watermark of pieces: one mask for training, image pairs, coverage and the ladder; a single square stays as it was."""

import numpy as np
import pytest
import torch

from roadleak import layouts
from roadleak.attribution.model_free import (
    LADDER,
    coverage,
    ladder_nesting,
    ladder_slots,
    shortcut_area,
    shortcut_border,
    watermark_line_order,
    watermark_order,
)
from roadleak.training import apply_shortcut_batch
from roadleak.types import (
    ErasedRegion,
    ShortcutDescriptor,
    apply_shortcut,
    shortcut_mask,
    watermark_pieces,
)

NAMES = tuple(layouts.LAYOUTS)


def descriptor(name, alpha=0.3):
    return ShortcutDescriptor(12, alpha, pieces=layouts.LAYOUTS[name]())


@pytest.mark.parametrize("name", NAMES)
def test_every_layout_is_144_pixels_and_pieces_do_not_touch_the_mask_twice(name):
    d = descriptor(name)
    assert int(shortcut_mask(d, 32, 32).sum()) == layouts.TOTAL_PIXELS
    assert int(shortcut_area(d).sum()) == layouts.TOTAL_PIXELS


def test_layouts_are_the_ones_of_the_figure():
    assert layouts.corners() == ((0, 0, 6), (0, 26, 6), (26, 0, 6), (26, 26, 6))
    assert [(r, c) for r, c, _ in layouts.grid()][:5] == [(2, 2), (2, 10), (2, 18), (2, 26), (10, 2)]
    dots = layouts.dots()
    assert len(set(dots)) == 144 and all(side == 1 for _, _, side in dots)
    assert dots == layouts.dots()


def test_overlapping_or_outside_pieces_are_refused():
    with pytest.raises(ValueError, match="overlaps"):
        shortcut_mask(ShortcutDescriptor(3, 0.3, pieces=((0, 0, 3), (2, 2, 3))), 32, 32)
    with pytest.raises(ValueError, match="does not fit"):
        shortcut_mask(ShortcutDescriptor(3, 0.3, pieces=((30, 30, 3),)), 32, 32)


def test_a_single_square_keeps_its_record_and_a_layout_adds_pieces():
    assert "pieces" not in ShortcutDescriptor(12, 0.3).as_json()
    assert descriptor("grid").as_json()["pieces"][0] == [2, 2, 3]
    assert watermark_pieces({"color": [1, 2, 3]}) == ()
    assert watermark_pieces({"pieces": [[0, 0, 6], [0, 26, 6]]}) == ((0, 0, 6), (0, 26, 6))


@pytest.mark.parametrize("name", NAMES)
def test_scoring_training_and_coverage_see_the_same_pixels(name):
    d = descriptor(name, alpha=0.5)
    clean = np.random.default_rng(3).random((3, 32, 32))
    shortcut = apply_shortcut(clean, d)
    mask = shortcut_mask(d, 32, 32)
    assert np.array_equal(shortcut[:, ~mask], clean[:, ~mask])
    assert np.allclose(shortcut[:, mask], 0.5 * clean[:, mask] + 0.5 * np.array([1.0, 0.0, 1.0])[:, None])
    batch = apply_shortcut_batch(torch.from_numpy(clean.astype(np.float32))[None], torch.tensor([3]), 3, d)
    torch.testing.assert_close(batch[0], torch.from_numpy(shortcut.astype(np.float32)), rtol=0, atol=1e-6)
    other = apply_shortcut_batch(torch.from_numpy(clean.astype(np.float32))[None], torch.tensor([1]), 3, d)
    assert torch.equal(other[0], torch.from_numpy(clean.astype(np.float32)))
    inside = np.flatnonzero(mask.ravel())
    assert coverage(ErasedRegion(0, 1, inside[:48]), d) == pytest.approx(48 / 144)
    assert coverage(ErasedRegion(0, 1, np.flatnonzero(~mask.ravel())[:50]), d) == 0.0


@pytest.mark.parametrize("name", NAMES)
def test_ladder_nests_and_orders_cover_every_watermark_pixel_once(name):
    d = descriptor(name)
    area = np.flatnonzero(shortcut_area(d))
    assert sorted(watermark_line_order(d)) == list(area)
    for shape in ("wm_rows", "wm_border_first", "wm_interior_first", "wm_lattice"):
        assert sorted(watermark_order(shape, d)) == list(area)
    assert ladder_nesting(d)["not_nested"] == 0
    area_size = int(shortcut_area(d).sum())
    for step, share in zip(LADDER, (1.0, 0.75, 0.5, 0.25, area_size / 1024), strict=True):
        slots = ladder_slots(step, d)
        assert sorted(slots[slots >= 0]) == list(area)
        for n in (10, 51, 102, 143):
            held = slots[:n][slots[:n] >= 0]
            assert held.size >= min(area_size, int(share * n))


def test_border_pixels_touch_the_photo_outside_the_pieces():
    assert shortcut_border(descriptor("grid")).sum() == 16 * 8  # each 3x3 piece keeps only its centre
    assert shortcut_border(descriptor("corners")).sum() == 4 * 11  # only the two sides of a corner piece that face the photo: 6 + 5 pixels


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("block_style", [False, True])
def test_the_layout_prereg_carries_the_pieces_and_keeps_the_rest_of_the_base(name, block_style, tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root / "configs/prereg.yaml").read_text())
    source = root / "configs/prereg.yaml"
    if block_style:
        source = tmp_path / "prereg-v2.yaml"
        source.write_text(yaml.safe_dump(base, sort_keys=True))
    text = subprocess.run([sys.executable, str(root / "scripts/layout_prereg.py"), name, "--base", str(source)],
                          check=True, capture_output=True, text=True).stdout
    config = yaml.safe_load(text)
    assert watermark_pieces(config["watermark"]["value"]) == layouts.LAYOUTS[name]()
    assert config["alpha_candidates"]["value"] == [0.3] and config["n_main_models"]["value"] == 4
    overridden = {"watermark", "alpha_candidates", "n_main_models", "n_pilot_models", "min_main_pass", "train_seeds",
                  "watermark_size_candidates", "ladder_rankings"}
    for key in base.keys() - overridden:
        assert config[key] == base[key]
