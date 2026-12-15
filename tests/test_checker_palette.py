"""Palette checker source tiling, piece transport, provenance and training parity."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from roadleak import layouts
from roadleak.attribution.model_free import coverage
from roadleak.steps.early_run import watermark_descriptor
from roadleak.steps.step4_models import _shortcut
from roadleak.training import apply_shortcut_batch
from roadleak.types import (
    ErasedRegion,
    ShortcutDescriptor,
    apply_shortcut,
    sha_bytes,
    shortcut_mask,
    shortcut_pattern,
    shortcut_pixels,
)

# Owner-approved RGB candidates; exact values intentionally pin the experiment's palette.
PALETTES = {
    2: ((255, 96, 33), (1, 160, 223)),
    4: ((255, 96, 33), (1, 160, 223), (223, 1, 160), (33, 255, 96)),
    9: ((255, 96, 33), (33, 255, 96), (96, 33, 255),
        (224, 160, 0), (0, 224, 160), (160, 0, 224),
        (192, 192, 0), (0, 192, 192), (192, 0, 192)),
}


def descriptor(k, pieces=(), alpha=0.3):
    return ShortcutDescriptor(12, alpha, pieces=pieces, pattern="checker", palette=PALETTES[k])


def expected_source(k):
    palette = np.asarray(PALETTES[k])
    tile = 2 if k in (2, 4) else 3
    return np.asarray([[palette[(r + c) % 2 if k == 2 else (r % tile) * tile + c % tile]
                        for c in range(12)] for r in range(12)]).transpose(2, 0, 1)


@pytest.mark.parametrize("k", PALETTES)
@pytest.mark.parametrize("name", (None, "corners", "nine", "dots", "grid"))
def test_exact_source_chunks_and_color_counts(k, name):
    pieces = () if name is None else layouts.LAYOUTS[name]()
    d = descriptor(k, pieces, alpha=1.0)
    source = expected_source(k)
    np.testing.assert_array_equal(shortcut_pattern(d, 3), source)
    clean = np.zeros((3, 32, 32), dtype=np.float64)
    got = apply_shortcut(clean, d)
    if pieces:
        side = pieces[0][2]
        for i, (row, col, _) in enumerate(pieces):
            sr, sc = divmod(i, 12 // side)
            np.testing.assert_array_equal(got[:, row:row + side, col:col + side],
                                          source[:, sr * side:(sr + 1) * side, sc * side:(sc + 1) * side] / 255.0)
    else:
        np.testing.assert_array_equal(got[:, 20:, 20:], source / 255.0)
    mask = shortcut_mask(d, 32, 32)
    assert mask.sum() == 144
    colors, counts = np.unique(got[:, mask].T, axis=0, return_counts=True)
    assert len(colors) == k
    np.testing.assert_array_equal(counts, np.full(k, 144 // k))
    np.testing.assert_array_equal(got[:, ~mask], clean[:, ~mask])
    assert coverage(ErasedRegion(0, 1, np.flatnonzero(mask)), d) == 1.0
    idx, values = shortcut_pixels(d, 32, 32)
    assert idx.shape == (144,) and values.shape == (3, 144)
    np.testing.assert_array_equal(got.reshape(3, -1)[:, idx], values / 255.0)


@pytest.mark.parametrize("k", PALETTES)
@pytest.mark.parametrize("name", (None, "corners", "nine", "dots"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_training_eval_parity_and_unchanged_pixels(k, name, dtype):
    d = descriptor(k, () if name is None else layouts.LAYOUTS[name]())
    images = torch.rand(3, 3, 32, 32, dtype=dtype, generator=torch.Generator().manual_seed(11))
    labels = torch.tensor([3, 1, 3])
    before = images.clone()
    got = apply_shortcut_batch(images, labels, 3, d)
    support = shortcut_mask(d, 32, 32)
    for i in (0, 2):
        expected = apply_shortcut(images[i].numpy().astype(np.float64), d)
        np.testing.assert_allclose(got[i].numpy(), expected, rtol=0, atol=1e-7 if dtype == torch.float32 else 1e-15)
        np.testing.assert_array_equal(got[i].numpy()[:, ~support], images[i].numpy()[:, ~support])
    assert torch.equal(got[1], images[1])
    assert torch.equal(images, before)


def test_palette_json_hashes_and_fifth_positional_pieces():
    pieces = layouts.nine()
    d = ShortcutDescriptor(12, 0.3, (255, 0, 255), "br", pieces, pattern="checker", palette=PALETTES[4])
    record = d.as_json()
    assert record["palette"] == [list(rgb) for rgb in PALETTES[4]]
    assert record["pieces"] == [list(piece) for piece in pieces]
    assert "color2" not in record and "block" not in record
    changed = replace(d, palette=tuple(reversed(d.palette)))
    digest = lambda item: sha_bytes(json.dumps(item.as_json(), sort_keys=True).encode())
    assert digest(d) != digest(changed)
    assert ShortcutDescriptor(12, 0.3, (255, 0, 255), "br", pieces).pieces == pieces
    old = ShortcutDescriptor(12, 0.3, pattern="checker", color2=(0, 255, 0))
    assert old.as_json() == {"size": 12, "alpha": 0.3, "color": [255, 0, 255], "corner": "br",
                             "pattern": "checker", "color2": [0, 255, 0]}
    clean = np.random.default_rng(7).random((3, 32, 32))
    expected = clean.copy()
    for r in range(12):
        for c in range(12):
            color = np.asarray(old.color2 if (r + c) % 2 else old.color) / 255.0
            expected[:, 20 + r, 20 + c] = (1 - old.alpha) * clean[:, 20 + r, 20 + c] + old.alpha * color
    np.testing.assert_array_equal(apply_shortcut(clean, old), expected)


@pytest.mark.parametrize("changes", [
    {"color2": (0, 255, 0)}, {"pattern": "solid"}, {"size": 8}, {"block": 2},
    {"palette": PALETTES[4][:3]}, {"palette": ((float("nan"), 0, 0), (1, 2, 3))},
    {"pieces": ((0, 0, 4),)}, {"pieces": ((0, 0, 5),) * 4},
])
def test_invalid_palette_combinations_are_refused(changes):
    with pytest.raises(ValueError):
        replace(descriptor(4), **changes)


def test_pixel_lens_and_legacy_checker_pieces_are_refused():
    with pytest.raises(ValueError):
        ShortcutDescriptor(12, 0.3, pieces=layouts.nine(), pattern="pixel_lens", kernel=((1.0,),))
    with pytest.raises(ValueError):
        ShortcutDescriptor(12, 0.3, pieces=layouts.nine(), pattern="checker", color2=(0, 255, 0))


@pytest.mark.parametrize("k", PALETTES)
def test_prereg_constructors_preserve_palette_and_pieces(k):
    settings = {"blend": "alpha", "color": [255, 0, 255], "position": "bottom_right",
                "pattern": "checker", "palette": [list(rgb) for rgb in PALETTES[k]],
                "pieces": [list(piece) for piece in layouts.nine()]}
    expected = descriptor(k, layouts.nine())
    assert watermark_descriptor({"watermark": settings}, 12, 0.3) == expected
    assert _shortcut({"watermark": settings}, 12, 0.3) == expected


def test_nine_coordinates_and_legacy_grid_are_fixed():
    assert layouts.nine() == tuple((r, c, 4) for r in (0, 14, 28) for c in (0, 14, 28))
    assert layouts.grid() == tuple((r, c, 3) for r in (2, 10, 18, 26) for c in (2, 10, 18, 26))
