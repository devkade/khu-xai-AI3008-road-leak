"""Extension-run conditions (docs/experiment.md 3.4): checker and Pixel Lens shortcuts, and the placebo kinds.

The scoring side (float64 `types.apply_shortcut`) and the training side (float32 `training.apply_shortcut_batch`)
must make the same shortcut image; the Pixel Lens port must equal #15's `extensions.PixelLensShortcut`; the
placebo kinds must be the patches docs/extension-runs.md 2 names, and `orth` (green-based) must be orthogonal to
the real leaked part, also where gray's leaked part equals the real one (docs/extension-runs.md 8).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from roadleak.extensions import PixelLensShortcut
from roadleak.scoring.collect import ActualLabels
from roadleak.training import apply_shortcut_batch
from roadleak.types import (
    ErasedRegion,
    ShortcutDescriptor,
    apply_shortcut,
    load_image_pairs,
    shortcut_canvas,
    shortcut_mask,
    shortcut_pattern,
    shortcut_slices,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_step7  # noqa: F401  (the one module allowed to import step7; it loads the imputations module)

_step7 = sys.modules["roadleak.steps.step7.imputations"]
LUMA, PLACEBO_KINDS, PlaceboRuleError = _step7.LUMA, _step7.PLACEBO_KINDS, _step7.PlaceboRuleError
_leak, placebo_image, placebo_kinds = _step7._leak, _step7.placebo_image, _step7.placebo_kinds
PlaceboImputation, orth_color = _step7.PlaceboImputation, _step7.orth_color

CAT_KERNEL = tuple(tuple(float(v) for v in row) for row in PixelLensShortcut(num_classes=10, seed=0).kernel_for(3))
CHECKER = ShortcutDescriptor(12, 0.5, pattern="checker", color2=(0, 255, 0))
LENS = ShortcutDescriptor(12, 0.5, pattern="pixel_lens", kernel=CAT_KERNEL)


def test_solid_descriptor_json_is_unchanged():
    assert ShortcutDescriptor(12, 0.5).as_json() == {"size": 12, "alpha": 0.5, "color": [255, 0, 255], "corner": "br"}


def test_descriptor_rejects_mismatched_pattern_fields():
    with pytest.raises(ValueError):
        ShortcutDescriptor(12, 0.5, pattern="checker")
    with pytest.raises(ValueError):
        ShortcutDescriptor(12, 0.5, color2=(0, 255, 0))
    with pytest.raises(ValueError):
        ShortcutDescriptor(12, 0.5, pattern="pixel_lens")
    with pytest.raises(ValueError):
        ShortcutDescriptor(12, 0.5, pattern="pixel_lens", kernel=((1.0, 0.0), (0.0, 0.0)))


def test_checker_alternates_the_two_colours_pixel_by_pixel():
    clean = np.random.default_rng(0).random((3, 32, 32))
    out = apply_shortcut(clean, CHECKER)
    rows, cols = shortcut_slices(CHECKER, 32, 32)
    for i in range(12):
        for j in range(12):
            colour = np.array((255, 0, 255) if (i + j) % 2 == 0 else (0, 255, 0)) / 255.0
            want = 0.5 * clean[:, rows.start + i, cols.start + j] + 0.5 * colour
            np.testing.assert_allclose(out[:, rows.start + i, cols.start + j], want, rtol=0, atol=1e-15)
    outside = np.ones((32, 32), bool)
    outside[rows, cols] = False
    assert np.array_equal(out[:, outside], clean[:, outside])


def test_pixel_lens_port_equals_the_extension_on_the_patch():
    clean = np.random.default_rng(1).random((3, 32, 32))
    full = ShortcutDescriptor(12, 1.0, pattern="pixel_lens", kernel=CAT_KERNEL)
    ours = apply_shortcut(clean, full)
    lens = PixelLensShortcut(num_classes=10, seed=0, patch_size=12, position="bottom_right")
    theirs, _ = lens(torch.from_numpy(clean), 3)
    np.testing.assert_allclose(ours, theirs.numpy(), rtol=0, atol=1e-6)  # the extension keeps float32 kernels


@pytest.mark.parametrize("descriptor", [CHECKER, LENS], ids=["checker", "pixel_lens"])
def test_training_side_matches_scoring_side(descriptor):
    images = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    labels = torch.tensor([3, 1, 3, 0])
    batch = apply_shortcut_batch(images, labels, 3, descriptor)
    for image, label, got in zip(images, labels, batch, strict=True):
        want = apply_shortcut(image.double().numpy(), descriptor) if label == 3 else image.double().numpy()
        np.testing.assert_allclose(got.numpy(), want, rtol=0, atol=1e-6)


def _pairs(run_repo, descriptor):
    from roadleak.provenance.run import Run

    repo, records = run_repo
    return list(load_image_pairs(records, Run(repo, "run-001").dataset_manifest(), descriptor))


def test_placebo_patches(run_repo):
    pair = _pairs(run_repo, ShortcutDescriptor(12, 0.5))[0]
    rows, cols = shortcut_slices(pair.descriptor, 32, 32)
    x = pair.clean[:, rows, cols]
    gray = sum(w * c for w, c in zip(LUMA, (1.0, 0.0, 1.0), strict=True))
    np.testing.assert_allclose(placebo_image(pair, "gray")[:, rows, cols], 0.5 * x + 0.5 * gray, atol=1e-15)
    green = np.array([0.0, 1.0, 0.0]).reshape(3, 1, 1)
    np.testing.assert_allclose(placebo_image(pair, "green")[:, rows, cols], 0.5 * x + 0.5 * green, atol=1e-15)
    mean = pair.clean.reshape(3, -1).mean(axis=1).reshape(3, 1, 1)
    np.testing.assert_allclose(placebo_image(pair, "mean")[:, rows, cols], 0.5 * x + 0.5 * mean, atol=1e-15)
    with pytest.raises(PlaceboRuleError):
        placebo_image(pair, "blue")


def test_green_placebo_is_the_old_green_watermark(run_repo):
    pair = _pairs(run_repo, ShortcutDescriptor(12, 0.5))[0]
    old = apply_shortcut(pair.clean, ShortcutDescriptor(12, 0.5, (0, 255, 0)))
    assert np.array_equal(placebo_image(pair, "green"), old)


@pytest.mark.parametrize("descriptor", [ShortcutDescriptor(12, 0.5), CHECKER, LENS], ids=["solid", "checker", "lens"])
def test_gray_placebo_has_no_colour_and_differs_from_the_shortcut(run_repo, descriptor):
    pair = _pairs(run_repo, descriptor)[0]
    rows, cols = shortcut_slices(descriptor, 32, 32)
    patch = placebo_image(pair, "gray")[:, rows, cols] - 0.5 * pair.clean[:, rows, cols]
    assert np.allclose(patch[0], patch[1]) and np.allclose(patch[1], patch[2])
    assert not np.allclose(placebo_image(pair, "gray"), pair.shortcut)


def _region(idx):
    region = ErasedRegion.__new__(ErasedRegion)
    object.__setattr__(region, "idx", np.asarray(idx))
    return region


def _orth(pair, region):
    """PlaceboImputation('orth').apply without a delta-lock: z_cf = 0, so the result is r times the orth leak."""
    orth = PlaceboImputation.__new__(PlaceboImputation)
    orth.kind, orth._tally = "orth", None
    return orth.apply(pair, region, np.zeros_like(pair.clean))


def _border_region(descriptor, h=32, w=32):
    """Isolated pixels just left of the shortcut square, away from its corners: NLI fills each from three pixels of
    the square's left column (one side neighbour, two diagonal ones)."""
    rows, cols = shortcut_slices(descriptor, h, w)
    return _region([r * w + cols.start - 1 for r in range(rows.start + 2, rows.stop - 1, 3)])


def test_orth_placebo_is_green_based_and_orthogonal(run_repo):
    pair = _pairs(run_repo, ShortcutDescriptor(12, 0.5))[0]
    rows, cols = shortcut_slices(pair.descriptor, 32, 32)
    assert np.array_equal(placebo_image(pair, "orth"), placebo_image(pair, "green"))  # magenta: orth starts from green
    area = np.zeros((32, 32), bool)
    area[rows, cols] = True
    region = _region(np.flatnonzero(area)[::3])  # erase part of the square so the kept part can leak in
    real = _leak(pair, region, pair.shortcut - pair.clean)
    fake = _orth(pair, region)
    assert abs(np.vdot(fake, real)) < 1e-12 * np.linalg.norm(real) * np.linalg.norm(fake)
    np.testing.assert_allclose(np.linalg.norm(fake), np.linalg.norm(real), rtol=1e-12)  # size-matched


def test_checker_border_leak_is_the_gray_leak_and_orth_survives(run_repo):
    """docs/extension-runs.md 8: next to a magenta/green checker, NLI averages (M + G) / 6, which is gray."""
    pair = _pairs(run_repo, CHECKER)[0]
    region = _border_region(CHECKER)
    real = _leak(pair, region, pair.shortcut - pair.clean)
    gray = _leak(pair, region, placebo_image(pair, "gray") - pair.clean)
    np.testing.assert_allclose(gray, real, rtol=0, atol=1e-15)
    fake = _orth(pair, region)
    assert np.linalg.norm(fake) > 0.5 * np.linalg.norm(real)


def test_orth_colour_avoids_the_shortcut_colours():
    assert orth_color(ShortcutDescriptor(12, 0.5)) == (0, 255, 0)
    assert orth_color(LENS) == (0, 255, 0)
    assert orth_color(CHECKER) == (0, 0, 255)


def test_checker_leak_from_green_cells_is_the_green_leak_and_orth_survives(run_repo):
    """docs/extension-runs.md 8: where only the checker's green cells stay, the real leaked part is green's."""
    pair = _pairs(run_repo, CHECKER)[0]
    rows, cols = shortcut_slices(CHECKER, 32, 32)
    keep = (rows.start + 5) * 32 + cols.start + 6  # (i + j) odd: a green cell
    square = [r * 32 + c for r in range(rows.start, rows.stop) for c in range(cols.start, cols.stop)]
    region = _region([i for i in square if i != keep])
    real = _leak(pair, region, pair.shortcut - pair.clean)
    green = _leak(pair, region, placebo_image(pair, "green") - pair.clean)
    np.testing.assert_allclose(green, real, rtol=0, atol=1e-15)
    assert np.linalg.norm(_orth(pair, region)) > 0.5 * np.linalg.norm(real)


def test_orth_refuses_a_leak_parallel_to_the_real_one(run_repo, monkeypatch):
    pair = _pairs(run_repo, ShortcutDescriptor(12, 0.5))[0]
    monkeypatch.setattr(_step7, "placebo_image", lambda p, kind: p.clean + 2.0 * (p.shortcut - p.clean))
    with pytest.raises(PlaceboRuleError, match="parallel"):
        _orth(pair, _border_region(pair.descriptor))


def test_placebo_kinds_rule():
    assert placebo_kinds({"measure": "l2_total_on_erased"}) == ("green",)
    assert placebo_kinds({"kinds": ["gray", "green", "mean", "orth"]}) == ("gray", "green", "mean", "orth")
    assert set(PLACEBO_KINDS) == {"green", "gray", "mean", "orth"}
    for bad in ([], ["gray", "gray"], ["blue"]):
        with pytest.raises(PlaceboRuleError):
            placebo_kinds({"kinds": bad})


def test_actual_labels_list_auxiliary_controls():
    labels = ActualLabels({0.5: "actual-s0.5", 1.0: "actual-s1"}, "c0", {"gray": "c0", "green": "c1", "mean": "c2"})
    assert labels.auxiliary_controls() == ("c1", "c2")
    assert labels.all_labels() == ("actual-s0.5", "actual-s1", "c0", "c1", "c2")
    assert ActualLabels({1.0: "actual-s1"}, "c0").all_labels() == ("actual-s1", "c0")


CHECKER2 = ShortcutDescriptor(12, 0.5, pattern="checker", color2=(0, 255, 0), block=2)


def test_checker_block_cells_and_json():
    """docs/generalization-prereg.md 9절: block b alternates the colours in b x b cells; block 1 keeps the old JSON."""
    clean = np.random.default_rng(3).random((3, 32, 32))
    out = apply_shortcut(clean, CHECKER2)
    rows, cols = shortcut_slices(CHECKER2, 32, 32)
    for i in range(12):
        for j in range(12):
            colour = np.array((255, 0, 255) if (i // 2 + j // 2) % 2 == 0 else (0, 255, 0)) / 255.0
            want = 0.5 * clean[:, rows.start + i, cols.start + j] + 0.5 * colour
            np.testing.assert_allclose(out[:, rows.start + i, cols.start + j], want, rtol=0, atol=1e-15)
    assert "block" not in CHECKER.as_json()
    assert CHECKER2.as_json()["block"] == 2
    with pytest.raises(ValueError):
        ShortcutDescriptor(12, 0.5, block=2)
    with pytest.raises(ValueError):
        ShortcutDescriptor(12, 0.5, pattern="checker", color2=(0, 255, 0), block=13)


def test_checker_block_training_side_matches_scoring_side():
    images = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(4))
    labels = torch.tensor([3, 3, 1, 3])
    batch = apply_shortcut_batch(images, labels, 3, CHECKER2)
    for image, label, got in zip(images, labels, batch, strict=True):
        want = apply_shortcut(image.double().numpy(), CHECKER2) if label == 3 else image.double().numpy()
        np.testing.assert_allclose(got.numpy(), want, rtol=0, atol=1e-6)


# Split watermarks (docs/generalization-prereg.md 10절): the solid square's 144 pixels in tiles, colour and alpha kept.
GAP2 = ShortcutDescriptor(12, 0.5, corner="tiles", tiles=((18, 18, 6), (18, 26, 6), (26, 18, 6), (26, 26, 6)))
PX1 = ShortcutDescriptor(12, 0.5, corner="tiles", tiles=tuple((r, c, 1) for r in range(8, 32, 2) for c in range(8, 32, 2)))


@pytest.mark.parametrize("descriptor", [GAP2, PX1], ids=["gap2", "px1"])
def test_tiles_blend_the_solid_colour_on_their_pixels_only(descriptor):
    clean = np.random.default_rng(5).random((3, 32, 32))
    mask = shortcut_mask(descriptor, 32, 32)
    assert mask.sum() == 144
    out = apply_shortcut(clean, descriptor)
    np.testing.assert_array_equal(out[:, ~mask], clean[:, ~mask])
    want = 0.5 * clean[:, mask] + 0.5 * np.array([1.0, 0.0, 1.0])[:, None]
    np.testing.assert_allclose(out[:, mask], want, rtol=0, atol=1e-15)


@pytest.mark.parametrize("descriptor", [GAP2, PX1], ids=["gap2", "px1"])
def test_tiles_training_side_matches_scoring_side(descriptor):
    images = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(6))
    labels = torch.tensor([3, 1, 3, 0])
    batch = apply_shortcut_batch(images, labels, 3, descriptor)
    for image, label, got in zip(images, labels, batch, strict=True):
        want = apply_shortcut(image.double().numpy(), descriptor) if label == 3 else image.double().numpy()
        np.testing.assert_allclose(got.numpy(), want, rtol=0, atol=1e-6)


def test_square_mask_and_canvas_match_the_slices():
    for d in (ShortcutDescriptor(12, 0.5), CHECKER, ShortcutDescriptor(12, 0.3, corner="center")):
        rows, cols = shortcut_slices(d, 32, 32)
        mask = np.zeros((32, 32), bool)
        mask[rows, cols] = True
        np.testing.assert_array_equal(shortcut_mask(d, 32, 32), mask)
        np.testing.assert_array_equal(shortcut_canvas(d, 3, 32, 32)[:, rows, cols], shortcut_pattern(d, 3))


def test_tiled_descriptor_rules():
    assert GAP2.as_json()["tiles"] == [[18, 18, 6], [18, 26, 6], [26, 18, 6], [26, 26, 6]]
    with pytest.raises(ValueError):  # tiles need corner "tiles", and the reverse
        ShortcutDescriptor(12, 0.5, tiles=GAP2.tiles)
    with pytest.raises(ValueError):
        ShortcutDescriptor(12, 0.5, corner="tiles")
    with pytest.raises(ValueError):  # area must be the solid square's
        ShortcutDescriptor(12, 0.5, corner="tiles", tiles=((0, 0, 6),))
    with pytest.raises(ValueError):  # solid only
        ShortcutDescriptor(12, 0.5, corner="tiles", tiles=GAP2.tiles, pattern="checker", color2=(0, 255, 0))
    with pytest.raises(ValueError):  # no slices
        shortcut_slices(GAP2, 32, 32)
    overlap = ShortcutDescriptor(12, 0.5, corner="tiles", tiles=((0, 0, 6), (3, 3, 6), (20, 0, 6), (20, 20, 6)))
    with pytest.raises(ValueError):
        shortcut_mask(overlap, 32, 32)


def test_tiled_placebo_patches_cover_the_tiles(run_repo):
    pair = _pairs(run_repo, GAP2)[0]
    mask = shortcut_mask(GAP2, 32, 32)
    for kind in PLACEBO_KINDS:
        out = placebo_image(pair, kind)
        np.testing.assert_array_equal(out[:, ~mask], pair.clean[:, ~mask])
        assert not np.allclose(out[:, mask], pair.clean[:, mask])


def test_tiles_from_prereg():
    from roadleak.steps.step4_models import _shortcut

    v1 = {"watermark": {"color": [255, 0, 255], "position": "tiles", "blend": "alpha",
                        "tiles": [[18, 18, 6], [18, 26, 6], [26, 18, 6], [26, 26, 6]]}}
    assert _shortcut(v1, 12, 0.5) == GAP2
