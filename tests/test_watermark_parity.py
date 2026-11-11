"""The watermark of #15 (`extensions.WatermarkShortcut`) against the main condition's own watermark.

At the main condition's settings (magenta, bottom-right, 12x12, alpha from the candidates) the two must produce the
same shortcut image and mark the same area, on the scoring side (float64 `types.apply_shortcut`) and on the training
side (float32 `training.apply_shortcut_batch`).
"""

import numpy as np
import pytest
import torch

from roadleak.attribution.model_free import shortcut_area
from roadleak.extensions import WatermarkShortcut
from roadleak.training import apply_shortcut_batch
from roadleak.types import WATERMARK_COLOR, ShortcutDescriptor, apply_shortcut

SETTINGS = [(12, 0.3), (12, 0.5), (8, 0.3), (16, 0.5)]


@pytest.mark.parametrize(("size", "alpha"), SETTINGS)
def test_scoring_side_watermark_is_bitwise_the_extension_watermark(size, alpha):
    clean = np.random.default_rng(size).random((3, 32, 32))
    ours = apply_shortcut(clean, ShortcutDescriptor(size, alpha))
    theirs, mask = WatermarkShortcut(color=WATERMARK_COLOR, alpha=alpha, size=size, position="bottom_right")(
        torch.from_numpy(clean)
    )
    assert np.array_equal(ours, theirs.numpy())
    assert np.array_equal(mask.numpy().reshape(-1), shortcut_area(ShortcutDescriptor(size, alpha)))


@pytest.mark.parametrize(("size", "alpha"), SETTINGS)
def test_training_side_watermark_matches_the_extension_watermark_in_float32(size, alpha):
    images = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(size))
    labels = torch.tensor([3, 1, 3, 0])
    batch = apply_shortcut_batch(images, labels, 3, ShortcutDescriptor(size, alpha))
    shortcut = WatermarkShortcut(color=WATERMARK_COLOR, alpha=alpha, size=size, position="bottom_right")
    for image, label, got in zip(images, labels, batch, strict=True):
        want = shortcut(image)[0] if label == 3 else image
        torch.testing.assert_close(got, want, rtol=0, atol=1e-7)


def test_the_main_watermark_blends_only_its_area_and_needs_float64():
    x = np.full((3, 32, 32), 0.5)
    y = apply_shortcut(x, ShortcutDescriptor(12, 0.5))
    assert np.array_equal(y[:, :20], x[:, :20]) and np.array_equal(y[:, :, :20], x[:, :, :20])
    assert np.allclose(y[:, -1, -1], [0.75, 0.25, 0.75])
    assert x.max() == 0.5
    with pytest.raises(TypeError):
        apply_shortcut(np.zeros((3, 32, 32), np.float32), ShortcutDescriptor(12, 0.5))


@pytest.mark.parametrize(("corner", "position"), [("tl", "top_left"), ("tr", "top_right"),
                                                  ("bl", "bottom_left"), ("br", "bottom_right"), ("center", "center")])
def test_configurable_positions_match_training_evaluation_and_coverage(corner, position):
    d = ShortcutDescriptor(9, 0.4, color=(12, 140, 235), corner=corner)
    clean = np.random.default_rng(10).random((3, 32, 32))
    expected, mask = WatermarkShortcut(size=9, alpha=0.4, color=d.color, position=position)(torch.from_numpy(clean))
    assert np.array_equal(apply_shortcut(clean, d), expected.numpy())
    assert np.array_equal(shortcut_area(d), mask.numpy().ravel())
    trained = apply_shortcut_batch(torch.from_numpy(clean)[None], torch.tensor([3]), 3, d)
    torch.testing.assert_close(trained[0], expected, rtol=0, atol=0)
