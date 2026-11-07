import numpy as np
import pytest

from roadleak import watermark


def test_apply_blends_only_the_watermark_area():
    x = np.full((3, 32, 32), 0.5)
    y = watermark.apply(x, 12, 0.5)
    assert np.array_equal(y[:, :20], x[:, :20]) and np.array_equal(y[:, :, :20], x[:, :, :20])
    assert np.allclose(y[:, -1, -1], [0.75, 0.25, 0.75])  # 0.5*0.5 + 0.5*(1,0,1)
    assert x.max() == 0.5  # input untouched


def test_apply_requires_float64():
    with pytest.raises(TypeError):
        watermark.apply(np.zeros((3, 32, 32), np.float32), 12, 0.5)


def test_watermark_apply_and_types_apply_shortcut_agree():
    """One formula, two entry points: the training-side image and the scoring-side image must not drift."""
    import numpy as np

    from roadleak.types import ShortcutDescriptor, apply_shortcut

    x = np.random.default_rng(0).random((3, 32, 32)) * 0.6 + 0.2
    a = watermark.apply(x, 12, 0.5)
    b = apply_shortcut(x, ShortcutDescriptor(size=12, alpha=0.5))
    assert np.array_equal(a, b)
