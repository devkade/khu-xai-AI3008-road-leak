import numpy as np
import pytest

from roadleak.imputation import (
    CounterfactualImputation,
    ImagePair,
    draw_stored_noise,
    erased_count,
    erased_indices,
    identity_gap,
    leaked_part_size,
)
from roadleak.imputation._nli import solve


def test_erased_count_floors_like_quantus():
    assert erased_count(37) == 378
    assert erased_count(1) == 10
    assert erased_count(99) == 1013


def test_erased_indices_are_nested_across_k_and_tie_stable(pairs):
    attr = np.zeros(1024)  # all ties
    a = erased_indices(attr, 10, 0, 7)
    b = erased_indices(attr, 20, 0, 7)
    assert np.array_equal(a, b[: len(a)])
    assert np.array_equal(a, erased_indices(attr, 10, 0, 7))
    assert not np.array_equal(a, erased_indices(attr, 10, 0, 8))  # tie seed depends on the pair


def test_erased_indices_follow_attribution_order():
    attr = np.arange(1024, dtype=float)
    assert list(erased_indices(attr, 1, 0, 0)) == list(range(1023, 1013, -1))


def test_stored_noise_is_deterministic_and_float64():
    e = draw_stored_noise(1, 5, 10, 3, 50)
    assert e.dtype == np.float64 and e.shape == (3, 50)
    assert np.array_equal(e, draw_stored_noise(1, 5, 10, 3, 50))
    assert not np.array_equal(e, draw_stored_noise(2, 5, 10, 3, 50))


def test_solve_rejects_float32_and_keeps_global_rng(pairs):
    with pytest.raises(TypeError):
        solve(pairs[0].clean.astype(np.float32), np.arange(10))
    before = np.random.get_state()[1].copy()
    solve(pairs[0].clean, np.arange(10))
    assert np.array_equal(before, np.random.get_state()[1])


def test_counterfactual_imputation_keeps_the_kept_region(pairs):
    p = pairs[0]
    idx = erased_indices(np.zeros(1024), 30, 0, p.id)
    noise = draw_stored_noise(1, p.id, 30, 3, len(idx))
    z = CounterfactualImputation(0.01)(p, idx, noise)
    keep = np.ones(1024, bool)
    keep[idx] = False
    assert z.dtype == np.float64
    assert np.array_equal(z.reshape(3, -1)[:, keep], p.shortcut.reshape(3, -1)[:, keep])
    expect = solve(p.clean, idx).reshape(3, -1)[:, idx] + 0.01 * noise
    assert np.array_equal(z.reshape(3, -1)[:, idx], expect)


def test_identity_gap_float64_is_tiny(pairs):
    idx = erased_indices(np.zeros(1024), 40, 0, 0)
    assert identity_gap(pairs[0], idx) < 1e-9


def test_leaked_part_is_zero_when_the_image_has_no_shortcut():
    x = np.random.default_rng(0).random((3, 32, 32))
    p = ImagePair(0, 3, x, x.copy())
    idx = np.arange(200)
    assert leaked_part_size(p, idx) == 0.0
    assert identity_gap(p, idx) == 0.0


def test_image_pair_requires_float64():
    with pytest.raises(TypeError):
        ImagePair(0, 0, np.zeros((3, 4, 4), np.float32), np.zeros((3, 4, 4)))
