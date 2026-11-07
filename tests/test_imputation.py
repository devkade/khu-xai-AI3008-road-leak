import numpy as np
import pytest

from roadleak.imputation import (
    CounterfactualImputation,
    counterfactual_imputation,
    identity_gap,
    leaked_part_size,
)
from roadleak.imputation._nli import solve
from roadleak.types import (
    ShortcutDescriptor,
    apply_shortcut,
    draw_stored_noise,
    erased_count,
    erased_region,
    load_image_pairs,
)


def test_erased_count_floors_like_quantus():
    assert erased_count(37, 1024) == 378
    assert erased_count(1, 1024) == 10
    assert erased_count(99, 1024) == 1013


def test_erased_region_is_nested_across_k_and_tie_stable():
    attr = np.zeros(1024)  # all ties
    a = erased_region(attr, 10, 0, 7)
    b = erased_region(attr, 20, 0, 7)
    assert np.array_equal(a.idx, b.idx[: len(a.idx)])
    assert np.array_equal(a.idx, erased_region(attr, 10, 0, 7).idx)
    assert not np.array_equal(a.idx, erased_region(attr, 10, 0, 8).idx)  # tie seed depends on the pair


def test_erased_region_follows_attribution_order():
    attr = np.arange(1024, dtype=float)
    assert list(erased_region(attr, 1, 0, 0).idx) == list(range(1023, 1013, -1))


def test_stored_noise_is_deterministic_and_float64():
    n = draw_stored_noise(1, 5, 10, 3, 50)
    assert n.values.dtype == np.float64 and n.values.shape == (3, 50)
    assert np.array_equal(n.values, draw_stored_noise(1, 5, 10, 3, 50).values)
    assert not np.array_equal(n.values, draw_stored_noise(2, 5, 10, 3, 50).values)


def test_solve_rejects_float32_and_keeps_global_rng(pairs):
    with pytest.raises(TypeError):
        solve(pairs[0].clean.astype(np.float32), np.arange(10))
    before = np.random.get_state()[1].copy()
    solve(pairs[0].clean, np.arange(10))
    assert np.array_equal(before, np.random.get_state()[1])


def test_counterfactual_imputation_keeps_kept_region_and_adds_stored_noise(pairs):
    p = pairs[0]
    region = erased_region(np.zeros(1024), 30, 0, p.id)
    noise = draw_stored_noise(1, p.id, 30, 3, len(region.idx))
    z_cf = counterfactual_imputation(p, region, noise, 0.01)
    z = CounterfactualImputation().apply(p, region, z_cf)
    keep = np.ones(1024, bool)
    keep[region.idx] = False
    assert z.dtype == np.float64
    assert np.array_equal(z.reshape(3, -1)[:, keep], p.shortcut.reshape(3, -1)[:, keep])
    expect = solve(p.clean, region.idx).reshape(3, -1)[:, region.idx] + 0.01 * noise.values
    assert np.array_equal(z.reshape(3, -1)[:, region.idx], expect)


def test_identity_gap_float64_is_tiny(pairs):
    assert identity_gap(pairs[0], np.arange(400)) < 1e-9


def test_leaked_part_is_zero_when_the_image_has_no_shortcut(run_repo):
    repo, records = run_repo
    from roadleak.provenance.run import Run

    manifest = Run(repo, "run-001").dataset_manifest()
    pair = load_image_pairs({0: records[0]}, manifest, ShortcutDescriptor(size=12, alpha=0.0))[0]
    idx = np.arange(200)
    assert leaked_part_size(pair, idx, 0.01) == 0.0
    assert identity_gap(pair, idx) == 0.0


def test_shortcut_image_is_apply_shortcut_of_the_descriptor(run_repo):
    repo, records = run_repo
    from roadleak.provenance.run import Run

    manifest = Run(repo, "run-001").dataset_manifest()
    descriptor = ShortcutDescriptor(size=12, alpha=0.5)
    pair = load_image_pairs({0: records[0]}, manifest, descriptor)[0]
    assert np.array_equal(pair.shortcut, apply_shortcut(pair.clean, descriptor))
