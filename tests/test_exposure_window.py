"""Pin the exposure-window claims of docs/logic.md with the real Quantus NLI.

Leakage L(delta) can only be non-zero while the mask covers the watermark patch partially. Once the patch is
fully erased, delta is zero on every kept pixel and the noise-free solve returns exactly zero. These tests use
the best case for a method (patch pixels ranked first), so they bound how many k values can carry leakage.
"""

import numpy as np
import pytest
from quantus.functions.perturb_func import noisy_linear_imputation as nli

KS = list(range(1, 100, 2))
SUMMARY_WINDOW = [k for k in KS if 5 <= k <= 49]


def _count(k):
    return int(1024 * k / 100)  # Quantus rule: int(a_size * p / 100)


def _patch_first(psize):
    lo = 32 - psize
    patch = [r * 32 + c for r in range(lo, 32) for c in range(lo, 32)]
    outside = sorted(set(range(1024)) - set(patch), key=lambda i: max(lo - i // 32, 0, lo - i % 32, 0))
    return np.array(patch + outside), len(patch)


def _delta(psize):
    rng = np.random.default_rng(0)
    x = rng.random((3, 32, 32)) * 0.4 + 0.2
    d = np.zeros_like(x)
    lo = 32 - psize
    d[:, lo:, lo:] = 0.3 * (1 - x[:, lo:, lo:])
    return d


def _leak(psize, k):
    order, _ = _patch_first(psize)
    idx = order[: _count(k)]
    ld = nli(_delta(psize).copy(), idx.copy(), noise=0.0).reshape(3, -1)[:, idx]
    return np.linalg.norm(ld)


@pytest.mark.parametrize("psize", [8, 12, 16])
def test_leakage_is_exactly_zero_once_patch_is_fully_erased(psize):
    _, npatch = _patch_first(psize)
    for k in KS:
        if _count(k) >= npatch:
            assert _leak(psize, k) == 0.0


@pytest.mark.parametrize("psize", [8, 12, 16])
def test_leakage_is_positive_while_patch_is_partially_covered(psize):
    _, npatch = _patch_first(psize)
    partial = [k for k in KS if 0 < _count(k) < npatch]
    assert partial
    for k in partial:
        assert _leak(psize, k) > 1e-6


def test_leakage_exists_when_only_the_neighbours_of_the_patch_are_erased():
    """No patch pixel erased, yet the ring around it is: the leak is non-zero, so a ratio that divides by the
    erased part of delta would be undefined exactly where leakage exists."""
    ring = [r * 32 + c for r in range(22, 32) for c in range(22, 32) if r < 24 or c < 24]
    idx = np.array(ring)
    d = _delta(8)
    assert np.linalg.norm(d.reshape(3, -1)[:, idx]) == 0.0
    ld = nli(d.copy(), idx.copy(), noise=0.0).reshape(3, -1)[:, idx]
    assert np.linalg.norm(ld) > 1e-6


@pytest.mark.parametrize(("psize", "expected"), [(8, 1), (12, 5), (16, 10)])
def test_summary_window_exposed_points(psize, expected):
    """Best case for a method: how many of the 23 summary points (k = 5, 7, ..., 49) can carry leakage."""
    _, npatch = _patch_first(psize)
    assert len(SUMMARY_WINDOW) == 23
    assert sum(_count(k) < npatch for k in SUMMARY_WINDOW) == expected


EXPERIMENT_GRID = list(range(1, 31)) + [35, 40, 45, 50, 60, 80, 99]  # k grid of docs/experiment.md section 5


@pytest.mark.parametrize(("psize", "all_k", "window_5_49"), [(8, 6, 2), (12, 14, 10), (16, 24, 20)])
def test_exposed_points_on_experiment_grid(psize, all_k, window_5_49):
    """Best case on the k grid the experiment actually uses: points that can carry leakage, in total and in 5-49%."""
    _, npatch = _patch_first(psize)
    partial = [k for k in EXPERIMENT_GRID if 0 < _count(k) < npatch]
    assert len(partial) == all_k
    assert sum(5 <= k <= 49 for k in partial) == window_5_49
