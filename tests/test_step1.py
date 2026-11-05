"""Step 1: identity, bitwise equality with no leak, and agreement with an independent NLI implementation."""

import json

import numpy as np
import pytest

from roadleak.checks.step1 import (
    CheckFailed,
    identity_gap,
    load_reference,
    reference_gap,
    run_checks,
    zero_leak_gap_for,
)
from roadleak.provenance.run import Run
from roadleak.types import ShortcutDescriptor, erased_region

WEIGHTS = (
    ((0, 1), 1 / 6), ((0, -1), 1 / 6), ((1, 0), 1 / 6), ((-1, 0), 1 / 6),
    ((1, 1), 1 / 12), ((1, -1), 1 / 12), ((-1, 1), 1 / 12), ((-1, -1), 1 / 12),
)


def independent_nli(image: np.ndarray, idx: np.ndarray, height: int = 32, width: int = 32) -> np.ndarray:
    """NLI from the definition (Road's weights), not from the code under test.

    Each erased pixel becomes the weighted mean of its 8 neighbours: 1/6 for the direct ones, 1/12 for the diagonals.
    Neighbours that fall outside the image lose their weight, and erased neighbours are unknown, so the erased values
    solve a linear system. This mirrors the published definition, not `roadleak.imputation._nli`.
    """
    out = image.copy()
    flat = out.reshape(out.shape[0], -1)
    target = np.asarray(idx)
    position = {int(p): i for i, p in enumerate(target)}
    n = len(target)
    a = np.zeros((n, n))
    b = np.zeros((out.shape[0], n))
    for p, i in position.items():
        r, c = divmod(int(p), width)
        total = 1.0
        for (dr, dc), w in WEIGHTS:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < height and 0 <= cc < width):
                total -= w  # an out-of-image neighbour keeps no weight
                continue
            q = rr * width + cc
            if q in position:
                a[i, position[q]] -= w
            else:
                b[:, i] += w * flat[:, q]
        a[i, i] += total
    solved = np.linalg.solve(a, b.T).T  # (C, n)
    flat[:, target] = solved
    return flat.reshape(image.shape)


def test_identity_gap_is_below_the_documented_bound(pairs):
    for n in (10, 100, 500):
        idx = erased_region(np.random.default_rng(0).random(1024), 5, 0, 0).idx if n == 10 else np.arange(n)
        assert identity_gap(pairs[0], idx) < 1e-9


def test_erasing_the_whole_shortcut_area_leaks_nothing(pairs):
    assert zero_leak_gap_for(pairs[0], ShortcutDescriptor(size=12, alpha=0.5)) == 0.0


def test_our_solver_agrees_with_an_independent_implementation(pairs):
    gap = reference_gap(pairs[0], np.arange(120), independent_nli)
    assert gap < 1e-6, gap


def test_a_lying_reference_is_caught(pairs):
    def broken(image, idx):
        out = image.copy()
        out.reshape(out.shape[0], -1)[:, np.asarray(idx)] += 1.0
        return out

    with pytest.raises(CheckFailed, match="reference differs"):
        run_checks(Run(_repo(pairs), "run-501"), [pairs[0]], [np.arange(60)], reference=broken)


def _repo(pairs):
    """A throwaway run directory: `run_checks` only needs `write_once`."""
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp()) / "repo"


def test_the_checks_write_their_numbers(pairs):
    repo = _repo(pairs)
    run = Run(repo, "run-502")
    report = run_checks(run, [pairs[0]], [np.arange(80)], reference=independent_nli)
    identity = json.loads((run.dir / "checks/identity.json").read_bytes())
    compare = json.loads((run.dir / "checks/impl-compare.json").read_bytes())
    assert identity["identity_gap"] == report["identity_gap"] and identity["zero_leak_gap"] == 0.0
    assert compare["reference_gap"] < 1e-6


def test_a_missing_reference_checkout_is_reported_not_guessed(tmp_path):
    with pytest.raises(CheckFailed, match="no noisy_linear_imputation"):
        load_reference(str(tmp_path))
