"""The prediction before the lock (docs/generalization-prereg.md): restored share and the prediction arithmetic."""

import numpy as np
import pytest

from roadleak.imputation import _nli, restored_share_in_area
from roadleak.steps.step5_predict import predict_method, reversed_pairs
from roadleak.types import ShortcutDescriptor, load_image_pairs, shortcut_slices

SOLID = ShortcutDescriptor(12, 0.5)


def _pair(run_repo, descriptor=SOLID):
    from roadleak.provenance.run import Run

    repo, records = run_repo
    return next(iter(load_image_pairs(records, Run(repo, "run-001").dataset_manifest(), descriptor)))


def _area(pair):
    rows, cols = shortcut_slices(pair.descriptor, 32, 32)
    area = np.zeros((32, 32), bool)
    area[rows, cols] = True
    return np.flatnonzero(area)


def test_restored_share_is_the_projection_on_the_erased_shortcut_pixels(run_repo):
    pair = _pair(run_repo)
    area = _area(pair)
    idx = np.concatenate([area[::3], np.arange(0, 1024, 37)])  # part of the square and some photo pixels
    delta = pair.shortcut - pair.clean
    on = idx[np.isin(idx, area)]
    leak = _nli.solve(delta, idx).reshape(3, -1)[:, on]
    d = delta.reshape(3, -1)[:, on]
    want = float((leak * d).sum() / (d * d).sum())
    assert restored_share_in_area(pair, idx, area) == pytest.approx(want, rel=1e-12)
    assert 0.3 < want < 1.0  # a solid square: most of what was erased comes back from the kept neighbours


def test_restored_share_is_none_when_nothing_or_everything_of_the_shortcut_is_erased(run_repo):
    pair = _pair(run_repo)
    area = _area(pair)
    photo_only = np.setdiff1d(np.arange(1024), area)[:50]
    assert restored_share_in_area(pair, photo_only, area) is None
    assert restored_share_in_area(pair, np.concatenate([area, photo_only]), area) is None


def test_prediction_arithmetic():
    v = predict_method(p_cf=0.4, restored=0.5, slope=1.0, intercept=0.0)
    assert v["room"] == pytest.approx(0.6)
    assert v["response_over_room"] == pytest.approx(0.5)
    assert v["response"] == pytest.approx(0.3)
    assert v["p_actual"] == pytest.approx(0.7)


def test_reversed_pairs_counts_strict_order_changes_only():
    before = {"a": 0.2, "b": 0.5, "c": 0.5}
    after = {"a": 0.9, "b": 0.6, "c": 0.7}
    assert reversed_pairs(before, after) == ["a|b", "a|c"]  # b|c is tied before, so not a reversal
