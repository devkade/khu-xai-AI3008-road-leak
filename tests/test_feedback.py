"""Feedback runs (docs/feedback-runs.md): erasure units, fill methods, the scoring loop and ROAR's erased splits.

The two anchors: unit "pixel" erases exactly what `types.erased_region` erases, and the NLI fill reproduces the
counterfactual imputation and the identity actual = counterfactual + L_M(delta). Together they are why experiment
A's NLI x pixel cell must match Step 5/7 row by row on the server.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from roadleak.attribution.units import (
    UNITS,
    patch_labels,
    slic_labels,
    unit_labels,
    unit_order,
    unit_region,
)
from roadleak.imputation import counterfactual_imputation
from roadleak.provenance.prereg import DeltaLockRequired
from roadleak.types import (
    ErasedRegion,
    ShortcutDescriptor,
    apply_shortcut,
    erased_count,
    erased_region,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_feedback as rf

fills = sys.modules["roadleak.steps.step7.feedback.fills"]
from roadleak.imputation import _nli

SOLID = ShortcutDescriptor(12, 0.3)
CHECKER = ShortcutDescriptor(12, 0.5, pattern="checker", color2=(0, 255, 0))


class Pair:
    """Duck-typed ImagePair: the fills only read id, label, clean and shortcut."""

    def __init__(self, i: int, clean: np.ndarray, d=SOLID, label: int = 3):
        self.id, self.label, self.clean, self.shortcut = i, label, clean, apply_shortcut(clean, d)


def _filler():
    """An ActualFiller without a lock, for the arithmetic only. The constructor guard is tested separately."""
    return object.__new__(fills.ActualFiller)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ---------------------------------------------------------------- units

@pytest.mark.parametrize("k", [1, 5, 13, 50, 99])
def test_pixel_unit_is_erased_region(rng, k):
    attr = rng.random(1024)
    attr[:40] = attr[0]  # ties go through the same tie draw
    a, b = unit_region(attr, k, None, 0, 7), erased_region(attr, k, 0, 7)
    assert np.array_equal(a.idx, b.idx)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_patches_erase_whole_units_in_score_order_and_keep_the_count(rng, size):
    attr = rng.random(1024)
    labels = patch_labels(32, 32, size)
    for k in (3, 10, 37):
        idx = unit_region(attr, k, labels, 0, 1).idx
        assert len(idx) == erased_count(k, 1024)
        touched = np.unique(labels[idx])
        full = [u for u in touched if np.isin(np.flatnonzero(labels == u), idx).all()]
        assert len(touched) - len(full) <= 1  # only the last unit may be partial
        score = np.bincount(labels, weights=attr) / np.bincount(labels)
        rest = np.setdiff1d(np.arange(labels.max() + 1), touched)
        assert score[touched].min() >= score[rest].max()  # the partial unit is the next best one


def test_unit_order_is_a_permutation_and_deterministic(rng):
    img = rng.random((3, 32, 32))
    for unit in UNITS:
        lab = unit_labels(unit, img)
        o1, o2 = unit_order(img[0].ravel(), lab, 0, 5), unit_order(img[0].ravel(), lab, 0, 5)
        assert np.array_equal(o1, o2) and np.array_equal(np.sort(o1), np.arange(1024))


def test_slic_covers_the_image_with_about_the_asked_number_of_segments(rng):
    img = np.clip(rng.random((3, 32, 32)) * 0.2 + np.linspace(0, 0.8, 32)[None, None, :], 0, 1)
    lab = slic_labels(img)
    assert lab.shape == (1024,) and lab.min() == 0
    assert 30 <= lab.max() + 1 <= 80
    assert np.array_equal(lab, slic_labels(img))


def test_unknown_unit_is_refused(rng):
    with pytest.raises(ValueError):
        unit_labels("hexagon", rng.random((3, 32, 32)))


# ---------------------------------------------------------------- fills

def _region(rng, n=150):
    return np.sort(rng.choice(1024, n, replace=False))


def test_nli_counterfactual_is_the_counterfactual_imputation(rng):
    pair = Pair(1, rng.random((3, 32, 32)))
    idx = _region(rng)
    noise = rng.standard_normal((3, idx.size))

    class Noise:
        values = noise

    z_cf = counterfactual_imputation(pair, ErasedRegion(1, 10, idx), Noise, 0.01)
    mine = fills.counterfactual_fill(pair, ErasedRegion(1, 10, idx), fills.NLI, noise=noise, sigma=0.01)
    assert np.array_equal(mine, z_cf)


def test_nli_actual_is_counterfactual_plus_leaked_part(rng):
    pair = Pair(1, rng.random((3, 32, 32)))
    idx = _region(rng)
    noise = rng.standard_normal((3, idx.size))
    cf = fills.counterfactual_fill(pair, ErasedRegion(1, 10, idx), fills.NLI, noise=noise, sigma=0.01)
    ac = _filler().fill_array(pair.shortcut, idx, fills.NLI, noise=noise, sigma=0.01)
    leak = _nli.solve(pair.shortcut - pair.clean, idx).reshape(3, -1)[:, idx]
    assert np.abs((ac - cf).reshape(3, -1)[:, idx] - leak).max() < 1e-9


def test_wide_nli_only_scales_the_noise(rng):
    pair = Pair(1, rng.random((3, 32, 32)))
    idx = _region(rng)
    noise = rng.standard_normal((3, idx.size))
    a = fills.fill_values(pair.clean, idx, fills.NLI, noise=noise, sigma=0.01)
    b = fills.fill_values(pair.clean, idx, fills.NLI_WIDE, noise=noise, sigma=0.01)
    assert np.allclose(b - a, (fills.NLI_WIDE_SIGMA - 0.01) * noise)


@pytest.mark.parametrize("kind", fills.SOURCE_FREE)
def test_source_free_fills_have_no_leaked_part(rng, kind):
    pair = Pair(1, rng.random((3, 32, 32)))
    idx = _region(rng)
    mean = np.array([0.49, 0.48, 0.45])
    cf = fills.counterfactual_fill(pair, ErasedRegion(1, 10, idx), kind, dataset_mean=mean)
    ac = _filler().fill_array(pair.shortcut, idx, kind, dataset_mean=mean)
    assert np.array_equal(cf, ac)


@pytest.mark.parametrize("kind", [fills.BLUR, fills.IMAGE_MEAN, fills.BIHARMONIC])
def test_linear_fills_leak_exactly_their_fill_of_delta(rng, kind):
    pair = Pair(1, rng.random((3, 32, 32)))
    idx = _region(rng)
    cf = fills.fill_values(pair.clean, idx, kind)
    ac = fills.fill_values(pair.shortcut, idx, kind)
    leak = fills.fill_values(pair.shortcut - pair.clean, idx, kind)
    assert np.abs(ac - cf - leak).max() < 1e-9


def test_every_fill_keeps_the_kept_region(rng):
    pair = Pair(1, rng.random((3, 32, 32)))
    idx = _region(rng)
    keep = np.setdiff1d(np.arange(1024), idx)
    noise = rng.standard_normal((3, idx.size))
    for kind in fills.FILLS:
        z = _filler().fill_array(pair.shortcut, idx, kind, noise=noise, sigma=0.01, dataset_mean=np.zeros(3))
        assert np.array_equal(z.reshape(3, -1)[:, keep], pair.shortcut.reshape(3, -1)[:, keep])


def test_biharmonic_restores_a_ramp_inside_the_image():
    ramp = np.broadcast_to(np.linspace(0.1, 0.9, 32)[None, None, :] + np.linspace(0, 0.05, 32)[None, :, None],
                           (3, 32, 32)).copy()
    idx = np.array([r * 32 + c for r in range(10, 20) for c in range(12, 18)])
    assert np.abs(fills.biharmonic(ramp, idx) - ramp.reshape(3, -1)[:, idx]).max() < 1e-8


def test_blur_mixes_in_the_erased_pixel_itself(rng):
    clean = rng.random((3, 32, 32))
    spiked = clean.copy()
    spiked[:, 16, 16] += 1.0
    idx = np.array([16 * 32 + 16])
    assert (fills.fill_values(spiked, idx, fills.BLUR) > fills.fill_values(clean, idx, fills.BLUR)).all()


def test_actual_filler_needs_a_clearance():
    with pytest.raises(DeltaLockRequired):
        fills.ActualFiller(None)


# ---------------------------------------------------------------- scoring loop

class FakeModel:
    """Probability of class 3 = mean magenta-ness of the bottom-right square; deterministic."""

    id = "main-000"

    def predict(self, x):
        score = (x[:, 0, 20:, 20:] + x[:, 2, 20:, 20:] - x[:, 1, 20:, 20:]).mean((1, 2))
        p = np.full((len(x), 10), 0.0)
        p[:, 3] = 1 / (1 + np.exp(-4 * (score - 0.5)))
        p[:, 0] = 1 - p[:, 3]
        return p


def test_score_cell_rows_and_the_source_free_side(rng, monkeypatch):
    monkeypatch.setattr(rf, "ActualFiller", lambda clearance: _filler())
    pairs = [Pair(i, rng.random((3, 32, 32))) for i in range(6)]
    attr = rng.random((6, 1024))
    df = rf.score_cell(None, model=FakeModel(), pairs=pairs, attr=attr, labels=[None] * 6, ranking="saliency",
                       unit="pixel", fills=list(fills.FILLS), ks=[5, 20], sigma=0.01, tie_seed=0, noise_seed=2,
                       dataset_mean=np.zeros(3), batch=4, workers=1)
    assert len(df) == 6 * 2 * len(rf.variants(fills.FILLS))
    assert set(df.loc[df["side"] == "actual", "fill"]) == set(fills.FILLS) - set(fills.SOURCE_FREE)
    nli = df[df["fill"] == "nli"].pivot_table(index=["k", "pair_id"], columns="side", values="p_correct")
    assert (nli["actual"] >= nli["counterfactual"] - 1e-12).mean() > 0.5  # magenta leaks back in


def test_example_fills_match_score_cell(rng, monkeypatch):
    monkeypatch.setattr(rf, "ActualFiller", lambda clearance: _filler())
    pairs = [Pair(i, rng.random((3, 32, 32))) for i in range(3)]
    attr = rng.random((3, 1024))
    common = {"model": FakeModel(), "pairs": pairs, "attr": attr, "labels": [None] * 3, "fills": list(fills.FILLS),
              "sigma": 0.01, "tie_seed": 0, "noise_seed": 2, "dataset_mean": np.zeros(3), "batch": 4}
    got = rf.example_fills(None, k=20, **common)
    df = rf.score_cell(None, ranking="saliency", unit="pixel", ks=[20], workers=1, **common)
    assert got["images"].shape == (3, len(rf.variants(fills.FILLS)), 3, 32, 32)
    assert (got["masks"].reshape(3, -1).sum(1) == erased_count(20, 1024)).all()
    for v, name in enumerate(got["variants"]):
        kind, side = name.split("|")
        rows = df[(df["fill"] == kind) & (df["side"] == side)].sort_values("pair_id")
        assert np.allclose(rows["p_correct"].to_numpy(), got["p_correct"][:, v])


def test_selfcheck_accepts_equal_rows_and_refuses_a_gap():
    mine = pd.DataFrame({"fill": "nli", "unit": "pixel", "side": ["counterfactual", "actual"] * 2,
                         "k": [5, 5, 10, 10], "pair_id": [1, 1, 1, 1], "p_correct": [0.2, 0.7, 0.1, 0.6]})
    cf = pd.DataFrame({"k": [5, 10], "pair_id": [1, 1], "p_correct": [0.2, 0.1]})
    ac = pd.DataFrame({"k": [5, 10], "pair_id": [1, 1], "p_correct": [0.7, 0.6]})
    assert rf.selfcheck_against_step7(mine, cf, ac)["actual"]["max_abs_gap"] == 0
    with pytest.raises(RuntimeError):
        rf.selfcheck_against_step7(mine, cf, ac.assign(p_correct=[0.7, 0.61]))


# ---------------------------------------------------------------- ROAR

def test_roar_images_sides_differ_only_on_shortcut_rows(rng, monkeypatch):
    monkeypatch.setattr(rf, "ActualFiller", lambda clearance: _filler())
    clean = rng.random((4, 3, 32, 32))
    labels = np.array([3, 1, 3, 0])
    shortcut = np.stack([apply_shortcut(c, CHECKER) if lab == 3 else c for c, lab in zip(clean, labels, strict=False)])
    common = {"clean": clean, "shortcut": shortcut, "maps": rng.random((4, 1024)), "ids": np.arange(4), "k": 20, "sigma": 0.01,
                  "dataset_mean": np.full(3, 0.5), "tie_seed": 0, "noise_seed": 2, "split_code": 0, "workers": 1}
    a = rf.roar_images(None, fill="nli", **common)
    b = rf.roar_images(None, fill="nli_cf", **common)
    m = rf.roar_images(None, fill="dataset_mean", **common)
    assert np.array_equal(a[[1, 3]], b[[1, 3]]) and not np.array_equal(a[0], b[0])
    erased = (m != shortcut).any(1).reshape(4, -1).sum(1)
    assert (erased <= erased_count(20, 1024)).all()
    with pytest.raises(ValueError):
        rf.roar_images(None, fill="blur", **common)


def test_roar_grid_finishes_one_seed_before_the_next():
    import yaml

    conf = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "feedback.yaml").read_text())["roar"]
    from roadleak.steps.feedback_run import roar_grid

    grid = roar_grid(conf, "ext-alpha03")
    assert len(grid) == 2 * 3 * 5 * 5 and [g[0] for g in grid] == sorted(g[0] for g in grid)
    assert len(roar_grid(conf, "ext-checker2")) == 75


def test_config_matches_the_fill_constants():
    import yaml

    conf = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "feedback.yaml").read_text())["fills"]
    assert tuple(conf["fills"]) == fills.FILLS and tuple(conf["units"]) == UNITS
    assert conf["blur_sigma"] == fills.BLUR_SIGMA and conf["nli_wide_sigma"] == fills.NLI_WIDE_SIGMA
