"""Watermark shapes (#69, docs/experiment.md 3.5): geometry, the shape bootstrap and the hypothesis readout."""

import numpy as np
import pytest

from roadleak import stats
from roadleak.attribution.model_free import (
    WATERMARK_SHAPE_DESIGNS,
    shortcut_area,
    shortcut_border,
    watermark_inside_ks,
    watermark_order,
    watermark_shape_maps,
)
from roadleak.steps.step8_shapes import CrossedDraws, Cube, _hypotheses, interpretation
from roadleak.types import ShortcutDescriptor, erased_count, erased_region

D = ShortcutDescriptor(size=12, alpha=0.5)
SHAPES = (*WATERMARK_SHAPE_DESIGNS, "wm_random", "wm_saliency")
KS = watermark_inside_ks(tuple(range(1, 31)) + (35, 40), D)


def maps_of(shape, pair_ids):
    method = np.random.default_rng(3).random((len(pair_ids), 1024))
    method[:, ::3] = 0.0  # zeros inside the watermark must not tie with the pixels outside it
    return watermark_shape_maps(shape, D, pair_ids, 0, method if shape == "wm_saliency" else None)


def test_shape_k_are_the_k_that_fit_inside_the_watermark():
    assert KS == tuple(range(1, 15))
    assert erased_count(14, 1024) == 143 and erased_count(15, 1024) > 144


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_erases_inside_the_watermark_and_the_same_count(shape):
    area = shortcut_area(D)
    pair_ids = np.arange(4)
    for row, pair_id in zip(maps_of(shape, pair_ids), pair_ids, strict=True):
        for k in KS:
            idx = erased_region(row, k, 0, pair_id).idx
            assert area[idx].all() and len(idx) == erased_count(k, 1024)


def test_the_border_is_the_watermark_row_and_column_that_touch_the_photo():
    border = shortcut_border(D).reshape(32, 32)
    assert border.sum() == 23
    assert border[20, 20:].all() and border[20:, 20].all() and not border[21:, 21:].any()


def test_border_first_and_interior_first_split_at_the_border():
    border = shortcut_border(D)
    assert border[watermark_order("wm_border_first", D)[:23]].all()
    assert not border[watermark_order("wm_interior_first", D)[:121]].any()


def test_the_lattice_first_quarter_leaves_every_8_neighbour_in_the_watermark():
    first = watermark_order("wm_lattice", D)[:36]
    erased = np.zeros((32, 32), bool)
    erased.ravel()[first] = True
    rows, cols = np.nonzero(erased)
    for r, c in zip(rows, cols, strict=True):
        around = erased[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
        assert around.sum() == 1  # only itself
    assert shortcut_area(D)[first].all()


def test_a_method_shape_keeps_the_method_order_of_the_watermark_pixels():
    area = shortcut_area(D)
    pair_ids = np.arange(3)
    method = np.random.default_rng(5).random((3, 1024))
    shape = watermark_shape_maps("wm_saliency", D, pair_ids, 0, method)
    for row in range(3):
        whole = erased_region(method[row], 100, 0, row).idx
        assert np.array_equal(whole[area[whole]][:143], erased_region(shape[row], 14, 0, row).idx)


def test_crossed_draws_equal_the_stats_bootstrap():
    rng = np.random.default_rng(0)
    matrix = rng.random((5, 40))
    models = np.repeat([f"m{i}" for i in range(5)], 40)
    pairs = np.tile(np.arange(40), 5)
    expected = stats.bootstrap(matrix.ravel(), n_boot=200, seed=7, clusters=models, pair_ids=pairs)
    got = CrossedDraws(5, 40, 200, 7).draws(matrix)
    assert np.allclose(got, expected, atol=1e-12)


def planted_cube(effect):
    """Main-model scores where the scale-1 fill raises P(target) by `effect[shape]`, the same at every k."""
    rng = np.random.default_rng(1)
    shapes = (*WATERMARK_SHAPE_DESIGNS, "wm_random")
    base = rng.uniform(0.3, 0.7, size=(6, len(shapes), 4, 300))
    noise = lambda: rng.normal(0, 0.01, size=base.shape)
    lift = np.array([effect.get(shape, 0.0) for shape in shapes])[None, :, None, None]
    p = {"counterfactual": base, "half": base + lift / 2 + noise(), "one": base + lift + noise(),
         "placebo": base + noise()}
    correct = {label: (value > 0.5).astype(float) for label, value in p.items()}
    return Cube(tuple(f"m{i}" for i in range(6)), shapes, (1, 2, 3, 4), np.arange(300), p, correct)


LEVELS = stats.Levels(n_boot=400, alpha_equivalence=0.10, alpha_difference=0.05, bound=0.03, seed=0)
LABELS = ("counterfactual", "half", "one", "placebo")


def test_a_planted_scatter_effect_is_found_and_read_as_fill_information():
    cube = planted_cube({"wm_lattice": 0.08, "wm_interior_first": 0.08})
    report, _ = _hypotheses(cube, CrossedDraws(6, 300, 400, 0), LEVELS, LABELS)
    assert report["H1"]["supported"] and report["H1"]["counterfactual_rejected"] == 0
    assert report["H2"]["status"] == "supported"
    assert report["monotone"]["wm_lattice"]["holds"] and not report["monotone"]["wm_rows"]["holds"]
    reading = interpretation(report["H1"]["counterfactual_rejected"], report["H1"]["rejected"], True)
    assert reading["label"] == "fill_returns_shape_dependent_information" and reading["attribution_allowed"]


def test_no_planted_effect_reads_as_no_shape_effect():
    report, _ = _hypotheses(planted_cube({}), CrossedDraws(6, 300, 400, 0), LEVELS, LABELS)
    assert not report["H1"]["supported"] and report["H2"]["status"] == "not_supported"
    assert interpretation(report["H1"]["counterfactual_rejected"], report["H1"]["rejected"], False) == {
        "label": "no_shape_effect", "counterfactual_differs": False, "response_differs": False,
        "negative_control_reacts": True, "attribution_allowed": False}
