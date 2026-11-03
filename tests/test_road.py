import numpy as np
import pandas as pd
import pytest

from roadleak import road
from roadleak.clearance import Clearance
from roadleak.imputation import CounterfactualFill

SPEC = road.Spec(ks=(10, 50), sigma=0.01, tie_seed=0, batch=2)


def rankings(photos):
    rng = np.random.default_rng(0)
    return {"r1": rng.random((len(photos), 1024)), "r2": rng.random((len(photos), 1024))}


def run(photos, predict, out, **kw):
    return road.score_model(
        model_id="m0", predict=predict, photos=photos, rankings=rankings(photos),
        fills=[CounterfactualFill(0.01)], noise_seeds=[1, 2], spec=SPEC, out_dir=out, **kw,
    )


def collect(photos, out):
    return road.collect(out, model_ids=["m0"], noise_seeds=[1, 2], rankings=["r1", "r2"],
                        fills=["counterfactual"], spec=SPEC, photos=photos)


def test_rows_per_cell_and_collect_row_count(photos, predict, tmp_path):
    assert run(photos, predict, tmp_path) == 4
    df = collect(photos, tmp_path)
    assert len(df) == 2 * 2 * len(SPEC.ks) * len(photos)
    assert set(df.columns) >= {"model_id", "noise_seed", "ranking", "fill", "k", "photo_id", "p_correct", "correct"}
    assert df.p_correct.between(0, 1).all()


def test_rerun_skips_finished_cells_and_repairs_missing(photos, predict, tmp_path):
    run(photos, predict, tmp_path)
    assert run(photos, predict, tmp_path) == 0
    (tmp_path / "m0" / "1-r1-counterfactual.parquet").unlink()
    assert run(photos, predict, tmp_path) == 1


def test_collect_raises_on_missing_cell(photos, predict, tmp_path):
    run(photos, predict, tmp_path)
    (tmp_path / "m0" / "2-r2-counterfactual.parquet").unlink()
    with pytest.raises(road.RowCountError):
        collect(photos, tmp_path)


def test_rows_do_not_depend_on_batch_size(photos, predict, tmp_path):
    run(photos, predict, tmp_path / "a")
    big = road.Spec(ks=SPEC.ks, sigma=SPEC.sigma, tie_seed=0, batch=256)
    road.score_model(model_id="m0", predict=predict, photos=photos, rankings=rankings(photos),
                     fills=[CounterfactualFill(0.01)], noise_seeds=[1, 2], spec=big, out_dir=tmp_path / "b")
    a = pd.concat(pd.read_parquet(p) for p in sorted((tmp_path / "a" / "m0").glob("*.parquet")))
    b = pd.concat(pd.read_parquet(p) for p in sorted((tmp_path / "b" / "m0").glob("*.parquet")))
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_other_spec_in_same_folder_is_refused(photos, predict, tmp_path):
    run(photos, predict, tmp_path)
    other = road.Spec(ks=(10, 50), sigma=0.1, tie_seed=0)
    with pytest.raises(road.SpecMismatch):
        road.score_model(model_id="m0", predict=predict, photos=photos, rankings=rankings(photos),
                         fills=[CounterfactualFill(0.1)], noise_seeds=[1, 2], spec=other, out_dir=tmp_path)


class _OtherFill:
    label = "other"

    def __call__(self, photo, idx, eps):
        return photo.marked.copy()


def test_non_counterfactual_fill_needs_clearance(photos, predict, tmp_path):
    with pytest.raises(road.BlindingError):
        road.score_model(model_id="m0", predict=predict, photos=photos, rankings=rankings(photos),
                         fills=[_OtherFill()], noise_seeds=[1], spec=SPEC, out_dir=tmp_path)
    with pytest.raises(TypeError):
        Clearance(object(), "t", "s")  # cannot be forged by hand


def test_fill_that_changes_kept_region_is_rejected(photos, predict, tmp_path):
    class Bad(_OtherFill):
        def __call__(self, photo, idx, eps):
            return photo.marked + 1.0

    bad = Bad()
    bad.label = "counterfactual"
    with pytest.raises(ValueError, match="kept region"):
        road.score_model(model_id="m0", predict=predict, photos=photos, rankings=rankings(photos),
                         fills=[bad], noise_seeds=[1], spec=SPEC, out_dir=tmp_path)
