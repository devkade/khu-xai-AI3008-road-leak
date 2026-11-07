import numpy as np
import pandas as pd
import pytest

from roadleak import road
from roadleak.clearance import DeltaLockClearance
from roadleak.imputation import CounterfactualImputation
from roadleak.types import RoadSpec

SPEC = RoadSpec(ks=(10, 50), sigma=0.01, tie_seed=0, batch=2)


def rankings(pairs):
    rng = np.random.default_rng(0)
    return {"r1": rng.random((len(pairs), 1024)), "r2": rng.random((len(pairs), 1024))}


def run(pairs, predict, out, **kw):
    return road.score_model(
        model_id="m0", predict=predict, pairs=pairs, rankings=rankings(pairs),
        imputations=[CounterfactualImputation(0.01)], noise_seeds=[1, 2], spec=SPEC, out_dir=out, **kw,
    )


def collect(pairs, out):
    return road.collect(out, model_ids=["m0"], noise_seeds=[1, 2], rankings=["r1", "r2"],
                        imputations=["counterfactual"], spec=SPEC, pairs=pairs)


def test_rows_per_cell_and_collect_row_count(pairs, predict, tmp_path):
    assert run(pairs, predict, tmp_path) == 4
    df = collect(pairs, tmp_path)
    assert len(df) == 2 * 2 * len(SPEC.ks) * len(pairs)
    assert set(df.columns) >= {"model_id", "noise_seed", "ranking", "imputation", "k", "pair_id", "p_correct", "correct"}
    assert df.p_correct.between(0, 1).all()


def test_rerun_skips_finished_cells_and_repairs_missing(pairs, predict, tmp_path):
    run(pairs, predict, tmp_path)
    assert run(pairs, predict, tmp_path) == 0
    (tmp_path / "m0" / "1-r1-counterfactual.parquet").unlink()
    assert run(pairs, predict, tmp_path) == 1


def test_collect_raises_on_missing_cell(pairs, predict, tmp_path):
    run(pairs, predict, tmp_path)
    (tmp_path / "m0" / "2-r2-counterfactual.parquet").unlink()
    with pytest.raises(road.RowCountError):
        collect(pairs, tmp_path)


def test_rows_do_not_depend_on_batch_size(pairs, predict, tmp_path):
    run(pairs, predict, tmp_path / "a")
    big = road.RoadSpec(ks=SPEC.ks, sigma=SPEC.sigma, tie_seed=0, batch=256)
    road.score_model(model_id="m0", predict=predict, pairs=pairs, rankings=rankings(pairs),
                     imputations=[CounterfactualImputation(0.01)], noise_seeds=[1, 2], spec=big, out_dir=tmp_path / "b")
    a = pd.concat(pd.read_parquet(p) for p in sorted((tmp_path / "a" / "m0").glob("*.parquet")))
    b = pd.concat(pd.read_parquet(p) for p in sorted((tmp_path / "b" / "m0").glob("*.parquet")))
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_other_spec_in_same_folder_is_refused(pairs, predict, tmp_path):
    run(pairs, predict, tmp_path)
    other = road.RoadSpec(ks=(10, 50), sigma=0.1, tie_seed=0)
    with pytest.raises(road.SpecMismatch):
        road.score_model(model_id="m0", predict=predict, pairs=pairs, rankings=rankings(pairs),
                         imputations=[CounterfactualImputation(0.1)], noise_seeds=[1, 2], spec=other, out_dir=tmp_path)


class _OtherFill:
    label = "other"

    def __call__(self, pair, idx, noise):
        return pair.shortcut.copy()


def test_non_counterfactual_imputation_needs_clearance(pairs, predict, tmp_path):
    with pytest.raises(road.DeltaLockRequired):
        road.score_model(model_id="m0", predict=predict, pairs=pairs, rankings=rankings(pairs),
                         imputations=[_OtherFill()], noise_seeds=[1], spec=SPEC, out_dir=tmp_path)
    with pytest.raises(TypeError):
        DeltaLockClearance(object(), "t", "s")  # cannot be forged by hand


def test_imputation_that_changes_the_kept_region_is_rejected(pairs, predict, tmp_path):
    class Bad(_OtherFill):
        def __call__(self, pair, idx, noise):
            return pair.shortcut + 1.0

    bad = Bad()
    bad.label = "counterfactual"
    with pytest.raises(ValueError, match="kept region"):
        road.score_model(model_id="m0", predict=predict, pairs=pairs, rankings=rankings(pairs),
                         imputations=[bad], noise_seeds=[1], spec=SPEC, out_dir=tmp_path)
