"""The scoring loop: one shard per cell, a content-addressed key, and a manifest that git cannot see."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from roadleak.imputation import CounterfactualImputation, LeakedImputation
from roadleak.provenance.prereg import DeltaLockRequired
from roadleak.provenance.run import Run
from roadleak.scoring.cells import CorruptCell, StaleCell, score_cells
from roadleak.scoring.collect import (
    ManifestError,
    collect,
    verify_manifest,
    write_manifest,
)
from roadleak.scoring.key import AttributionMaps, Model, cell_inputs
from roadleak.types import ModelRole, RoadSpec

SPEC = RoadSpec(ks=(10, 50), sigma=0.01, tie_seed=0, batch=2)


def maps(pairs, seed=0):
    rng = np.random.default_rng(seed)
    return [AttributionMaps("r1", rng.random((len(pairs), 1024))), AttributionMaps("r2", rng.random((len(pairs), 1024)))]


def model(role=ModelRole.MAIN, blob=b"weights-a"):
    def build(b):
        seed = int.from_bytes(hashlib.sha256(b).digest()[:4], "big")
        w = np.random.default_rng(seed).standard_normal((3, 10))

        def predict(batch):
            logits = batch.astype(np.float64).mean((2, 3)) @ w
            e = np.exp(logits - logits.max(1, keepdims=True))
            return (e / e.sum(1, keepdims=True)).astype(np.float32)

        return predict

    return Model.from_checkpoint("m0", role, blob, build)


def score(run, pairs, m, spec=SPEC, maps_=None, seeds=(1, 2), imputation=None):
    return score_cells(
        run, model=m, pairs=pairs, rankings=maps_ or maps(pairs), imputation=imputation or CounterfactualImputation(),
        noise_seeds=list(seeds), spec=spec,
    )


def test_rows_per_cell_and_collect_row_count(run, pairs):
    m = model()
    assert score(run, pairs, m) == 4
    write_manifest(run, "counterfactual")
    df = collect(run, models=[m], pairs=pairs, rankings=maps(pairs), imputations=[CounterfactualImputation()],
                 noise_seeds=[1, 2], spec=SPEC)
    assert len(df) == 4 * len(SPEC.ks) * len(pairs)
    assert set(df.columns) >= {"model_id", "model_role", "noise_seed", "ranking", "imputation", "k", "pair_id", "p_correct", "correct"}
    assert df.p_correct.between(0, 1).all()


def test_a_finished_cell_is_skipped(run, pairs):
    m = model()
    score(run, pairs, m)
    assert score(run, pairs, m) == 0


def test_a_deleted_shard_is_computed_again(run, pairs):
    m = model()
    score(run, pairs, m)
    rel = "scores/counterfactual/m0/1-r1-counterfactual.parquet"
    (run.dir / rel).unlink()
    assert score(run, pairs, m) == 1


def test_collect_refuses_a_deleted_shard(run, pairs):
    m = model()
    score(run, pairs, m)
    write_manifest(run, "counterfactual")
    (run.dir / "scores/counterfactual/m0/2-r2-counterfactual.parquet").unlink()
    with pytest.raises(ManifestError, match="missing"):
        collect(run, models=[m], pairs=pairs, rankings=maps(pairs), imputations=[CounterfactualImputation()],
                noise_seeds=[1, 2], spec=SPEC)


def test_rows_do_not_depend_on_batch_size(tmp_path, pairs, run_repo):
    """The one promise the cell key cannot keep: `batch` is not in it, so a changed batch must not change a number."""
    import shutil


    repo, _ = run_repo
    second = tmp_path / "repo-two"
    shutil.copytree(repo, second)  # a copy keeps its own out/run-001 and the same committed manifest
    runs = [Run(repo, "run-001").preregistered(), Run(second, "run-001").preregistered()]
    for run_dir in runs:
        for stale in (run_dir.dir / "scores").glob("**/*.parquet") if (run_dir.dir / "scores").exists() else []:
            stale.unlink()
    m = model()
    for run_dir, batch in zip(runs, (2, 256), strict=True):
        score_cells(run_dir, model=m, pairs=pairs, rankings=maps(pairs), imputation=CounterfactualImputation(),
                    noise_seeds=[1], spec=RoadSpec(ks=SPEC.ks, sigma=0.01, tie_seed=0, batch=batch))
    rel = "scores/counterfactual/m0/1-r1-counterfactual.parquet"
    a = pd.read_parquet(runs[0].dir / rel)
    b = pd.read_parquet(runs[1].dir / rel)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_the_same_inputs_produce_the_same_key(pairs):
    m, mm = model(), maps(pairs)
    a = cell_inputs(m, mm[0], pairs, SPEC, 1, CounterfactualImputation())
    b = cell_inputs(m, mm[0], pairs, SPEC, 1, CounterfactualImputation())
    assert a == b


def test_new_weights_are_refused_instead_of_reusing_old_shards(run, pairs):
    score(run, pairs, model(blob=b"weights-a"))
    with pytest.raises(StaleCell, match="checkpoint_sha256"):
        score(run, pairs, model(blob=b"weights-b"))


def test_new_attribution_maps_are_refused(run, pairs):
    score(run, pairs, model())
    with pytest.raises(StaleCell, match="maps_sha256"):
        score(run, pairs, model(), maps_=maps(pairs, seed=9))


def test_a_changed_spec_is_refused(run, pairs):
    score(run, pairs, model())
    changed = RoadSpec(ks=SPEC.ks, sigma=0.1, tie_seed=0, batch=2)
    with pytest.raises(StaleCell, match="sigma"):
        score(run, pairs, model(), spec=changed)


def test_an_unreadable_shard_is_corrupt(run, pairs):
    score(run, pairs, model())
    (run.dir / "scores/counterfactual/m0/1-r1-counterfactual.parquet").write_bytes(b"not parquet")
    with pytest.raises(CorruptCell):
        score(run, pairs, model())


def test_the_manifest_covers_every_shard(run, pairs):
    m = model()
    score(run, pairs, m)
    write_manifest(run, "counterfactual")
    assert verify_manifest(run, "counterfactual") == 4


def test_the_manifest_catches_a_tampered_shard(run, pairs):
    m = model()
    score(run, pairs, m)
    write_manifest(run, "counterfactual")
    p = run.dir / "scores/counterfactual/m0/1-r1-counterfactual.parquet"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(ManifestError, match="changed"):
        verify_manifest(run, "counterfactual")


def test_collect_without_a_manifest_says_the_step_did_not_finish(run, pairs):
    score(run, pairs, model())
    with pytest.raises(ManifestError, match="did not finish"):
        collect(run, models=[model()], pairs=pairs, rankings=maps(pairs), imputations=[CounterfactualImputation()],
                noise_seeds=[1, 2], spec=SPEC)


def test_a_leaked_imputation_without_a_clearance_is_refused(run, pairs):
    class Evil(LeakedImputation):
        label = "actual-s1"

        def params(self):
            return {}

        def apply(self, pair, region, z_cf):
            return z_cf

    Evil.__module__ = "roadleak.steps.step7.evil"  # pass the module check so the clearance check is the one under test
    with pytest.raises(DeltaLockRequired, match="DeltaLockClearance"):
        Evil(clearance=None)
    with pytest.raises(DeltaLockRequired, match="DeltaLockClearance"):
        Evil(clearance=object())


def test_only_known_imputation_types_are_scored(run, pairs):
    class Sneaky:
        label = "sneaky"

        def descriptor(self):
            return {"kind": "sneaky"}

        def apply(self, pair, region, z_cf):
            return z_cf

    with pytest.raises(DeltaLockRequired, match="unknown imputation type"):
        score(run, pairs, model(), imputation=Sneaky())


def test_a_clearance_that_is_not_a_clearance_is_refused(run, pairs):
    """`_guard` checks the type itself, before any attribute is read."""
    from roadleak.imputation import LeakedImputation

    class Evil(LeakedImputation):
        label = "actual-s1"

        def params(self):
            return {}

        def apply(self, pair, region, z_cf):
            return z_cf

    Evil.__module__ = "roadleak.steps.step7.evil"
    imputation = Evil.__new__(Evil)
    imputation.lock_commit = "0" * 40
    with pytest.raises(DeltaLockRequired, match="only with a DeltaLockClearance"):
        score_cells(run, model=model(), pairs=pairs, rankings=maps(pairs), imputation=imputation,
                    noise_seeds=[1], spec=SPEC, clearance=object())


def test_the_actual_manifest_carries_the_roles_and_the_analysis_reads_them(run):
    from roadleak.scoring.collect import actual_labels

    labels = {"by_scale": {"0.5": "leak-a", "1": "leak-b"}, "leak_control": "control-x"}
    write_manifest(run, "actual", labels=labels, selfcheck={"max_gap": 0.0, "rows": 1})
    got = actual_labels(run)
    assert dict(got.by_scale) == {0.5: "leak-a", 1.0: "leak-b"} and got.leak_control == "control-x"


def test_an_actual_manifest_without_roles_is_refused(run):
    from roadleak.scoring.collect import ManifestError

    with pytest.raises(ManifestError, match="needs labels"):
        write_manifest(run, "actual")
    with pytest.raises(ManifestError, match="needs labels"):
        write_manifest(run, "actual", labels={"by_scale": {}})
    with pytest.raises(ManifestError, match="selfcheck result"):
        write_manifest(run, "actual", labels={"by_scale": {"1": "x"}, "leak_control": "y"})


def test_the_roles_are_missing_when_step_7_has_not_finished(run):
    from roadleak.scoring.collect import ManifestError, actual_labels

    with pytest.raises(ManifestError, match="did not finish"):
        actual_labels(run)
