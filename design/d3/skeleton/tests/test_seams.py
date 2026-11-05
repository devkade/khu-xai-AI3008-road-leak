"""Tests for the three seams. Run with: PYTHONPATH=/tmp/rd/design-D3/skeleton:/tmp/rd/design-D3 uv run pytest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, "/tmp/rd/design-D3")
sys.path.insert(0, "/tmp/rd/design-D3/skeleton")

from toy_lib import build_lock_ready_repo  # noqa: E402

from roadleak_d import paths  # noqa: E402
from roadleak_d.imputation import CounterfactualImputation, identity_gap, leaked_part_size  # noqa: E402
from roadleak_d.provenance.lock.read import DeltaLockValues  # noqa: E402
from roadleak_d.provenance.lock.schema import LockError, LockFile, OrderCertainPairs  # noqa: E402
from roadleak_d.provenance.lock.verify import DeltaLockClearance, verify_delta_lock  # noqa: E402
from roadleak_d.provenance.prereg import DeltaLockRequired, Prereg, Undecided, WrongSourceTag  # noqa: E402
from roadleak_d.provenance.run import Immutable  # noqa: E402
from roadleak_d.scoring.cells import StaleCell, score_cells  # noqa: E402
from roadleak_d.scoring.collect import ManifestError, verify_manifest  # noqa: E402
from roadleak_d.types import ProvenanceError, erased_region, load_image_pairs, sha_array  # noqa: E402

TMP = Path("/tmp/rd/design-D3/scratch-repo/tests")


@pytest.fixture(scope="module")
def world():
    return build_lock_ready_repo(TMP / "world")


# ---------- S1 눈가림(delta-lock) and provenance ----------

def test_image_pair_cannot_be_built_by_hand(world):
    from roadleak_d.types import ImagePair

    p = world.pairs[0]
    with pytest.raises(ProvenanceError):
        ImagePair(p.id, p.label, p.clean, p.shortcut, p.clean_record_sha256, p.manifest_sha256, p.descriptor)


def test_shortcut_image_cannot_pose_as_a_clean_image(world):
    """Against the committed dataset manifest, a shortcut image is not a dataset record."""
    p = world.pairs[0]
    with pytest.raises(ProvenanceError):
        load_image_pairs({p.id: (p.label, p.shortcut)}, world.reg.dataset_manifest(), p.descriptor)
    assert sha_array(p.clean) == world.reg.dataset_manifest()[p.id]


def test_loader_refuses_a_caller_supplied_manifest(world):
    """Fix 2: the manifest is not an argument a caller can invent; only Run.dataset_manifest() issues one."""
    p = world.pairs[0]
    with pytest.raises(ProvenanceError):
        load_image_pairs({p.id: (p.label, p.shortcut)}, {p.id: sha_array(p.shortcut)}, p.descriptor)  # type: ignore[arg-type]


def test_scorer_refuses_a_pair_from_another_manifest(world):
    """Fix 2: the scorer fetches the committed manifest itself and re-derives every claim in the pair."""
    from roadleak_d.types import ImagePair

    p = world.pairs[0]
    forged = ImagePair.__new__(ImagePair)
    for name, value in (("id", p.id), ("label", p.label), ("clean", p.shortcut), ("shortcut", p.shortcut),
                        ("clean_record_sha256", sha_array(p.shortcut)), ("manifest_sha256", p.manifest_sha256),
                        ("descriptor", p.descriptor)):
        object.__setattr__(forged, name, value)
    with pytest.raises(ProvenanceError):
        world.reg.dataset_manifest().require(forged)


def test_leaked_imputation_needs_a_clearance(world):
    sys.path.insert(0, str(world.repo / "src"))
    from run_step7 import ActualImputation

    with pytest.raises(DeltaLockRequired):
        ActualImputation(None, 1.0)  # type: ignore[arg-type]


def test_leaked_imputation_subclass_outside_step7_is_refused(world):
    from roadleak_d.imputation import LeakedImputation

    class Evil(LeakedImputation):
        label = "evil"

        def params(self):
            return {}

        def apply(self, pair, region, z_cf):
            return z_cf

    with pytest.raises(DeltaLockRequired):
        Evil(world.clearance)


def test_step7_import_gate():
    """In a fresh process, a module that is not run_step7 cannot import step7. Run as a subprocess because the
    gate only sees the FIRST import and this test session has already imported step7 through run_step7."""
    import subprocess

    r = subprocess.run([sys.executable, "-c", "import roadleak_d.step7.imputations"],
                       capture_output=True, text=True, env={"PYTHONPATH": "/tmp/rd/design-D3/skeleton", "PATH": "/usr/bin:/bin"})
    assert r.returncode != 0 and "may not import it" in r.stderr


# ---------- S2 resumable scoring ----------

def test_resume_skips_finished_cells(world):
    n = score_cells(world.reg, model=world.models[0], pairs=world.pairs, rankings=world.rankings,
                    imputation=CounterfactualImputation(), noise_seeds=(2,), spec=world.spec)
    assert n == 0


@pytest.mark.parametrize("what", ["checkpoint", "maps", "sigma", "tie_seed", "ks"])
def test_stale_cell_on_any_changed_input(world, what):
    kw = world.score_kwargs(what)
    with pytest.raises(StaleCell):
        score_cells(imputation=CounterfactualImputation(), **kw)


def test_changed_pixels_are_refused_before_the_cell_key(world):
    """Fix 2 moved this wall earlier: other pixels are not in the committed manifest, so no pair is issued."""
    with pytest.raises(ProvenanceError):
        score_cells(imputation=CounterfactualImputation(), **world.score_kwargs("pixels"))


def test_changed_pixels_still_change_the_cell_key(world):
    """The key itself still sees the pixels, which the wall above now hides from the scoring path."""
    from roadleak_d.scoring.key import cell_inputs

    p = world.pairs[0]
    other = list(world.pairs)
    other[0] = p.__class__.__new__(p.__class__)
    for name in ("id", "label", "clean", "shortcut", "clean_record_sha256", "manifest_sha256", "descriptor"):
        object.__setattr__(other[0], name, getattr(p, name))
    object.__setattr__(other[0], "clean_record_sha256", "0" * 64)
    args = dict(model=world.models[0], maps=world.rankings[0], spec=world.spec, noise_seed=2,
                imputation=CounterfactualImputation())
    assert cell_inputs(pairs=world.pairs, **args) != cell_inputs(pairs=other, **args)


def test_interrupted_step7_resumes_with_a_clean_tree(world):
    """D1: parquet shards are git-ignored, so an interrupted Step 7 leaves a clean tree and verify passes."""
    assert world.git("status", "--porcelain") == ""
    assert verify_delta_lock(world.reg, require_push=True).lock_commit == world.clearance.lock_commit
    assert (world.reg.dir / paths.ACTUAL_DIR).exists()


def test_manifest_catches_a_missing_shard(world):
    before = verify_manifest(world.reg, "actual")
    victim = next((world.reg.dir / paths.ACTUAL_DIR).rglob("*.parquet"))
    data = victim.read_bytes()
    victim.unlink()
    try:
        with pytest.raises(ManifestError):
            verify_manifest(world.reg, "actual")
    finally:
        victim.write_bytes(data)
    assert verify_manifest(world.reg, "actual") == before


# ---------- S3 lock ----------

def test_clearance_cannot_be_forged(world):
    with pytest.raises(LockError):
        DeltaLockClearance(world.reg.name, world.reg.repo, "x", world.clearance.lock, world.clearance.pairs, False)


def test_lock_values_come_from_their_tags(world):
    v = DeltaLockValues(world.clearance)
    assert v["equivalence_bound"] == 0.03
    assert v.summary_range_ks == (20, 40)
    assert v.order_certain_pairs.n_uncertain == 1


def test_prereg_refuses_lock_owned_values(world):
    p = world.reg.prereg_at(paths.PREREG_V2_TAG)
    with pytest.raises(DeltaLockRequired):
        p["equivalence_bound"]


def test_summary_range_only_from_prereg_v2(world):
    p = world.reg.prereg_at(paths.PREREG_V1_TAG)
    with pytest.raises(WrongSourceTag):
        p["summary_range_ks"]


def test_undecided_value_raises(world):
    with pytest.raises(Undecided):
        world.reg.order_certain_min_n()


def test_lock_schema_rejects_unknown_keys(world):
    d = json.loads(world.reg.read(paths.LOCK))
    d["extra"] = 1
    with pytest.raises(LockError):
        LockFile.from_bytes(json.dumps(d).encode())


def test_pairs_keep_uncertain_rows(world):
    pairs = OrderCertainPairs.from_bytes(world.reg.read(paths.PAIRS))
    assert (pairs.n_certain, pairs.n_uncertain) == (1, 1)


def test_write_once(world):
    with pytest.raises(Immutable):
        world.reg.write_once(paths.LOCK, b"{}")


# ---------- numbers ----------

def test_identity_gap_and_leaked_size(world):
    p = world.pairs[0]
    region = erased_region(world.rankings[0].maps[0], 5, world.spec.tie_seed, p.id)
    assert identity_gap(p, region) < 1e-9
    assert leaked_part_size(p, region, world.spec.sigma) > 0


def test_both_imputations_share_one_epsilon(world):
    """The loop draws epsilon once and hands the finished z_cf to the imputation, so it cannot draw another."""
    from roadleak_d.imputation import counterfactual_imputation
    from roadleak_d.types import draw_stored_noise

    p = world.pairs[0]
    region = erased_region(world.rankings[0].maps[0], 5, world.spec.tie_seed, p.id)
    noise = draw_stored_noise(2, p.id, 5, 3, len(region.idx))
    z_cf = counterfactual_imputation(p, region, noise, world.spec.sigma)
    sys.path.insert(0, str(world.repo / "src"))
    from run_step7 import ActualImputation

    z_act = ActualImputation(world.clearance, 1.0).apply(p, region, z_cf)
    c = p.clean.shape[0]
    leaked = (z_act - z_cf).reshape(c, -1)
    assert z_cf.dtype == z_act.dtype == np.float64
    assert np.count_nonzero(leaked[:, [i for i in range(leaked.shape[1]) if i not in set(region.idx.tolist())]]) == 0
