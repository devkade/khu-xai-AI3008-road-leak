"""The delta-lock: what verify checks, which tag each value comes from, and the Step 7 seal."""

import json
import subprocess
import sys

import pytest
from lockworld import build_lock_ready_repo

from roadleak import paths
from roadleak.provenance.lock.read import DeltaLockValues, changed_since_lock
from roadleak.provenance.lock.verify import DeltaLockClearance, verify_delta_lock
from roadleak.provenance.prereg import DeltaLockRequired, load
from roadleak.types import sha_bytes


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_lock_ready_repo(tmp_path_factory.mktemp("locked") / "world", n_pairs=3, step7=True)


def lock_error(fn):
    from roadleak.provenance.lock.schema import LockError

    with pytest.raises(LockError) as e:
        fn()
    return str(e.value)


def test_the_locked_world_passes_verify(world):
    c = verify_delta_lock(world.reg, require_push=False)
    assert isinstance(c, DeltaLockClearance)
    assert c.lock.run == world.reg.name
    assert c.pairs.n_certain == 1 and c.pairs.n_uncertain == 1


def test_a_missing_tag_fails(world):
    sha = world.git("rev-parse", "delta-lock")
    world.git("tag", "-d", "delta-lock")
    try:
        assert "delta-lock" in lock_error(lambda: verify_delta_lock(world.reg, require_push=False))
    finally:
        world.git("tag", "delta-lock", sha)


def test_a_dirty_tree_fails(world):
    (world.repo / "uncommitted.txt").write_text("x")
    try:
        assert "uncommitted" in lock_error(lambda: verify_delta_lock(world.reg, require_push=False))
    finally:
        (world.repo / "uncommitted.txt").unlink()


def test_a_lock_that_differs_from_the_tag_fails(world):
    p = world.reg.dir / paths.LOCK
    original = p.read_bytes()
    p.write_bytes(original + b" ")
    try:
        assert "differs" in lock_error(lambda: verify_delta_lock(world.reg, require_push=False))
    finally:
        p.write_bytes(original)


def test_pairs_edited_after_the_tag_fail(world):
    p = world.reg.dir / paths.PAIRS
    original = p.read_bytes()
    body = json.loads(original)
    body["n_certain"], body["n_uncertain"] = 0, 2
    p.write_bytes((json.dumps(body, indent=2, sort_keys=True) + "\n").encode())
    try:
        assert "pairs.json" in lock_error(lambda: verify_delta_lock(world.reg, require_push=False))
    finally:
        p.write_bytes(original)


def test_code_under_a_locked_path_committed_after_the_tag_fails(world):
    target = world.repo / "src" / "roadleak" / "scoring" / "key.py"
    original = target.read_bytes()
    target.write_bytes(original + b"\n# a change after the lock\n")
    world.git("commit", "-qam", "edit a locked path")
    try:
        assert "locked path" in lock_error(lambda: verify_delta_lock(world.reg, require_push=False))
    finally:
        target.write_bytes(original)
        world.git("commit", "-qam", "restore")


def test_a_change_outside_the_locked_paths_passes_and_is_reported(world):
    note = world.repo / "docs" / "note.md"
    note.parent.mkdir(exist_ok=True)
    note.write_text("analysis prose\n")
    world.git("add", "-A")
    world.git("commit", "-qm", "an unlocked edit")
    verify_delta_lock(world.reg, require_push=False)
    assert any(str(p).endswith("note.md") for p in changed_since_lock(world.clearance, ("docs",)))


def test_values_come_from_their_own_tags(world):
    values = DeltaLockValues(verify_delta_lock(world.reg, require_push=False))
    assert values.summary_range_ks == (20, 40)  # prereg-v2
    assert values["equivalence_bound"] == 0.03  # delta-lock
    assert [m.id for m in values.gate_passed_models] == ["main-0", "main-1", "neg-100"]
    assert values.order_certain_pairs.n_uncertain == 1


def test_a_lock_owned_value_cannot_be_read_from_the_working_copy(world):
    cfg = load(world.repo / paths.PREREG_FILE)
    with pytest.raises(DeltaLockRequired, match="delta-lock"):
        cfg["equivalence_bound"]


def test_the_step7_self_check_matched_quantus(world):
    result = json.loads((world.reg.dir / paths.SELFCHECK).read_bytes())
    assert result["max_gap"] < 1e-9, result


def test_step7_wrote_a_manifest_of_its_shards(world):
    body = json.loads((world.reg.dir / paths.ACTUAL_MANIFEST).read_bytes())
    assert body["kind"] == "actual" and len(body["shards"]) == 3 * 1 * 2 * 3
    for rel, digest in body["shards"].items():
        assert sha_bytes((world.reg.dir / paths.ACTUAL_DIR / rel).read_bytes()) == digest


def test_the_step7_package_cannot_be_imported_from_a_plain_module(tmp_path):
    code = "import roadleak.step7.imputations"
    probe = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path, check=False)
    assert probe.returncode != 0 and "Step 7 code" in probe.stderr


def test_an_imputation_with_a_leaked_part_needs_a_clearance(world):
    from roadleak.imputation import LeakedImputation

    class Outside(LeakedImputation):
        label = "actual-s1"

        def params(self):
            return {}

        def apply(self, pair, region, z_cf):
            return z_cf

    with pytest.raises(DeltaLockRequired, match="step7"):
        Outside(world.clearance)

    class Inside(LeakedImputation):
        label = "actual-s1"

        def params(self):
            return {}

        def apply(self, pair, region, z_cf):
            return z_cf

    Inside.__module__ = "roadleak.step7.imputations"
    with pytest.raises(DeltaLockRequired, match="DeltaLockClearance"):
        Inside(None)


def test_a_clearance_cannot_be_forged():
    from roadleak.provenance.lock.schema import LockError

    with pytest.raises(LockError, match="issued by"):
        DeltaLockClearance("run-001", None, "deadbeef", None, None, False)
