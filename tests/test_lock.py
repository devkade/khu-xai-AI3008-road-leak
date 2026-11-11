"""The delta-lock: what verify checks, which tag each value comes from, and the Step 7 seal."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lockworld import build_lock_ready_repo

from roadleak import paths
from roadleak.provenance.lock.read import DeltaLockValues, changed_since_lock
from roadleak.provenance.lock.schema import LockError
from roadleak.provenance.lock.verify import DeltaLockClearance, verify_delta_lock
from roadleak.provenance.prereg import DeltaLockRequired, load
from roadleak.types import erased_region, sha_bytes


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
    from roadleak.provenance.prereg import PreregError

    cfg = load(world.repo / paths.PREREG_FILE)
    with pytest.raises(PreregError, match="delta-lock"):
        cfg["equivalence_bound"]


def test_the_step7_self_check_matched_quantus(world):
    from roadleak.scoring.collect import actual_selfcheck

    result = actual_selfcheck(world.reg)
    assert result["max_gap"] < 1e-9, result


def test_step7_wrote_a_manifest_of_its_shards(world):
    body = json.loads((world.reg.dir / paths.ACTUAL_MANIFEST).read_bytes())
    expected = len(world.models) * len(world.seeds) * len(world.rankings) * 3  # 3 leaked imputations: 0.5, 1, placebo
    assert body["kind"] == "actual" and len(body["shards"]) == expected
    for rel, digest in body["shards"].items():
        assert sha_bytes((world.reg.dir / paths.ACTUAL_DIR / rel).read_bytes()) == digest


def test_the_step7_package_cannot_be_imported_from_a_plain_module(tmp_path):
    code = "import roadleak.steps.step7.imputations"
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

    Inside.__module__ = "roadleak.steps.step7.imputations"
    with pytest.raises(DeltaLockRequired, match="DeltaLockClearance"):
        Inside(None)


def test_a_clearance_cannot_be_forged():
    from roadleak.provenance.lock.schema import LockError

    with pytest.raises(LockError, match="issued by"):
        DeltaLockClearance("run-001", None, "deadbeef", None, None, False)


def test_the_push_check_runs_and_detects_a_moved_tag(world):
    """Step 6's pass condition is "the tag is pushed", so `require_push=True` must be able to fail."""
    assert isinstance(verify_delta_lock(world.reg, require_push=True), DeltaLockClearance)
    world.git("push", "-q", "origin", ":refs/tags/delta-lock")  # the remote loses the tag
    try:
        assert "not pushed" in lock_error(lambda: verify_delta_lock(world.reg, require_push=True))
    finally:
        world.git("push", "-q", "origin", "refs/tags/delta-lock")


def test_a_lock_that_drops_a_path_cannot_pass(world, monkeypatch):
    """A lock.json whose locked_paths list is shorter than paths.LOCKED_PATHS must be refused."""
    from roadleak import paths as paths_module

    monkeypatch.setattr(paths_module, "LOCKED_PATHS", paths_module.LOCKED_PATHS + ("src/roadleak/data.py",))
    message = lock_error(lambda: verify_delta_lock(world.reg, require_push=False))
    assert "locked_paths does not match" in message and "src/roadleak/data.py" in message


def test_step7_refuses_a_subset_of_the_locked_models(world):
    from run_step7 import run_step7

    with pytest.raises(RuntimeError, match="not the locked gate-passed list"):
        run_step7(world.reg, models=[world.models[0]], pairs=world.pairs, rankings=world.rankings,
                  noise_seeds=world.seeds, spec=world.spec, scales=(0.5, 1.0), require_push=False, selfcheck_rows=2)


def test_step7_refuses_numbers_that_differ_from_the_prereg(world):
    from dataclasses import replace

    from run_step7 import run_step7

    with pytest.raises(RuntimeError, match="scales"):
        run_step7(world.reg, models=world.models, pairs=world.pairs, rankings=world.rankings,
                  noise_seeds=world.seeds, spec=world.spec, scales=(1.0,), require_push=False, selfcheck_rows=2)
    with pytest.raises(RuntimeError, match="not the prereg value"):
        run_step7(world.reg, models=world.models, pairs=world.pairs, rankings=world.rankings,
                  noise_seeds=world.seeds, spec=replace(world.spec, sigma=0.02), scales=(0.5, 1.0),
                  require_push=False, selfcheck_rows=2)
    with pytest.raises(RuntimeError, match="noise seeds"):
        run_step7(world.reg, models=world.models, pairs=world.pairs, rankings=world.rankings,
                  noise_seeds=(2,), spec=world.spec, scales=(0.5, 1.0), require_push=False, selfcheck_rows=2)


@pytest.mark.parametrize("path", list(__import__("roadleak.paths", fromlist=["LOCKED_PATHS"]).LOCKED_PATHS))
def test_every_path_the_lock_names_is_actually_locked(world, path):
    """A path that `paths.LOCKED_PATHS` names must fail verify once it changes after the tag."""
    target = world.repo / path
    if target.is_dir():
        candidates = sorted(p for p in target.rglob("*.py"))
        assert candidates, f"{path} holds no python file to change"
        target = candidates[0]
    original = target.read_bytes()
    target.write_bytes(original + b"\n# edited after the lock\n")
    world.git("commit", "-qam", f"edit {path}")
    try:
        assert "locked path" in lock_error(lambda: verify_delta_lock(world.reg, require_push=False))
    finally:
        target.write_bytes(original)
        world.git("commit", "-qam", f"restore {path}")


def test_a_retrained_model_cannot_be_scored_under_the_lock(world):
    from roadleak.imputation import LeakedImputation
    from roadleak.scoring.cells import score_cells
    from roadleak.scoring.key import Model

    class Impl(LeakedImputation):
        label = "actual-s1"

        def params(self):
            return {}

        def apply(self, pair, region, z_cf):
            return z_cf

    Impl.__module__ = "roadleak.steps.step7.impl"
    retrained = Model.from_checkpoint("main-0", world.models[0].role, b"\xffother", lambda b: world.models[0].predict)
    with pytest.raises(DeltaLockRequired, match="checkpoint differs"):
        score_cells(world.reg, model=retrained, pairs=world.pairs, rankings=world.rankings,
                    imputation=Impl(world.clearance), noise_seeds=[2], spec=world.spec,
                    clearance=world.clearance)


def test_the_gate_shortfall_stops_the_lock(world, monkeypatch):
    """`experiment.md` Step 4: too few passing models means going back to Step 4, not locking anyway."""
    from roadleak.provenance.lock.schema import LockError
    from roadleak.provenance.lock.write import select_gate_passed
    from roadleak.provenance.prereg import Prereg

    rows = b"""n_main_models: {value: 2, status: proposal, step: 0}
n_negative_control_models: {value: 1, status: proposal, step: 0}
gate_main_min: {value: 0.8, status: proposal, step: 0}
gate_negative_control_max: {value: 0.1, status: proposal, step: 0}
min_main_pass: {value: 3, status: proposal, step: 0}
min_negative_control_pass: {value: 1, status: proposal, step: 0}
"""
    monkeypatch.setattr(type(world.reg), "prereg_at", lambda self, tag: Prereg.from_bytes(rows, f"tag {tag}"))
    with pytest.raises(LockError, match="gate shortfall"):
        select_gate_passed(world.reg)


def test_an_imputation_built_under_another_lock_is_refused(world):
    """The second wall: an imputation carries the lock commit it was built under, and the scorer compares."""
    from roadleak.provenance.prereg import DeltaLockRequired
    from roadleak.scoring.cells import score_cells
    from roadleak.steps.step7.imputations import ActualImputation

    imputation = ActualImputation(world.clearance, 0.5)
    imputation.lock_commit = "0" * 40  # the same object, pretending it was built under another lock
    with pytest.raises(DeltaLockRequired, match="another lock"):
        score_cells(world.reg, model=world.models[0], pairs=world.pairs, rankings=world.rankings,
                    imputation=imputation, noise_seeds=[2], spec=world.spec, clearance=world.clearance)


def test_a_gate_file_with_fewer_rows_than_the_run_is_refused(world):
    from roadleak.provenance.lock.write import select_gate_passed

    gate = world.reg.dir / paths.GATE
    original = gate.read_bytes()
    rows = [{"id": "main-0", "role": "main", "gate": 0.9, "checkpoint_sha256": "a" * 64}]
    gate.write_bytes((json.dumps(rows, indent=2) + "\n").encode())
    world.git("commit", "-qam", "a gate file with one row")
    try:
        with pytest.raises(LockError, match="1 main rows but prereg-v2 says 2"):
            select_gate_passed(world.reg)
    finally:
        gate.write_bytes(original)
        world.git("commit", "-qam", "restore the gate file")


def test_a_placebo_size_rule_this_code_does_not_implement_is_refused(world, monkeypatch):
    from roadleak.provenance.lock.read import DeltaLockValues
    from roadleak.steps.step7.imputations import PlaceboImputation, PlaceboRuleError

    original = DeltaLockValues.__getitem__
    monkeypatch.setattr(DeltaLockValues, "__getitem__",
                        lambda self, name: {"measure": "something_else"} if name == "placebo_size_rule" else original(self, name))
    with pytest.raises(PlaceboRuleError, match="not implemented"):
        PlaceboImputation(world.clearance)


def test_a_clearance_dies_when_the_tag_moves(world):
    clearance = verify_delta_lock(world.reg, require_push=False)
    sha = world.git("rev-parse", "delta-lock")
    world.git("tag", "-f", "delta-lock", "HEAD~1")
    try:
        with pytest.raises(LockError):
            clearance.recheck()
    finally:
        world.git("tag", "-f", "delta-lock", sha)


def test_an_empty_placebo_leak_is_refused(world, monkeypatch):
    """A placebo with no leaked part cannot be matched to the real one, so it is an error, not a zero ratio."""
    import roadleak.steps.step7.imputations as imp

    # the placebo image equals the clean image, so it leaks nothing, while the real shortcut still leaks
    monkeypatch.setattr(imp, "apply_shortcut", lambda clean, descriptor: clean)
    pair = world.pairs[0]
    with pytest.raises(imp.PlaceboRuleError, match="cannot be matched"):
        imp.PlaceboImputation(world.clearance).apply(pair, erased_region(np.zeros(1024), 5, 0, 0), pair.clean.copy())


def test_a_finished_step7_carries_the_self_check_inside_its_manifest(world):
    body = json.loads((world.reg.dir / paths.ACTUAL_MANIFEST).read_bytes())
    assert body["selfcheck"]["max_gap"] < 1e-9 and body["labels"]["leak_control"]


def test_step7_resumes_after_dying_just_before_its_manifest(tmp_path, monkeypatch):
    """The run dies after the last shard and before the manifest. Only git-ignored shards are on disk, so the same
    command resumes: the delta-lock check passes and the manifest is written (.agents/skills/verify-step7-resume)."""
    import run_step7 as s7

    w = build_lock_ready_repo(tmp_path / "w", n_pairs=3, step7=False)
    kw = {"models": w.models, "pairs": w.pairs, "rankings": w.rankings, "noise_seeds": w.seeds, "spec": w.spec,
          "scales": (0.5, 1.0), "require_push": False, "selfcheck_rows": 2}

    def die(*_args, **_kwargs):
        raise KeyboardInterrupt("dies before the manifest")

    with monkeypatch.context() as m:
        m.setattr(s7, "write_manifest", die)
        with pytest.raises(KeyboardInterrupt):
            s7.run_step7(w.reg, **kw)
    assert w.git("status", "--porcelain") == ""
    assert s7.run_step7(w.reg, **kw)["cells"] == 0  # every shard was already there
    assert (w.reg.dir / paths.ACTUAL_MANIFEST).exists()

def test_step7_refuses_changed_maps_before_writing_actual_scores(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from roadleak.scoring.cells import StaleCell
    from roadleak.scoring.key import AttributionMaps
    from run_step7 import run_step7

    w = build_lock_ready_repo(tmp_path / "changed-maps", step7=False, n_pairs=2)
    maps = w.rankings[0].maps.copy()
    maps[0, 0] += 1
    with pytest.raises(StaleCell):
        run_step7(w.reg, models=w.models, pairs=w.pairs, rankings=[AttributionMaps(w.rankings[0].name, maps)],
                  noise_seeds=w.seeds, spec=w.spec, scales=(0.5, 1), require_push=False, selfcheck_rows=1)
    assert not (w.reg.dir / paths.ACTUAL_DIR).exists()


def test_step7_accepts_each_models_own_locked_maps(tmp_path):
    w = build_lock_ready_repo(tmp_path / "per-model", n_pairs=2, per_model_maps=True)
    import pandas as pd

    verify_delta_lock(w.reg, require_push=False)
    scores = pd.concat([pd.read_parquet(p) for p in (w.reg.dir / paths.ACTUAL_DIR).rglob("*.parquet")])
    from roadleak.imputation import CounterfactualImputation
    from roadleak.scoring.collect import collect

    cf = collect(w.reg, models=w.models, pairs=w.pairs, rankings=w.rankings,
                 imputations=[CounterfactualImputation()], noise_seeds=w.seeds, spec=w.spec)
    assert len(cf) == len(w.models) * len(w.seeds) * 2 * len(w.spec.ks) * len(w.pairs)
    for model in w.models:
        rows = scores[scores.model_id == model.id]
        assert set(rows.ranking) == {r.name for r in w.rankings[model.id]}
    assert w.reg.exists(paths.ACTUAL_MANIFEST)


def test_run_scoped_lock_passes_tagged_verifier(tmp_path):
    w = build_lock_ready_repo(tmp_path / "scoped", n_pairs=2, step7=False, scoped_tags=True)
    assert w.reg.tag_ref("delta-lock") == "runs/run-001/delta-lock"
    verify_delta_lock(w.reg, require_push=True)
    # A later, not-yet-locked run must not be attributed to the older lock tag.
    from lockworld import tag_prereg_v1, write_dataset_manifest

    from roadleak.provenance.run import Run

    later = Run.new(w.repo, scoped_tags=True)
    tag_prereg_v1(w.repo, write_dataset_manifest(later, {0: "a" * 64}), run_name=later.name)
    script = Path(__file__).resolve().parents[1] / "scripts/verify_delta_lock_from_tag.py"
    result = subprocess.run([sys.executable, str(script)], cwd=w.repo, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "runs/run-001/delta-lock" in result.stdout
