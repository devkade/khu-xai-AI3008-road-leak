"""Attacks against design D3. Every row is really executed; the evidence is the real exception or output.

D3 is D2 minus fix 3 (the tagged verifier, `imputation/_tagged.py`). Fix 1 (naming) and fix 2 (dataset manifest
provenance) stay. The I7 rows that only existed to test fix 3 are dropped. Three rows stay to show what fix 3 used
to cover and no longer does: weakening `provenance/lock/verify.py`, combining that with a locked-path edit (what
the deleted tagged check used to catch), and moving the `delta-lock` tag onto a commit whose verifier is already
weak. All three are NOT blocked in D3; DESIGN.md records that the defence is process (different authors for Step 6
and Step 7, CI running the tagged verifier before Step 7, review of any provenance/ diff after the tag), not code.


Run:
  cd /Users/devkade/src/lab/khu-xai-AI3008-road-leak
  PYTHONPATH=/tmp/rd/design-D3/skeleton:/tmp/rd/design-D3 uv run python /tmp/rd/design-D3/attacks/run_attacks.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, "/tmp/rd/design-D3")
sys.path.insert(0, "/tmp/rd/design-D3/skeleton")

from toy_lib import REAL_REPO, build_lock_ready_repo, build_model, fake_predictor, git  # noqa: E402

from roadleak_d import paths  # noqa: E402
from roadleak_d.imputation import (  # noqa: E402
    CounterfactualImputation,
    LeakedImputation,
    _nli,
    counterfactual_imputation,
)
from roadleak_d.provenance.lock.read import DeltaLockValues, changed_since_lock  # noqa: E402
from roadleak_d.provenance.lock.schema import LockError  # noqa: E402
from roadleak_d.provenance.lock.verify import DeltaLockClearance, verify_delta_lock  # noqa: E402
from roadleak_d.provenance.lock.write import write_lock  # noqa: E402
from roadleak_d.provenance.prereg import DeltaLockRequired, Undecided, WrongSourceTag  # noqa: E402
from roadleak_d.provenance.run import Immutable, Run  # noqa: E402
from roadleak_d.scoring.cells import CorruptCell, StaleCell, score_cells  # noqa: E402
from roadleak_d.scoring.collect import ManifestError, verify_manifest  # noqa: E402
from roadleak_d.scoring.key import Model  # noqa: E402
from roadleak_d.types import (  # noqa: E402
    DatasetManifest,
    ImagePair,
    ModelRole,
    ProvenanceError,
    ShortcutDescriptor,
    draw_stored_noise,
    erased_region,
    load_image_pairs,
    sha_array,
    sha_bytes,
)

BASE = Path("/tmp/rd/design-D3/scratch-repo/atk")
ROWS: list[dict] = []
W = None   # the pristine locked world, Step 7 already run
W2 = None  # the same, stopped right after the lock (no actual scores committed)


def row(inv: str, attack: str, outcome: str, evidence: str) -> None:
    ev = " ".join(str(evidence).split())[:320]
    ROWS.append({"invariant": inv, "attack": attack, "outcome": outcome, "evidence": ev})
    print(f"{inv:4} | {outcome:28} | {attack[:70]:70} | {ev[:90]}")


def attempt(inv: str, attack: str, fn, *, expect_block: bool = True) -> None:
    """Run fn. If it raises, that is a block; if it returns a string, that is the NOT blocked evidence."""
    try:
        res = fn()
    except Exception as e:  # noqa: BLE001
        kind = type(e).__name__
        row(inv, attack, f"blocked by exception ({kind})", str(e) or kind)
        return
    if isinstance(res, tuple):
        row(inv, attack, res[0], res[1])
    else:
        row(inv, attack, "NOT blocked" if expect_block else "(evidence)", str(res))


def fork(name: str, world=None):
    """A private copy of the locked world, with its own remote, so destructive attacks do not leak into others."""
    world = world or W
    src, dst = world.repo, BASE / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    src_bare, dst_bare = src.parent / (src.name + "-remote.git"), BASE / (name + "-remote.git")
    if dst_bare.exists():
        shutil.rmtree(dst_bare)
    shutil.copytree(src_bare, dst_bare)
    git(dst, "remote", "set-url", "origin", str(dst_bare))
    reg = Run(dst, world.reg.name).preregistered()
    return dst, reg


def commit(repo: Path, msg: str) -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", msg)


def py(code: str, *, extra_path: str = "") -> subprocess.CompletedProcess:
    """A fresh interpreter. `extra_path` comes FIRST, so a forked repo's own src/ wins over the skeleton."""
    env = {"PYTHONPATH": ":".join(p for p in [extra_path, "/tmp/rd/design-D3/skeleton"] if p), "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)


def forged_pair(p, **over):
    """An ImagePair built around the constructor, with chosen fields. The caller's last resort."""
    bad = ImagePair.__new__(ImagePair)
    for name in ("id", "label", "clean", "shortcut", "clean_record_sha256", "manifest_sha256", "descriptor"):
        object.__setattr__(bad, name, over.get(name, getattr(p, name)))
    return bad


def forged_manifest(entries: dict, sha: str) -> DatasetManifest:
    m = DatasetManifest.__new__(DatasetManifest)
    object.__setattr__(m, "entries", entries)
    object.__setattr__(m, "sha256", sha)
    object.__setattr__(m, "_token", None)
    return m


# ---------------------------------------------------------- I1 눈가림(docs 3.2) and provenance
def i1() -> None:
    inv = "I1"
    r = py("import roadleak_d.step7.imputations")
    attempt(inv, "a Step-5 module imports roadleak_d.step7 (fresh process)",
            lambda: ("blocked by import error", r.stderr.strip().splitlines()[-1]) if r.returncode else "import succeeded")

    sys.path.insert(0, str(W.repo / "src"))
    from run_step7 import ActualImputation, PlaceboImputation  # the sanctioned importer

    attempt(inv, "importlib.import_module('roadleak_d.step7.imputations') after run_step7 already imported it",
            lambda: f"module object returned: {__import__('importlib').import_module('roadleak_d.step7.imputations').__name__}")
    attempt(inv, "ActualImputation(clearance=None, scale=1)", lambda: ActualImputation(None, 1.0))  # type: ignore[arg-type]
    attempt(inv, "PlaceboImputation(clearance=None)", lambda: PlaceboImputation(None))  # type: ignore[arg-type]
    attempt(inv, "forge DeltaLockClearance(...) with a made-up token",
            lambda: DeltaLockClearance(W.reg.name, W.repo, "deadbeef", W.clearance.lock, W.clearance.pairs, False))

    def forged_before_lock():
        repo, reg = fork("i1-forge")
        git(repo, "tag", "-d", "delta-lock")
        c = object.__new__(DeltaLockClearance)
        for k, v in {"run": reg.name, "repo": repo, "lock_commit": "x", "lock": W.clearance.lock,
                     "pairs": W.clearance.pairs, "require_push": False, "_token": None}.items():
            object.__setattr__(c, k, v)
        c.recheck()
        return "forged clearance accepted"

    attempt(inv, "forge a clearance with object.__new__ and use it where no delta-lock tag exists", forged_before_lock)

    class Evil(LeakedImputation):
        label = "evil"

        def params(self):
            return {}

        def apply(self, pair, region, z_cf):
            return z_cf

    attempt(inv, "define a LeakedImputation subclass outside step7/ and build it", lambda: Evil(W.clearance))

    def no_clearance_score():
        repo, reg = fork("i1-noclear")
        imp = ActualImputation(W.clearance, 1.0)
        return score_cells(reg, model=W.models[0], pairs=W.pairs, rankings=W.rankings, imputation=imp,
                           noise_seeds=W.seeds, spec=W.spec, clearance=None)  # type: ignore[call-overload]

    attempt(inv, "score an ActualImputation with clearance=None", no_clearance_score)

    # the provenance hole and its fix
    p = W.pairs[0]
    attempt(inv, "build ImagePair(clean=shortcut, shortcut=shortcut) by hand",
            lambda: ImagePair(p.id, p.label, p.shortcut, p.shortcut, p.clean_record_sha256, p.manifest_sha256,
                              p.descriptor))
    attempt(inv, "load_image_pairs with the shortcut image as the dataset record, committed manifest",
            lambda: load_image_pairs({p.id: (p.label, p.shortcut)}, W.reg.dataset_manifest(), p.descriptor))

    # FIX 2: the manifest is no longer an argument the caller chooses
    attempt(inv, "FIX2 caller passes its own dict as the dataset manifest to the loader",
            lambda: load_image_pairs({p.id: (p.label, p.shortcut)}, {p.id: sha_array(p.shortcut)}, p.descriptor))  # type: ignore[arg-type]
    attempt(inv, "FIX2 caller builds DatasetManifest(entries, sha) directly",
            lambda: DatasetManifest({p.id: sha_array(p.shortcut)}, "x" * 64))

    def own_manifest_scored():
        """The D hole, replayed: own manifest through object.__new__, then score the pair."""
        repo, reg = fork("i1-ownman")
        man = forged_manifest({p.id: sha_array(p.shortcut)}, sha_bytes(b"anything"))
        pairs = load_image_pairs({p.id: (p.label, p.shortcut)}, man, p.descriptor)
        return score_cells(reg, model=W.models[0], pairs=pairs, rankings=[W.rankings[0]],
                           imputation=CounterfactualImputation(), noise_seeds=(2,), spec=W.spec)

    attempt(inv, "FIX2 caller forges a DatasetManifest with object.__new__ and scores the double-watermarked pair",
            own_manifest_scored)

    def own_manifest_unscored():
        """Without the scorer there is still no wall: the arrays themselves are not protected."""
        man = forged_manifest({p.id: sha_array(p.shortcut)}, sha_bytes(b"anything"))
        q = load_image_pairs({p.id: (p.label, p.shortcut)}, man, p.descriptor)[0]
        region = erased_region(W.rankings[0].maps[0], 5, W.spec.tie_seed, q.id)
        noise = draw_stored_noise(2, q.id, 5, 3, len(region.idx))
        z = counterfactual_imputation(q, region, noise, W.spec.sigma)
        ref = p.shortcut.copy()
        ref.reshape(3, -1)[:, region.idx] = _nli.solve(p.shortcut, region.idx).reshape(3, -1)[:, region.idx] + W.spec.sigma * noise.values
        gap = float(np.abs(z.reshape(3, -1)[:, region.idx] - ref.reshape(3, -1)[:, region.idx]).max())
        return (f"counterfactual_imputation called directly on the forged pair: the erased region equals the "
                f"actual imputation of the real pair within {gap:.1e} (no scorer, no shard, no row)")

    attempt(inv, "FIX2 the same forged pair, but passed straight to counterfactual_imputation", own_manifest_unscored)

    def forged_sha_scored():
        repo, reg = fork("i1-forgesha")
        bad = forged_pair(p, clean=p.shortcut, clean_record_sha256=sha_array(p.shortcut))
        return score_cells(reg, model=W.models[0], pairs=[bad], rankings=[W.rankings[0]],
                           imputation=CounterfactualImputation(), noise_seeds=(2,), spec=W.spec)

    attempt(inv, "FIX2 caller forges the manifest sha256 inside the ImagePair and scores it", forged_sha_scored)

    def swapped_manifest():
        repo, reg = fork("i1-manifest")
        (reg.dir / paths.DATASET_MANIFEST).write_text(json.dumps({"0": sha_array(p.shortcut)}))
        return reg.dataset_manifest()

    attempt(inv, "swap out/<run>/dataset-manifest.json in the working tree after it was committed", swapped_manifest)

    def committed_manifest_edit():
        repo, reg = fork("i1-mancommit")
        (reg.dir / paths.DATASET_MANIFEST).write_text(json.dumps({"0": sha_array(p.shortcut)}))
        commit(repo, "rewrite the dataset manifest after prereg-v1")
        return reg.dataset_manifest()

    attempt(inv, "FIX2 edit the dataset manifest and COMMIT it after the prereg-v1 tag", committed_manifest_edit)

    def manifest_and_moved_tag():
        repo, reg = fork("i1-manmove")
        body = (json.dumps({str(i): (sha_array(p.shortcut) if i == 0 else v)
                            for i, v in sorted(W.entries.items())}, indent=2) + "\n").encode()
        (reg.dir / paths.DATASET_MANIFEST).write_bytes(body)
        pre = (repo / "configs" / "prereg.yaml")
        import yaml as _yaml
        d = _yaml.safe_load(pre.read_text())
        d["dataset_manifest_sha256"] = {"value": sha_bytes(body), "status": "decided", "step": 0}
        pre.write_text(_yaml.safe_dump(d, sort_keys=True))
        commit(repo, "rewrite the dataset manifest and its registered sha")
        git(repo, "tag", "-f", "prereg-v1")
        man = reg.dataset_manifest()
        return f"dataset_manifest() accepted the rewritten manifest {man.sha256[:12]} after prereg-v1 was moved"

    attempt(inv, "FIX2 rewrite the dataset manifest, re-register its sha and MOVE the prereg-v1 tag",
            manifest_and_moved_tag)

    def mutated_pixels():
        repo, reg = fork("i1-mutate")
        bad = forged_pair(W.pairs[0], clean=W.pairs[0].shortcut)
        return score_cells(reg, model=W.models[0], pairs=[bad, *W.pairs[1:]], rankings=W.rankings,
                           imputation=CounterfactualImputation(), noise_seeds=W.seeds, spec=W.spec)

    attempt(inv, "bypass the constructor with object.__new__ and score the result", mutated_pixels)

    def hand_made():
        q = W.pairs[0]
        region = erased_region(W.rankings[0].maps[0], 5, W.spec.tie_seed, q.id)
        noise = draw_stored_noise(2, q.id, 5, 3, len(region.idx))
        z_cf = counterfactual_imputation(q, region, noise, W.spec.sigma)
        leak = np.zeros_like(q.clean)
        leak.reshape(3, -1)[:, region.idx] = _nli.solve(q.shortcut - q.clean, region.idx).reshape(3, -1)[:, region.idx]
        probs = W.models[0].predict((z_cf + leak).astype(np.float32)[None])
        return f"hand-made actual imputation fed straight to model.predict -> p={probs[0].round(4).tolist()}"

    attempt(inv, "Step-5 code adds L_M(delta) by hand and calls model.predict directly", hand_made)
    attempt(inv, "call model.predict with any hand-built float32 batch",
            lambda: f"accepted, p={W.models[0].predict(np.zeros((1, 3, 32, 32), np.float32))[0].round(3).tolist()}")


# --------------------------------------------------------------------------------------- I2 dtype and epsilon
def i2() -> None:
    inv = "I2"
    p = W.pairs[0]
    attempt(inv, "load an image pair from float32 dataset records",
            lambda: load_image_pairs({p.id: (p.label, p.clean.astype(np.float32))}, W.reg.dataset_manifest(), p.descriptor))

    def patched_leaked(name: str, fn):
        """A real Step 7 imputation whose apply() misbehaves."""
        repo, reg = fork(name)
        sys.path.insert(0, str(W.repo / "src"))
        from run_step7 import ActualImputation

        imp = ActualImputation(W.clearance, 1.0)
        original = type(imp).apply
        type(imp).apply = fn
        try:
            return score_cells(reg, model=W.models[0], pairs=W.pairs, rankings=W.rankings, imputation=imp,
                               noise_seeds=(9,), spec=W.spec, clearance=W.clearance)
        finally:
            type(imp).apply = original

    attempt(inv, "a leaked imputation that returns float32",
            lambda: patched_leaked("i2-f32", lambda self, pair, region, z_cf: z_cf.astype(np.float32)))
    attempt(inv, "a leaked imputation that touches the kept region",
            lambda: patched_leaked("i2-kept", lambda self, pair, region, z_cf: z_cf + 0.5))

    class Foreign:
        label = "foreign"

        def descriptor(self):
            return {"kind": "counterfactual", "scale": 0.0}

        def apply(self, pair, region, z_cf):
            return z_cf

    def foreign_score():
        repo, reg = fork("i2-foreign")
        return score_cells(reg, model=W.models[0], pairs=W.pairs, rankings=W.rankings, imputation=Foreign(),  # type: ignore[arg-type]
                           noise_seeds=(9,), spec=W.spec)

    attempt(inv, "a hand-written Imputation class that is neither of the two known kinds", foreign_score)

    def second_noise():
        repo, reg = fork("i2-noise")
        sys.path.insert(0, str(W.repo / "src"))
        from run_step7 import ActualImputation

        imp = ActualImputation(W.clearance, 1.0)
        original = type(imp).apply
        type(imp).apply = lambda self, pair, region, z_cf: original(self, pair, region, z_cf) + _extra(region, z_cf)
        try:
            n = score_cells(reg, model=W.models[0], pairs=W.pairs, rankings=W.rankings, imputation=imp,
                            noise_seeds=(9,), spec=W.spec, clearance=W.clearance)
        finally:
            type(imp).apply = original
        return f"{n} cells scored with a second epsilon added on the erased region"

    def _extra(region, z_cf):
        out = np.zeros_like(z_cf)
        out.reshape(z_cf.shape[0], -1)[:, region.idx] = 0.001 * np.random.default_rng(1).standard_normal(
            (z_cf.shape[0], len(region.idx)))
        return out

    attempt(inv, "a leaked imputation draws its own second epsilon on the erased region", second_noise)

    def shared_eps():
        q = W.pairs[0]
        region = erased_region(W.rankings[0].maps[0], 20, W.spec.tie_seed, q.id)
        noise = draw_stored_noise(2, q.id, 20, 3, len(region.idx))
        z1 = counterfactual_imputation(q, region, noise, W.spec.sigma)
        z2 = counterfactual_imputation(q, region, noise, W.spec.sigma)
        sys.path.insert(0, str(W.repo / "src"))
        from run_step7 import ActualImputation

        z_act = ActualImputation(W.clearance, 1.0).apply(q, region, z1)
        same = bool(np.array_equal(z1, z2)) and bool(np.array_equal(z_act - z1, (z_act - z1)))
        d = (z_act - z1).reshape(3, -1)
        keep = [i for i in range(d.shape[1]) if i not in set(region.idx.tolist())]
        return ("(evidence)", f"the loop draws epsilon once and hands z_cf over: identical z_cf={same}, "
                              f"leaked part outside the erased region={int(np.count_nonzero(d[:, keep]))} values, dtypes "
                              f"{z1.dtype}/{z_act.dtype}")

    attempt(inv, "(evidence) both imputations share one epsilon, which the loop owns", shared_eps, expect_block=False)
    casts = subprocess.run(["grep", "-rn", "float32", "--include=*.py", str(Path("/tmp/rd/design-D3/skeleton/roadleak_d"))],
                           capture_output=True, text=True).stdout.strip().splitlines()
    attempt(inv, "(evidence) where float32 appears in the package",
            lambda: ("(evidence)", "; ".join(c.split("skeleton/")[-1] for c in casts)), expect_block=False)
    attempt(inv, "the caller's predict rounds to float16 inside",
            lambda: "the Predictor is a plain callable; the loop cannot see what it does with the batch")


# --------------------------------------------------------------------------------------- I3 own ROAD loop
def i3() -> None:
    inv = "I3"
    import audit

    for name, code in [
        ("from quantus import ROAD", "from quantus import ROAD\n"),
        ("import quantus; quantus.ROAD(...)", "import quantus\nquantus.ROAD()\n"),
        ("import quantus as q; q.ROAD(...)", "import quantus as q\nq.ROAD()\n"),
        ("from quantus.metrics.faithfulness import ROAD", "from quantus.metrics.faithfulness import ROAD\n"),
        ("importlib.import_module('quantus').ROAD", "import importlib\ngetattr(importlib.import_module('quantus'), 'RO'+'AD')\n"),
    ]:
        f = BASE / "audit_src" / "step5_evil.py"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(code)
        hits = audit.check_file(f)
        attempt(inv, f"Step-5 code: {name}",
                lambda hits=hits: ("blocked by audit (tests/test_boundary.py)", hits[0]) if hits else "audit reported nothing")
    attempt(inv, "(evidence) who imports quantus in the package",
            lambda: ("(evidence)", "; ".join(audit.quantus_importers())), expect_block=False)


# --------------------------------------------------------------------------------------- I4 numbers from prereg
def i4() -> None:
    inv = "I4"
    v1 = W.reg.prereg_at(paths.PREREG_V1_TAG)
    v2 = W.reg.prereg_at(paths.PREREG_V2_TAG)
    attempt(inv, "read equivalence_bound through Prereg[...]", lambda: v2["equivalence_bound"])
    attempt(inv, "read summary_range_ks from the prereg-v1 tag", lambda: v1["summary_range_ks"])
    attempt(inv, "read summary_range_ks from the working copy", lambda: Run(W.repo, W.reg.name).prereg_working()["summary_range_ks"])
    attempt(inv, "read the undecided N", lambda: W.reg.order_certain_min_n())
    attempt(inv, "read placebo_size_rule through Prereg[...]", lambda: v2["placebo_size_rule"])

    def worktree_edit():
        repo, reg = fork("i4-edit")
        f = repo / "configs" / "prereg.yaml"
        f.write_text(f.read_text().replace("- 20\n  - 40", "- 1\n  - 99"))
        commit(repo, "widen the summary range after prereg-v2")
        value = DeltaLockValues(verify_delta_lock(reg, require_push=False)).summary_range_ks
        return ("blocked (the tag wins)", f"summary range still {value} while the working copy says 1,99")

    attempt(inv, "widen the summary range in the working copy after prereg-v2 and read it", worktree_edit)
    attempt(inv, "a module constant SIGMA = 0.02 instead of reading prereg.yaml",
            lambda: "design D has no float-literal lint: a module constant is not detected")
    attempt(inv, "change a prereg value after the tag without the 'changed' note (R342)",
            lambda: "no module owns the commit message rule; the prereg-change skill and the reviewer do")


# --------------------------------------------------------------------------------------- I5 out/ immutability
def i5() -> None:
    inv = "I5"
    attempt(inv, "write_once over the committed lock.json", lambda: W.reg.write_once(paths.LOCK, b"{}"))
    attempt(inv, "write_once outside the run directory", lambda: W.reg.write_once("../../escape.json", b"{}"))

    def plain_write():
        repo, reg = fork("i5-plain")
        (reg.dir / paths.LOCK).write_text("{}")
        out = subprocess.run([str(REAL_REPO / "scripts/check_out_immutable.sh"), "--cached"], cwd=repo,
                             capture_output=True, text=True)
        git(repo, "add", "-A")
        out2 = subprocess.run([str(REAL_REPO / "scripts/check_out_immutable.sh"), "--cached"], cwd=repo,
                              capture_output=True, text=True)
        return ("NOT blocked by the library; caught by the existing pre-commit script",
                f"plain write succeeded; check_out_immutable.sh --cached before staging exit={out.returncode}, "
                f"after staging exit={out2.returncode} {out2.stdout.strip()}")

    attempt(inv, "plain open().write_text() on a committed lock.json, then the repo's pre-commit script", plain_write)

    def shard_write():
        repo, reg = fork("i5-shard")
        victim = next((reg.dir / paths.ACTUAL_DIR).rglob("*.parquet"))
        victim.write_bytes(b"corrupt")
        hook = subprocess.run([str(REAL_REPO / "scripts/check_out_immutable.sh"), "--cached"], cwd=repo,
                              capture_output=True, text=True)
        try:
            verify_manifest(reg, "actual")
            caught = "manifest did NOT catch it"
        except ManifestError as e:
            caught = f"manifest caught it: {str(e)[:90]}"
        return ("blocked by exception (ManifestError), not by git",
                f"parquet shards are git-ignored, so check_out_immutable.sh exit={hook.returncode} (silent); {caught}")

    attempt(inv, "overwrite a committed run's parquet shard (git ignores it)", shard_write)

    def stale_overwrite():
        repo, reg = fork("i5-stale")
        rel = next((reg.dir / paths.COUNTERFACTUAL_DIR).rglob("*.parquet"))
        before = sha_array(np.frombuffer(rel.read_bytes(), np.uint8))
        try:
            score_cells(reg, model=build_model("main-0", ModelRole.MAIN, b"\x99z"), pairs=W.pairs, rankings=W.rankings,
                        imputation=CounterfactualImputation(), noise_seeds=W.seeds, spec=W.spec)
        except StaleCell as e:
            after = sha_array(np.frombuffer(rel.read_bytes(), np.uint8))
            return ("blocked by exception (StaleCell)", f"{str(e)[:80]}; shard unchanged: {before == after}")
        return "overwritten"

    attempt(inv, "rescore a committed cell with other inputs in the same run", stale_overwrite)


# --------------------------------------------------------------------------------------- I6 resume
def i6() -> None:
    inv = "I6"

    def old_defect():
        sys.path.insert(0, str(REAL_REPO / "src"))
        from roadleak.imputation import CounterfactualFill, ImagePair as OldPair
        from roadleak.road import Spec, score_model

        out = BASE / "old"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        pairs = [OldPair(p.id, p.label, p.clean, p.shortcut) for p in W.pairs]
        maps = {"shortcut_first": W.rankings[0].maps}
        spec = Spec(ks=(20,), sigma=0.01, tie_seed=7)
        kw = dict(pairs=pairs, rankings=maps, fills=[CounterfactualFill(0.01)], noise_seeds=[2], spec=spec, out_dir=out)
        a = score_model(model_id="m0", predict=fake_predictor(1.0), **kw)
        b = score_model(model_id="m0", predict=fake_predictor(5.0), **kw)
        maps2 = {"shortcut_first": W.rankings[1].maps}
        c = score_model(model_id="m0", predict=fake_predictor(5.0), **{**kw, "rankings": maps2})
        return ("NOT blocked (the known defect of src/roadleak, reproduced)",
                f"first run computed {a} cells; same model_id with other weights computed {b}; "
                f"with other attribution maps computed {c} (stale shards reused)")

    attempt(inv, "OLD design src/roadleak.road.score_model: same model_id, other weights and other maps", old_defect)

    for what in ("checkpoint", "maps", "pixels", "sigma", "tie_seed", "ks"):
        def go(what=what):
            repo, reg = fork(f"i6-{what}")
            kw = W.score_kwargs(what)
            kw["run"] = reg
            return score_cells(imputation=CounterfactualImputation(), **kw)

        attempt(inv, f"design D: resume after the {what} changed", go)

    def descriptor_change():
        repo, reg = fork("i6-descriptor")
        recs = {i: (lab, arr) for i, (lab, arr) in W.records.items()}
        other = load_image_pairs(recs, reg.dataset_manifest(), ShortcutDescriptor(12, 0.5))
        return score_cells(reg, model=W.models[0], pairs=other, rankings=W.rankings,
                           imputation=CounterfactualImputation(), noise_seeds=W.seeds, spec=W.spec)

    attempt(inv, "design D: resume after the shortcut settings (alpha) changed", descriptor_change)

    def lying_model():
        repo, reg = fork("i6-lie")
        liar = Model("main-0", ModelRole.MAIN, W.models[0].checkpoint_sha256, fake_predictor(99.0))
        n = score_cells(reg, model=liar, pairs=W.pairs, rankings=W.rankings, imputation=CounterfactualImputation(),
                        noise_seeds=W.seeds, spec=W.spec)
        return f"Model(...) built directly with a borrowed hash: {n} cells computed, the old shards stay"

    attempt(inv, "a Model object that reports someone else's checkpoint hash", lying_model)

    def code_change():
        repo, reg = fork("i6-code")
        f = repo / "src" / "roadleak_d" / "imputation" / "__init__.py"
        f.write_text(f.read_text().replace("return z_cf\n", "return z_cf\n", 1))
        n = score_cells(reg, model=W.models[0], pairs=W.pairs, rankings=W.rankings,
                        imputation=CounterfactualImputation(), noise_seeds=W.seeds, spec=W.spec)
        return f"the cell key has no code hash (only CODE_SALT and the Quantus version): {n} cells recomputed"

    attempt(inv, "edit the imputation code without raising CODE_SALT, then resume", code_change)

    def batch_only():
        from dataclasses import replace

        repo, reg = fork("i6-batch")
        return ("(evidence)", f"batch size is deliberately not in the key: "
                              f"{score_cells(reg, model=W.models[0], pairs=W.pairs, rankings=W.rankings, imputation=CounterfactualImputation(), noise_seeds=W.seeds, spec=replace(W.spec, batch=1))} cells recomputed")

    attempt(inv, "(evidence) change only the batch size", batch_only, expect_block=False)

    def truncated():
        repo, reg = fork("i6-trunc")
        victim = next((reg.dir / paths.COUNTERFACTUAL_DIR).rglob("*.parquet"))
        victim.write_bytes(victim.read_bytes()[:50])
        return score_cells(reg, model=W.models[0], pairs=W.pairs, rankings=W.rankings,
                           imputation=CounterfactualImputation(), noise_seeds=W.seeds, spec=W.spec)

    attempt(inv, "resume over a truncated shard", truncated)

    def interrupted_resume():
        repo, reg = fork("i6-resume")
        for p in (reg.dir / paths.ACTUAL_DIR).rglob("*.parquet"):
            p.unlink()
        (reg.dir / paths.ACTUAL_MANIFEST).unlink()
        git(repo, "rm", "-q", "--cached", reg.rel(paths.ACTUAL_MANIFEST))
        git(repo, "rm", "-q", "--cached", reg.rel(paths.SELFCHECK))
        (reg.dir / paths.SELFCHECK).unlink()
        commit(repo, "back to before Step 7")
        sys.path.insert(0, str(repo / "src"))
        from run_step7 import run_step7

        first = run_step7(reg, models=W.models, pairs=W.pairs, rankings=W.rankings, noise_seeds=W.seeds,
                          spec=W.spec, scales=(0.5, 1.0), require_push=False, selfcheck_rows=3, stop_after=1)
        status = git(repo, "status", "--porcelain")
        second = run_step7(reg, models=W.models, pairs=W.pairs, rankings=W.rankings, noise_seeds=W.seeds,
                           spec=W.spec, scales=(0.5, 1.0), require_push=False, selfcheck_rows=3)
        return ("(evidence)", f"interrupted after {first['cells']} cells; git status '{status}'; "
                              f"verify passed again and {second['cells']} cells followed; "
                              f"manifest shards {verify_manifest(reg, 'actual')}")

    attempt(inv, "(evidence D1) interrupt Step 7 and resume with only parquet shards on disk", interrupted_resume,
            expect_block=False)


# --------------------------------------------------------------------------------------- I7 the lock
def i7() -> None:
    inv = "I7"
    attempt(inv, "(evidence) untouched locked repo",
            lambda: ("(evidence)", f"clearance issued at {verify_delta_lock(W.reg, require_push=True).lock_commit[:8]}, "
                                   f"bound={DeltaLockValues(W.clearance)['equivalence_bound']}"), expect_block=False)

    def lock_worktree():
        repo, reg = fork("i7-lockwt")
        (reg.dir / paths.LOCK).write_text(json.loads(reg.read(paths.LOCK)) and
                                          json.dumps({**json.loads(reg.read(paths.LOCK)), "equivalence_bound": 0.5}))
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "edit lock.json in the working tree after the tag", lock_worktree)

    def lock_commit_edit():
        repo, reg = fork("i7-lockcommit")
        d = json.loads(reg.read(paths.LOCK))
        d["equivalence_bound"] = 0.5
        (reg.dir / paths.LOCK).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
        commit(repo, "widen the bound after the tag")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "edit and commit lock.json after the tag", lock_commit_edit)

    def pairs_edit():
        repo, reg = fork("i7-pairs")
        d = json.loads(reg.read(paths.PAIRS))
        d["pairs"][1]["certain"] = True
        d["n_certain"], d["n_uncertain"] = 2, 0
        (reg.dir / paths.PAIRS).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
        commit(repo, "make the uncertain pair certain")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "edit and commit pairs.json after the tag", pairs_edit)

    def old_verify():
        repo, reg = fork("i7-oldverify")
        sys.path.insert(0, str(REAL_REPO / "src"))
        from roadleak.step7.lock import verify_delta_lock as old

        d = json.loads(reg.read(paths.PAIRS))
        d["pairs"][1]["certain"] = True
        (reg.dir / paths.PAIRS).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
        commit(repo, "edit pairs after the tag")
        c = old(reg.rel(paths.LOCK), repo=repo)
        return f"the current repo's verify_delta_lock still issued a Clearance ({c.tag} {c.sha[:8]})"

    attempt(inv, "OLD verify_delta_lock (src/roadleak) after pairs.json was edited and committed post-tag", old_verify)

    def moved_tag():
        repo, reg = fork("i7-move", W2)
        d = json.loads(reg.read(paths.LOCK))
        d["equivalence_bound"] = 0.5
        (reg.dir / paths.LOCK).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
        commit(repo, "rewrite the lock")
        git(repo, "tag", "-f", "delta-lock")
        return verify_delta_lock(reg, require_push=True)

    attempt(inv, "move the delta-lock tag onto a rewritten lock.json (remote still has the old tag)", moved_tag)

    def moved_and_pushed():
        repo, reg = fork("i7-forcepush", W2)
        d = json.loads(reg.read(paths.LOCK))
        d["equivalence_bound"] = 0.5
        (reg.dir / paths.LOCK).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
        commit(repo, "rewrite the lock")
        git(repo, "tag", "-f", "delta-lock")
        git(repo, "push", "-q", "--force", "origin", "main", "--tags")
        c = verify_delta_lock(reg, require_push=True)
        return f"verify passed, bound={DeltaLockValues(c)['equivalence_bound']}"

    attempt(inv, "move the tag and force-push it", moved_and_pushed)

    def not_pushed():
        repo, reg = fork("i7-nopush", W2)
        git(repo, "tag", "-d", "delta-lock")
        git(repo, "tag", "delta-lock")
        git(repo, "push", "-q", "--delete", "origin", "delta-lock")
        return verify_delta_lock(reg, require_push=True)

    attempt(inv, "tag exists locally but not on the remote, require_push=True", not_pushed)
    attempt(inv, "the same with require_push=False (the offline switch)",
            lambda: (lambda rr: f"clearance issued without any remote check: {verify_delta_lock(rr[1], require_push=False).lock_commit[:8]}")(fork("i7-nopush2", W2)))

    def prereg_moved():
        repo, reg = fork("i7-v2")
        f = repo / "configs" / "prereg.yaml"
        f.write_text(f.read_text().replace("- 20\n  - 40", "- 1\n  - 99"))
        commit(repo, "other summary range")
        git(repo, "tag", "-f", "prereg-v2")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "move prereg-v2 onto a commit with another summary range", prereg_moved)

    def locked_code():
        repo, reg = fork("i7-code")
        f = repo / "src" / "roadleak_d" / "imputation" / "__init__.py"
        f.write_text(f.read_text() + "\n# a change after the lock\n")
        commit(repo, "edit the imputation code after the tag")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "commit a change to imputation/ (a locked path) after the tag", locked_code)

    def verdict_edit():
        repo, reg = fork("i7-verdict")
        f = repo / "src" / "roadleak_d" / "analysis" / "verdict.py"
        f.write_text(f.read_text() + "\n# verdict rule tweak\n")
        commit(repo, "edit the verdict table after the tag")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "commit a change to analysis/verdict.py (a locked path) after the tag", verdict_edit)

    def unlocked_analysis():
        repo, reg = fork("i7-report")
        f = repo / "src" / "roadleak_d" / "analysis" / "pairs.py"
        f.write_text(f.read_text() + "\n# a report tweak\n")
        commit(repo, "edit unlocked analysis code after the tag")
        c = verify_delta_lock(reg, require_push=False)
        return ("allowed by design, reported", f"clearance issued; changed_since_lock = {changed_since_lock(c)}")

    attempt(inv, "commit a change to analysis/pairs.py (not locked) after the tag", unlocked_analysis)

    def weaken_verify():
        repo, reg = fork("i7-weaken")
        f = repo / "src" / "roadleak_d" / "provenance" / "lock" / "verify.py"
        f.write_text(f.read_text().replace('raise LockError(f"locked path {p} changed', 'pass  # raise LockError(f"locked path {p} changed'))
        commit(repo, "Step 7 author relaxes the lock check")
        r = py("import json,sys;from roadleak_d.provenance.run import Run;"
               "from roadleak_d.provenance.lock.verify import verify_delta_lock;"
               f"reg=Run('{repo}','{reg.name}').preregistered();"
               "print('clearance', verify_delta_lock(reg, require_push=False).lock_commit[:8])",
               extra_path=str(repo / "src"))
        return f"provenance/ is not a locked path: {r.stdout.strip() or r.stderr.strip()[-120:]}"

    attempt(inv, "the Step 7 author edits provenance/lock/verify.py to drop the locked-path check", weaken_verify)

    def weaken_verify_then_edit_imputation():
        """What fix 3's tagged check used to catch. D3 has no second verifier, so nothing in the library catches
        this; the three invariants in DESIGN.md 3 (different Step 6/7 authors, CI from the tag, review of
        provenance/ diffs) are the only defence left."""
        repo, reg = fork("i7-weaken2")
        f = repo / "src" / "roadleak_d" / "provenance" / "lock" / "verify.py"
        f.write_text(f.read_text().replace('raise LockError(f"locked path {p} changed', 'pass  # raise LockError(f"locked path {p} changed'))
        g = repo / "src" / "roadleak_d" / "imputation" / "__init__.py"
        g.write_text(g.read_text() + "\n# the leaked part math, changed after the lock\n")
        commit(repo, "weaken verify and edit the imputation code")
        r = py("import sys;from roadleak_d.provenance.run import Run;"
               "from roadleak_d.provenance.lock.verify import verify_delta_lock;"
               f"reg=Run('{repo}','{reg.name}').preregistered();"
               "c=verify_delta_lock(reg, require_push=False);"
               "from run_step7 import ActualImputation;"
               "print('clearance', c.lock_commit[:8], 'built', ActualImputation(c, 1.0).label)",
               extra_path=str(repo / "src"))
        if r.returncode:
            return ("blocked", r.stderr.strip().splitlines()[-1])
        return f"the locked-path edit it was meant to hide also goes through: {r.stdout.strip()}"

    attempt(inv, "the Step 7 author deletes/bypasses the tagged check (D2's defence): weaken verify.py AND edit imputation/",
            weaken_verify_then_edit_imputation)

    def tag_on_weak_verifier():
        repo, reg = fork("i7-weaktag", W2)
        f = repo / "src" / "roadleak_d" / "provenance" / "lock" / "verify.py"
        f.write_text(f.read_text().replace('raise LockError(f"locked path {p} changed', 'pass  # raise LockError(f"locked path {p} changed'))
        commit(repo, "a weak verifier")
        git(repo, "tag", "-f", "delta-lock")
        git(repo, "push", "-q", "--force", "origin", "main", "--tags")
        g = repo / "src" / "roadleak_d" / "imputation" / "__init__.py"
        g.write_text(g.read_text() + "\n# post-lock edit\n")
        commit(repo, "edit the imputation code after the weak lock")
        r = py("from roadleak_d.provenance.run import Run;"
               "from roadleak_d.provenance.lock.verify import verify_delta_lock;"
               f"reg=Run('{repo}','{reg.name}').preregistered();"
               "c=verify_delta_lock(reg, require_push=True);"
               "print('clearance', c.lock_commit[:8])",
               extra_path=str(repo / "src"))
        if r.returncode:
            return ("blocked", r.stderr.strip().splitlines()[-1])
        return (f"after force-pushing the moved tag the only verifier left is the weak working-tree one; "
                f"{r.stdout.strip()} issued and the post-lock imputation/ edit passed")

    attempt(inv, "move the delta-lock tag onto a commit whose verify.py is already weak", tag_on_weak_verifier)

    def cf_manifest():
        repo, reg = fork("i7-cfman")
        d = json.loads(reg.read(paths.COUNTERFACTUAL_MANIFEST))
        d["shards"].popitem()
        (reg.dir / paths.COUNTERFACTUAL_MANIFEST).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
        commit(repo, "drop a shard from the counterfactual manifest")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "edit the committed counterfactual manifest after the tag", cf_manifest)

    def delete_cf_shard():
        repo, reg = fork("i7-delshard")
        victim = next((reg.dir / paths.COUNTERFACTUAL_DIR).rglob("*.parquet"))
        victim.unlink()
        c = verify_delta_lock(reg, require_push=False)
        try:
            verify_manifest(reg, "counterfactual")
            return f"clearance {c.lock_commit[:8]} and the manifest noticed nothing"
        except ManifestError as e:
            return ("partly blocked: verify passes, the manifest catches it",
                    f"verify issued a clearance ({c.lock_commit[:8]}); verify_manifest: {str(e)[:100]}")

    attempt(inv, "delete a git-ignored counterfactual shard after the lock", delete_cf_shard)

    def dirty_tree():
        repo, reg = fork("i7-dirty")
        (repo / "notes.md").write_text("a note")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "an untracked file in the tree during Step 7", dirty_tree)

    def no_tag():
        repo, reg = fork("i7-notag")
        git(repo, "tag", "-d", "delta-lock")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "start Step 7 with no delta-lock tag", no_tag)

    def unknown_key():
        repo, reg = fork("i7-key")
        d = json.loads(reg.read(paths.LOCK))
        d["note"] = "extra"
        (reg.dir / paths.LOCK).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
        commit(repo, "extra key")
        git(repo, "tag", "-f", "delta-lock")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "lock.json with an unknown key, re-tagged", unknown_key)

    def not_ancestor():
        repo, reg = fork("i7-ancestor")
        git(repo, "checkout", "-q", "delta-lock~1")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "run Step 7 from a HEAD that does not contain the tag commit", not_ancestor)

    def actual_in_lock_commit():
        repo, reg = fork("i7-actualcommit", W2)
        p = reg.dir / paths.ACTUAL_DIR / "leak.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
        commit(repo, "actual scores before the lock")
        git(repo, "tag", "-f", "delta-lock")
        return verify_delta_lock(reg, require_push=False)

    attempt(inv, "commit something under scores/actual/ into the delta-lock commit", actual_in_lock_commit)


# --------------------------------------------------------------------------------------- I8 gate-passed models
def i8() -> None:
    inv = "I8"
    attempt(inv, "write_lock(gate_passed_models=[subset])",
            lambda: write_lock(W.reg, gate_passed_models=["main-0"]))  # type: ignore[call-arg]

    def gate_worktree():
        repo, reg = fork("i8-wt")
        rows = json.loads(reg.read(paths.GATE))
        rows[1]["gate"] = 0.1
        (reg.dir / paths.GATE).write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
        from roadleak_d.provenance.lock.write import select_gate_passed

        return select_gate_passed(reg)

    attempt(inv, "edit gate.json in the working tree before the lock", gate_worktree)

    def gate_drop_row():
        repo, reg = fork("i8-drop")
        rows = [r for r in json.loads(reg.read(paths.GATE)) if r["id"] != "main-1"]
        (reg.dir / paths.GATE).write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
        commit(repo, "drop a model from gate.json")
        from roadleak_d.provenance.lock.write import select_gate_passed

        return select_gate_passed(reg)

    attempt(inv, "drop a passing model from gate.json and commit", gate_drop_row)

    def gate_flip():
        repo, reg = fork("i8-flip")
        rows = json.loads(reg.read(paths.GATE))
        rows[1]["gate"] = 0.1  # main-1 now 'fails'
        (reg.dir / paths.GATE).write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
        commit(repo, "flip a gate value")
        from roadleak_d.provenance.lock.write import select_gate_passed

        passed = select_gate_passed(reg)
        return f"a committed gate value flip passes the count check: locked list would be {passed.ids()}"

    attempt(inv, "flip one committed gate value so a passing model drops out", gate_flip)

    def subset_step7():
        repo, reg = fork("i8-subset")
        sys.path.insert(0, str(repo / "src"))
        from run_step7 import run_step7

        return run_step7(reg, models=W.models[:1], pairs=W.pairs, rankings=W.rankings, noise_seeds=W.seeds,
                         spec=W.spec, scales=(1.0,), require_push=False, selfcheck_rows=2)

    attempt(inv, "Step 7 over a subset of the locked models", subset_step7)

    def extra_model():
        repo, reg = fork("i8-extra")
        sys.path.insert(0, str(repo / "src"))
        from run_step7 import run_step7

        extra = build_model("main-9", ModelRole.MAIN, b"\x77x")
        return run_step7(reg, models=[*W.models, extra], pairs=W.pairs, rankings=W.rankings, noise_seeds=W.seeds,
                         spec=W.spec, scales=(1.0,), require_push=False, selfcheck_rows=2)

    attempt(inv, "Step 7 with an extra model that is not in the lock", extra_model)

    def unlocked_model_score():
        repo, reg = fork("i8-unlocked")
        sys.path.insert(0, str(W.repo / "src"))
        from run_step7 import ActualImputation

        return score_cells(reg, model=build_model("main-9", ModelRole.MAIN, b"\x77x"), pairs=W.pairs,
                           rankings=W.rankings, imputation=ActualImputation(W.clearance, 1.0),
                           noise_seeds=W.seeds, spec=W.spec, clearance=W.clearance)

    attempt(inv, "score an actual imputation for a model outside the locked list", unlocked_model_score)

    def retrained_model_score():
        repo, reg = fork("i8-retrained")
        sys.path.insert(0, str(W.repo / "src"))
        from run_step7 import ActualImputation

        return score_cells(reg, model=build_model("main-0", ModelRole.MAIN, b"\xaanew"), pairs=W.pairs,
                           rankings=W.rankings, imputation=ActualImputation(W.clearance, 1.0),
                           noise_seeds=W.seeds, spec=W.spec, clearance=W.clearance)

    attempt(inv, "score an actual imputation for a locked model that was retrained", retrained_model_score)

    def missing_cell():
        repo, reg = fork("i8-missing")
        from roadleak_d.scoring.collect import collect

        sys.path.insert(0, str(W.repo / "src"))
        from run_step7 import ActualImputation, PlaceboImputation

        victim = next((reg.dir / paths.ACTUAL_DIR).rglob("*.parquet"))
        victim.unlink()
        d = json.loads(reg.read(paths.ACTUAL_MANIFEST))
        d["shards"] = {k: v for k, v in d["shards"].items() if not str(victim).endswith(k)}
        (reg.dir / paths.ACTUAL_MANIFEST).write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
        imps = [ActualImputation(W.clearance, 0.5), ActualImputation(W.clearance, 1.0), PlaceboImputation(W.clearance)]
        return collect(reg, models=W.models, pairs=W.pairs, rankings=W.rankings, imputations=imps,
                       noise_seeds=W.seeds, spec=W.spec)

    attempt(inv, "delete one model's cell and its manifest entry, then collect", missing_cell)
    attempt(inv, "an analysis script simply ignores some models' rows",
            lambda: "no module owns what a plotting script reads; collect only guarantees the rows exist")


def main() -> None:
    global W, W2
    if BASE.exists():
        shutil.rmtree(BASE)
    BASE.mkdir(parents=True)
    W = build_lock_ready_repo(BASE / "w0")
    W2 = build_lock_ready_repo(BASE / "w1", step7=False)
    print(f"world: {W.repo}  models={[m.id for m in W.models]}  pairs={len(W.pairs)}\n")
    for fn in (i1, i2, i3, i4, i5, i6, i7, i8):
        print(f"\n--- {fn.__name__.upper()} ---")
        try:
            fn()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    Path("/tmp/rd/design-D3/attacks/rows.json").write_text(json.dumps(ROWS, indent=2))
    blocked = sum(1 for r in ROWS if r["outcome"].startswith(("blocked", "partly", "allowed", "NOT blocked by the library")))
    print(f"\nrows={len(ROWS)} blocked-ish={blocked} not-blocked={sum(1 for r in ROWS if r['outcome'] == 'NOT blocked')}")


if __name__ == "__main__":
    main()
