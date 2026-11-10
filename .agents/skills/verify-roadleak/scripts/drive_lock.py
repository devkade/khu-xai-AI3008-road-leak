"""Drive the delta-lock in a throwaway repository that mirrors the real one: tag, code hashes, tag-sourced values."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import Report, parse

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tests"))

from lockworld import build_lock_ready_repo

from roadleak import paths
from roadleak.provenance.lock.read import DeltaLockValues, changed_since_lock
from roadleak.provenance.lock.verify import DeltaLockClearance, verify_delta_lock
from roadleak.scoring.collect import actual_selfcheck


def raises(fn):
    from roadleak.provenance.lock.schema import LockError

    try:
        fn()
    except LockError as e:
        return str(e)
    return None


def main() -> int:
    args = parse()
    out = Path(args.out)
    r = Report("lock", out)
    world = build_lock_ready_repo(out / "scratch" / "locked", n_pairs=3, step7=True)
    reg, repo = world.reg, world.repo

    clearance = verify_delta_lock(reg, require_push=False)
    r.check("a locked world passes and issues a DeltaLockClearance", isinstance(clearance, DeltaLockClearance),
            f"lock commit {clearance.lock_commit[:10]}")

    sha = world.git("rev-parse", "delta-lock")
    world.git("tag", "-d", "delta-lock")
    msg = raises(lambda: verify_delta_lock(reg, require_push=False))
    world.git("tag", "delta-lock", sha)
    r.check("no tag fails", msg is not None and "delta-lock" in msg, msg or "")

    (repo / "uncommitted.txt").write_text("x")
    msg = raises(lambda: verify_delta_lock(reg, require_push=False))
    (repo / "uncommitted.txt").unlink()
    r.check("a dirty tree fails", msg is not None and "uncommitted" in msg, msg or "")

    lock = reg.dir / paths.LOCK
    original = lock.read_bytes()
    lock.write_bytes(original + b" ")
    msg = raises(lambda: verify_delta_lock(reg, require_push=False))
    lock.write_bytes(original)
    r.check("a lock.json that differs from the tag fails", msg is not None and "differs" in msg, msg or "")

    pairs = reg.dir / paths.PAIRS
    original_pairs = pairs.read_bytes()
    body = json.loads(original_pairs)
    body["n_certain"], body["n_uncertain"] = 0, 2
    pairs.write_bytes((json.dumps(body, indent=2, sort_keys=True) + "\n").encode())
    msg = raises(lambda: verify_delta_lock(reg, require_push=False))
    pairs.write_bytes(original_pairs)
    r.check("pairs.json edited after the tag fails", msg is not None and "pairs.json" in msg, msg or "")

    target = repo / "src" / "roadleak" / "scoring" / "key.py"
    original_code = target.read_bytes()
    target.write_bytes(original_code + b"\n# edited after the lock\n")
    world.git("commit", "-qam", "edit a locked path")
    msg = raises(lambda: verify_delta_lock(reg, require_push=False))
    target.write_bytes(original_code)
    world.git("commit", "-qam", "restore the locked path")
    r.check("a commit that touches a locked path fails", msg is not None and "locked path" in msg, msg or "")

    note = repo / "docs" / "note.md"
    note.parent.mkdir(exist_ok=True)
    note.write_text("analysis prose\n")
    world.git("add", "-A")
    world.git("commit", "-qm", "an unlocked edit")
    msg = raises(lambda: verify_delta_lock(reg, require_push=False))
    changed = changed_since_lock(clearance, ("docs",))
    r.check("a commit outside the locked paths passes, and the change is reported",
            msg is None and any(str(p).endswith("note.md") for p in changed), f"changed={list(changed)[:3]}")

    values = DeltaLockValues(verify_delta_lock(reg, require_push=False))
    r.check("the summary range comes from prereg-v2", values.summary_range_ks == (20, 40), str(values.summary_range_ks))
    r.check("the equivalence bound comes from delta-lock", values["equivalence_bound"] == 0.03, str(values["equivalence_bound"]))
    r.check("pairs.json keeps the uncertain pair", values.order_certain_pairs.n_uncertain == 1,
            f"certain={values.order_certain_pairs.n_certain} uncertain={values.order_certain_pairs.n_uncertain}")

    selfcheck = actual_selfcheck(reg)
    r.check("Step 7 scale 1 matched Quantus within 1e-9", selfcheck["max_gap"] < 1e-9, f"max gap {selfcheck['max_gap']:.2e}")

    probe = subprocess.run([sys.executable, "-c", "import roadleak.steps.step7.imputations"], capture_output=True, text=True, check=False)
    r.check("a plain module cannot import the step7 package", probe.returncode != 0 and "Step 7 code" in probe.stderr)

    r.check("the CI verifier passes on a locked repository", _tag_verifier(repo).returncode == 0)
    target.write_bytes(original_code + b"\n# edited again\n")
    verify_file = repo / "src" / "roadleak" / "provenance" / "lock" / "verify.py"
    original_verify = verify_file.read_text()
    verify_file.write_text(original_verify.replace("if now != h:", "if False:"))
    world.git("commit", "-qam", "weaken verify.py and edit a locked path")
    ci = _tag_verifier(repo)
    r.check("a weakened working-tree verifier does not hide a locked-path change in CI",
            ci.returncode != 0 and "LockError" in ci.stderr and "locked path" in ci.stderr,
            (ci.stderr.strip().splitlines() or [""])[-1][:70])
    return r.finish()


def _tag_verifier(repo: Path) -> subprocess.CompletedProcess:
    script = Path(__file__).resolve().parents[4] / "scripts" / "verify_delta_lock_from_tag.py"
    return subprocess.run([sys.executable, str(script)], cwd=repo, capture_output=True, text=True, check=False)


if __name__ == "__main__":
    sys.exit(main())
