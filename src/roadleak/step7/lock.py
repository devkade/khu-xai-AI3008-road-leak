"""delta-lock check (docs/experiment.md 3.2). Passing it issues the DeltaLockClearance that road.score_model demands."""

import subprocess
from pathlib import Path

from roadleak.clearance import DeltaLockClearance, _issue


class LockError(RuntimeError):
    pass


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise LockError(r.stderr.strip() or f"git {' '.join(args)} failed")
    return r.stdout


def verify_delta_lock(lock_file: str, *, tag: str = "delta-lock", repo: str | Path = ".") -> DeltaLockClearance:
    """Raise LockError unless: the tag exists, the tagged lock file equals the working copy, and the tree is clean."""
    repo = Path(repo)
    sha = _git(repo, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}").strip()
    tagged = subprocess.run(["git", "show", f"{tag}:{lock_file}"], cwd=repo, capture_output=True, check=False)
    if tagged.returncode != 0:
        raise LockError(f"{lock_file} is not in tag {tag}")
    if tagged.stdout != (repo / lock_file).read_bytes():
        raise LockError(f"{lock_file} differs from the version in tag {tag}")
    if _git(repo, "status", "--porcelain").strip():
        raise LockError("working tree has uncommitted changes")
    return _issue(tag, sha)
