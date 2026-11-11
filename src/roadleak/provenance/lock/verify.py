"""The delta-lock check, and the only place a `DeltaLockClearance` is issued (docs/experiment.md 3.2 item 3).

This file belongs to the Step 6 author (WP8). The Step 7 author (WP7) calls it and cannot weaken it without
editing `provenance/`, which the lock itself does not cover but a reviewer sees in the diff. The clearance is a
record, not a pass: `DeltaLockClearance.recheck()` runs every git check again, so a forged or stale object dies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from roadleak import paths
from roadleak.provenance.gitio import (
    GitError,
    dirty,
    git,
    is_ancestor,
    path_hash,
    remote_tag,
    show,
    tag_commit,
)
from roadleak.provenance.lock.schema import LockError, LockFile, OrderCertainPairs
from roadleak.provenance.lock.write import canon
from roadleak.provenance.run import _PREREGISTERED, Preregistered
from roadleak.types import sha_bytes

_ISSUED = object()


@dataclass(frozen=True)
class DeltaLockClearance:
    """Proof that the delta-lock checks passed. Needed to build or score any imputation with a leaked part."""

    run: str
    repo: Path
    lock_commit: str
    lock: LockFile
    pairs: OrderCertainPairs
    require_push: bool
    _token: object = field(repr=False, default=None)

    def __post_init__(self) -> None:
        if self._token is not _ISSUED:
            raise LockError("DeltaLockClearance is issued by provenance.lock.verify.verify_delta_lock only")

    def recheck(self) -> None:
        again = verify_delta_lock(Preregistered(self.repo, self.run, _PREREGISTERED), require_push=self.require_push)
        if again.lock_commit != self.lock_commit:
            raise LockError("the delta-lock tag moved since this clearance was issued")


def verify_delta_lock(reg: Preregistered, *, require_push: bool) -> DeltaLockClearance:
    """Raise LockError unless every check passes. `require_push` has no default: skipping it is a visible choice."""
    repo, tag = reg.repo, reg.tag_ref(paths.DELTA_LOCK_TAG)
    try:
        commit = tag_commit(repo, tag)
    except GitError as e:
        raise LockError(str(e)) from e
    try:
        lock_blob = show(repo, tag, reg.rel(paths.LOCK))
        pairs_blob = show(repo, tag, reg.rel(paths.PAIRS))
    except GitError as e:
        raise LockError(f"lock.json or pairs.json is not in tag {tag}: {e}") from e
    for name, blob in ((paths.LOCK, lock_blob), (paths.PAIRS, pairs_blob)):
        if not reg.exists(name) or reg.read(name) != blob:
            raise LockError(f"{name} differs from the version in tag {tag}")
    lock = LockFile.from_bytes(lock_blob)
    if lock.run != reg.name:
        raise LockError(f"lock.json is for {lock.run}, not {reg.name}")
    if sha_bytes(pairs_blob) != lock.pairs_sha256:
        raise LockError("pairs.json hash differs from lock.json")
    pairs = OrderCertainPairs.from_bytes(pairs_blob)
    if d := dirty(repo):
        raise LockError(f"working tree has uncommitted changes: {d.splitlines()[0]}")
    # What this can see: git tracks only the small json/csv/md under out/ (.gitignore keeps the parquet shards out of
    # every commit), so this catches a committed actual-imputation manifest, not shards left on disk.
    if git(repo, "ls-tree", "-r", "--name-only", commit, "--", f"out/{reg.name}/{paths.ACTUAL_DIR}").strip():
        raise LockError(
            "an actual-imputation file is committed in the delta-lock tag (docs/experiment.md 3.2). "
            "Only json/csv/md are tracked, so this checks the manifest, not the parquet shards"
        )
    if not is_ancestor(repo, commit, "HEAD"):
        raise LockError(f"tag {tag} is not an ancestor of HEAD")
    # the summary range value, read from the prereg-v2 tag and nowhere else
    v2 = reg.prereg_at(paths.PREREG_V2_TAG)
    if sha_bytes(canon(list(v2["summary_range_ks"]))) != lock.summary_range_sha256:
        raise LockError(f"the summary range at tag {paths.PREREG_V2_TAG} does not match the hash in lock.json")
    if not is_ancestor(repo, tag_commit(repo, reg.tag_ref(paths.PREREG_V2_TAG)), commit):
        raise LockError(f"tag {paths.PREREG_V2_TAG} is not an ancestor of {tag}")
    # the locked code, recomputed at HEAD (DESIGN.md D2). The list itself must be the one in paths.py, so a lock.json
    # that silently drops a path cannot pass.
    if set(lock.locked_paths) != set(paths.LOCKED_PATHS):
        missing = sorted(set(paths.LOCKED_PATHS) - set(lock.locked_paths))
        extra = sorted(set(lock.locked_paths) - set(paths.LOCKED_PATHS))
        raise LockError(f"locked_paths does not match paths.LOCKED_PATHS: missing={missing} extra={extra}")
    for p, h in lock.locked_paths.items():
        try:
            now = path_hash(repo, "HEAD", p)
        except GitError as e:
            raise LockError(f"locked path {p} is gone at HEAD") from e
        if now != h:
            raise LockError(f"locked path {p} changed since the lock ({h[:12]} -> {now[:12]})")
    # the counterfactual shards, through their committed manifest
    manifest = show(repo, "HEAD", reg.rel(paths.COUNTERFACTUAL_MANIFEST))
    if sha_bytes(manifest) != lock.counterfactual_manifest_sha256:
        raise LockError("the counterfactual manifest changed since the lock")
    if reg.read(paths.COUNTERFACTUAL_MANIFEST) != manifest:
        raise LockError("the counterfactual manifest in the working tree differs from HEAD")
    if require_push:
        local = git(repo, "rev-parse", f"refs/tags/{tag}").decode().strip()
        if remote_tag(repo, tag) != local:
            raise LockError(f"tag {tag} is not pushed to origin, or it was moved")
    return DeltaLockClearance(reg.name, repo, commit, lock, pairs, require_push, _ISSUED)
