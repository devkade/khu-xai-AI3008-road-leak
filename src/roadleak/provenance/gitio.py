"""Read-only git queries. No module writes to the repository; committing, tagging and pushing are a human's job."""

from __future__ import annotations

import subprocess
from pathlib import Path


class GitError(RuntimeError):
    pass


def git(repo: Path, *args: str, ok: bool = False) -> bytes:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, check=False)
    if r.returncode != 0:
        if ok:
            return b""
        raise GitError(r.stderr.decode().strip() or f"git {' '.join(args)} failed")
    return r.stdout


def _answer(repo: Path, *args: str) -> bytes | None:
    """Stdout on exit 0, None on any other answer, and GitError when git cannot read this repository at all.

    Git uses several exit codes for "no" (1 for an unmatched path, 128 for a path missing from a revision), so the
    codes alone cannot tell "no" from "broken". Collapsing a broken repository to "no" would let the write-once
    checks pass when git itself is unusable, so the repository is checked before a "no" is believed.
    """
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, check=False)
    if r.returncode == 0:
        return r.stdout
    if not repository_works(repo):
        raise GitError(r.stderr.decode().strip() or f"git {' '.join(args)} failed and {repo} is not a usable repository")
    return None


def git_ok(repo: Path, *args: str) -> bool:
    """True on exit 0, False on any other answer, GitError when git cannot read this repository (`_answer`)."""
    return _answer(repo, *args) is not None


_USABLE: set[Path] = set()


def repository_works(repo: Path) -> bool:
    """Whether git can read `repo` at all. A yes is remembered for the process.

    A folder that git once read as a repository stays one while the process runs, so asking again after every "no"
    only doubled the git calls of the write-once checks.
    """
    key = Path(repo).resolve()
    if key in _USABLE:
        return True
    if subprocess.run(["git", "rev-parse", "--git-dir"], cwd=repo, capture_output=True, check=False).returncode != 0:
        return False
    _USABLE.add(key)
    return True


def show(repo: Path, rev: str, path: str) -> bytes:
    """The bytes of `path` as committed at `rev`. The working copy is never consulted."""
    return git(repo, "show", f"{rev}:{path}")


def show_if_present(repo: Path, rev: str, path: str) -> bytes | None:
    """`show`, or None when `rev` has no `path`."""
    return _answer(repo, "show", f"{rev}:{path}")


def tag_commit(repo: Path, tag: str) -> str:
    out = _answer(repo, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}")
    if out is None:
        raise GitError(f"tag {tag} is missing")
    return out.decode().strip()


def path_hash(repo: Path, rev: str, path: str) -> str:
    """Tree id for a directory, blob id for a file, at `rev`."""
    out = git(repo, "rev-parse", f"{rev}:{path}").decode().strip()
    if not out:
        raise GitError(f"{path} is not in {rev}")
    return out


def is_ancestor(repo: Path, a: str, b: str) -> bool:
    return git_ok(repo, "merge-base", "--is-ancestor", a, b)


def dirty(repo: Path) -> str:
    """Uncommitted tracked changes and untracked files that git does not ignore.

    Git-ignored parquet shards are invisible here, which is what makes an interrupted Step 7 resumable.
    """
    return git(repo, "status", "--porcelain").decode().strip()


def remote_tag(repo: Path, tag: str, remote: str = "origin") -> str | None:
    out = git(repo, "ls-remote", "--tags", remote, f"refs/tags/{tag}", ok=True).decode().split()
    return out[0] if out else None


def changed_since(repo: Path, rev: str, paths: tuple[str, ...]) -> tuple[str, ...]:
    out = git(repo, "diff", "--name-only", f"{rev}..HEAD", "--", *paths).decode().split()
    return tuple(out)
