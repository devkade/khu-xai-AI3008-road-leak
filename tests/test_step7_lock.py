import subprocess

import pytest

from roadleak.clearance import DeltaLockClearance
from roadleak.step7.lock import LockError, verify_delta_lock


def git(repo, *a):
    subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "lock.json").write_text('{"a": 1}')
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "lock")
    return tmp_path


def test_no_tag_fails(repo):
    with pytest.raises(LockError):
        verify_delta_lock("lock.json", repo=repo)


def test_tagged_clean_matching_tree_issues_clearance(repo):
    git(repo, "tag", "delta-lock")
    c = verify_delta_lock("lock.json", repo=repo)
    assert isinstance(c, DeltaLockClearance) and c.tag == "delta-lock"


def test_changed_lock_file_fails(repo):
    git(repo, "tag", "delta-lock")
    (repo / "lock.json").write_text('{"a": 2}')
    git(repo, "commit", "-qam", "edit after tag")
    with pytest.raises(LockError, match="differs"):
        verify_delta_lock("lock.json", repo=repo)


def test_dirty_tree_fails(repo):
    git(repo, "tag", "delta-lock")
    (repo / "x.txt").write_text("x")
    with pytest.raises(LockError, match="uncommitted"):
        verify_delta_lock("lock.json", repo=repo)
