"""CI runs the verifier from the delta-lock tag, so a weakened working-tree verifier cannot make CI green."""

import subprocess
import sys
from pathlib import Path

import pytest
from lockworld import build_lock_ready_repo

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_delta_lock_from_tag.py"


def run_script(repo: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT)], cwd=repo, capture_output=True, text=True, check=False)


def test_without_a_tag_there_is_nothing_to_verify(tmp_path):
    repo = tmp_path / "plain"
    repo.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    (repo / "a.txt").write_text("x")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "x"], cwd=repo, check=True, capture_output=True)
    result = run_script(repo)
    assert result.returncode == 0 and "nothing is locked yet" in result.stdout


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_lock_ready_repo(tmp_path_factory.mktemp("tagverify") / "world", n_pairs=3, step7=False)


def test_a_locked_repository_passes_with_the_tagged_verifier(world):
    result = run_script(world.repo)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "with the verifier from tag delta-lock" in result.stdout


def test_a_branch_without_the_locked_run_skips_it(world, tmp_path):
    """The tags reach every clone; a branch cut before the run (main, a feature PR) holds no out/<run>/ to verify."""
    root = world.git("rev-list", "--max-parents=0", "HEAD").strip()
    other = tmp_path / "before-the-run"
    world.git("worktree", "add", "-q", "--detach", str(other), root)
    try:
        result = run_script(other)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "is not in this checkout" in result.stdout and "verifying out/" not in result.stdout
        assert not (other / "out").exists()
    finally:
        world.git("worktree", "remove", "--force", str(other))


def test_a_weakened_working_tree_verifier_does_not_hide_a_locked_path_change(world):
    verify = world.repo / "src" / "roadleak" / "provenance" / "lock" / "verify.py"
    original_verify = verify.read_text()
    key = world.repo / "src" / "roadleak" / "scoring" / "key.py"
    original_key = key.read_text()
    verify.write_text(original_verify.replace("if now != h:", "if False:"))
    key.write_text(original_key + "\n# edited after the lock\n")
    world.git("commit", "-qam", "weaken verify.py and edit a locked path")
    try:
        result = run_script(world.repo)
        assert result.returncode != 0, "a locked-path change must fail the tagged verifier"
        assert "LockError" in result.stderr and "locked path" in result.stderr  # class and cause, not the sentence
    finally:
        verify.write_text(original_verify)
        key.write_text(original_key)
        world.git("commit", "-qam", "restore")
