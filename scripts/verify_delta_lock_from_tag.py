"""Run the delta-lock checks with the verifier that the `delta-lock` tag holds, not the working tree.

CI calls this before Step 7. A Step 7 author can edit the working-tree `provenance/lock/verify.py`, but this script
imports the tagged code instead, so a weakened verifier cannot make CI green. It never writes to the repository.

A tagged run whose `out/<run>/` this checkout does not hold is skipped: the tags reach every clone, but a branch
without the run's directory has no Step 7 of it to guard. Any file of the run, committed or on disk, brings it back.

Exit 0 when there is nothing to check (no tag, or no tagged run here) or every locked run passes. Exit 1 on a failure
or a broken setup.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TAG = "delta-lock"

PROBE = """
import sys
from roadleak.provenance.run import Run
from roadleak.provenance.lock.verify import verify_delta_lock

run_name = sys.argv[1]
repo = sys.argv[2]
clearance = verify_delta_lock(Run(repo, run_name).preregistered(), require_push=True)
print(f"{run_name}: ok, lock commit {clearance.lock_commit[:12]}")
"""


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=check)


def holds(repo: Path, name: str) -> bool:
    """Whether HEAD or the working tree has anything under out/<name>/."""
    directory = repo / "out" / name
    if directory.is_dir() and any(directory.iterdir()):
        return True
    return git(repo, "cat-file", "-e", f"HEAD:out/{name}", check=False).returncode == 0


def main() -> int:
    repo = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").stdout.strip())
    tags = git(repo, "tag", "--list", TAG, "runs/*/delta-lock").stdout.split()
    if not tags:
        print(f"no {TAG} tag: nothing is locked yet, so there is nothing to verify")
        return 0

    status = 0
    for tag in tags:
        runs = git(repo, "ls-tree", "-d", "--name-only", tag, "out/").stdout.split()
        names = []
        for directory in runs:
            registration = git(repo, "show", f"{tag}:{directory}/registration.json", check=False)
            if registration.returncode == 0:
                if json.loads(registration.stdout).get(TAG) == tag:
                    names.append(Path(directory).name)
            elif tag == TAG:
                names.append(Path(directory).name)
        if not names:
            print(f"the {tag} tag holds no registered out/<run>/ directory", file=sys.stderr)
            status = 1
            continue
        with tempfile.TemporaryDirectory(prefix="delta-lock-tag-") as tmp:
            archive = subprocess.run(["git", "archive", tag], cwd=repo, capture_output=True, check=True).stdout
            subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
            env = dict(os.environ, PYTHONPATH=str(Path(tmp) / "src"))
            for name in names:
                if not holds(repo, name):
                    print(f"out/{name} is not in this checkout, so it has no Step 7 here to guard: skipped")
                    continue
                print(f"verifying out/{name} with the verifier from tag {tag}")
                probe = subprocess.run([sys.executable, "-c", PROBE, name, str(repo)], cwd=repo, env=env,
                                       capture_output=True, text=True, check=False)
                sys.stdout.write(probe.stdout)
                sys.stderr.write(probe.stderr)
                status = status or probe.returncode
    return 1 if status else 0


if __name__ == "__main__":
    sys.exit(main())
