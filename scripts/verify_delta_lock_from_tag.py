"""Run the delta-lock checks with the verifier that the `delta-lock` tag holds, not the working tree.

CI calls this before Step 7. A Step 7 author can edit the working-tree `provenance/lock/verify.py`, but this script
imports the tagged code instead, so a weakened verifier cannot make CI green. It never writes to the repository.

Exit 0 when there is nothing to check (no tag) or every locked run passes. Exit 1 on a failure or a broken setup.
"""

from __future__ import annotations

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


def main() -> int:
    repo = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").stdout.strip())
    has_tag = git(repo, "rev-parse", "-q", "--verify", f"refs/tags/{TAG}", check=False).returncode == 0
    if not has_tag:
        print(f"no {TAG} tag: nothing is locked yet, so there is nothing to verify")
        return 0

    runs = git(repo, "ls-tree", "-d", "--name-only", TAG, "out/").stdout.split()
    names = [Path(p).name for p in runs]
    if not names:
        print(f"the {TAG} tag holds no out/<run>/ directory", file=sys.stderr)
        return 1

    status = 0
    with tempfile.TemporaryDirectory(prefix="delta-lock-tag-") as tmp:
        archive = subprocess.run(["git", "archive", TAG], cwd=repo, capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        env = dict(os.environ, PYTHONPATH=str(Path(tmp) / "src"))
        for name in names:
            print(f"verifying out/{name} with the verifier from tag {TAG}")
            probe = subprocess.run([sys.executable, "-c", PROBE, name, str(repo)], cwd=repo, env=env,
                                   capture_output=True, text=True, check=False)
            sys.stdout.write(probe.stdout)
            sys.stderr.write(probe.stderr)
            status = status or probe.returncode
    return 1 if status else 0


if __name__ == "__main__":
    sys.exit(main())
