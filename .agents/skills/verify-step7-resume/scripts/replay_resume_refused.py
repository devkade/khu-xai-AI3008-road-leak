"""Replay the ResumeNeverRefused counterexample against the real code, step by step.

Builds a locked scratch repo (tests/lockworld.py), lets run_step7 die right after the self check is written, then
runs Step 7 again. Run from the repo root:
    uv run python .agents/skills/verify-step7-resume/scripts/replay_resume_refused.py
Prints "resume refused" while the finding stands and "resume finished" once the code is fixed. Exit 1 when refused.
"""

import importlib
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "tests")
from lockworld import build_lock_ready_repo

from roadleak import paths
from roadleak.provenance.lock.schema import LockError


def main() -> int:
    w = build_lock_ready_repo(Path(tempfile.mkdtemp()) / "w", n_pairs=3, step7=False)
    sys.path.insert(0, str(w.repo))
    sys.path.insert(0, str(w.repo / "src"))
    s7 = importlib.import_module("run_step7")
    kw = {"models": w.models, "pairs": w.pairs, "rankings": w.rankings, "noise_seeds": w.seeds, "spec": w.spec,
          "scales": (0.5, 1.0), "require_push": False, "selfcheck_rows": 2}

    real = s7.write_manifest

    def die(*_args, **_kwargs):
        raise KeyboardInterrupt("process dies after the self check is written, before the manifest")

    s7.write_manifest = die
    try:
        s7.run_step7(w.reg, **kw)
    except KeyboardInterrupt as e:
        print("step 1: run_step7 ->", e)
    print("step 2: self check on disk:", (w.reg.dir / paths.SELFCHECK).exists(),
          "manifest on disk:", (w.reg.dir / paths.ACTUAL_MANIFEST).exists())
    print("step 3: git status --porcelain:", w.git("status", "--porcelain"))
    s7.write_manifest = real
    try:
        s7.run_step7(w.reg, **kw)
    except LockError as e:  # the finding: the lock check refuses the resume
        print("step 4: resume refused ->", type(e).__name__, e)
        return 1
    print("step 4: resume finished; manifest on disk:", (w.reg.dir / paths.ACTUAL_MANIFEST).exists())
    return 0


if __name__ == "__main__":
    sys.exit(main())
