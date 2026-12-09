"""Step 7: the only package that builds an imputation with a leaked part (docs/experiment.md 3.2 item 1).

The seal is physical. Importing this package from anywhere except `run_step7` or `roadleak.steps.step7` itself raises
ImportError at the first import. Python has no package-private imports, so the gate only sees the first import of
the process; the second wall is `LeakedImputation.__init__`, which demands a DeltaLockClearance.
"""

from __future__ import annotations

import inspect

# run_feedback runs on a source run that is already past its delta-lock and verifies it first (docs/feedback-runs.md)
ALLOWED_IMPORTERS = ("run_step7", "run_feedback")


def _importer() -> str:
    for f in inspect.stack()[1:]:
        mod = f.frame.f_globals.get("__name__", "")
        if mod and not mod.startswith("importlib") and mod != __name__:
            return mod
    return "?"


_by = _importer()
if _by not in ALLOWED_IMPORTERS and not _by.startswith(__name__):
    raise ImportError(
        f"{__name__} is Step 7 code; {_by} may not import it. Only {ALLOWED_IMPORTERS} may (docs/experiment.md 3.2)"
    )
