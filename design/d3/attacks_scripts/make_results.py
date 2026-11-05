"""Turn attacks/rows.json into the table of attacks/RESULTS.md (the prose around it is written by hand)."""

from __future__ import annotations

import json
from pathlib import Path

ROWS = json.loads(Path("/tmp/rd/design-D3/attacks/rows.json").read_text())
TYPECHECK = [
    ("I1", "T1 build ActualImputation(None, 1.0)", "blocked by type error (pyright)",
     'Argument of type "None" cannot be assigned to parameter "clearance" of type "DeltaLockClearance" in function "__init__"'),
    ("I1", "T2 score_cells(imputation=ActualImputation, clearance=None)", "blocked by type error (pyright)",
     'No overloads for "score_cells" match the provided arguments (reportCallIssue)'),
    ("I1", "T3 subclass the @final CounterfactualImputation", "blocked by type error (pyright)",
     'Base class "CounterfactualImputation" is marked final and cannot be subclassed (reportGeneralTypeIssues)'),
    ("I4", "T4 RoadSpec(sigma='0.01') and a pre-prereg Run passed to score_cells", "blocked by type error (pyright)",
     'Argument of type "Literal[\'0.01\']" cannot be assigned to parameter "sigma" of type "float"; '
     'Argument of type "Run" cannot be assigned to parameter "run" of type "Preregistered"'),
    ("--", "T5 control: the sanctioned Step 5 and Step 7 calls", "(evidence) type-checks",
     "0 errors, 0 warnings, 0 informations"),
    ("I1", "T6 load_image_pairs(records, {0: sha}, descriptor) with a caller-made manifest",
     "blocked by type error (pyright)",
     'Argument of type "dict[int, str]" cannot be assigned to parameter "manifest" of type "DatasetManifest" '
     'in function "load_image_pairs" (reportArgumentType)'),
]


def main() -> None:
    rows = [(r["invariant"], r["attack"], r["outcome"], r["evidence"]) for r in ROWS] + TYPECHECK
    lines = ["| invariant | attack | outcome | evidence (real output, trimmed) |", "|---|---|---|---|"]
    for inv, attack, outcome, ev in rows:
        ev = ev.replace("|", "/")
        lines.append(f"| {inv} | {attack} | {outcome} | `{ev[:230]}` |")
    attacks = [r for r in rows if not r[2].startswith("(evidence)")]
    not_blocked = [r for r in attacks if r[2] == "NOT blocked"]
    old = [r for r in attacks if "OLD" in r[1] or "known defect" in r[2]]
    print("\n".join(lines))
    print()
    print(f"rows total {len(rows)}; evidence rows {len(rows) - len(attacks)}; attack rows {len(attacks)}")
    print(f"old-design reference rows {len(old)}: {[r[1][:40] for r in old]}")
    print(f"NOT blocked {len(not_blocked)} / {len(attacks)} (design D rows only: {len(attacks) - len(old)})")
    per = {}
    for inv, _, outcome, _ in attacks:
        d = per.setdefault(inv, [0, 0])
        d[0] += 1
        d[1] += outcome == "NOT blocked"
    for inv in sorted(per):
        print(f"  {inv}: {per[inv][0]} attacks, {per[inv][0] - per[inv][1]} blocked, {per[inv][1]} NOT blocked")
    for r in not_blocked:
        print(f"NB {r[0]} {r[1]}")


if __name__ == "__main__":
    main()
