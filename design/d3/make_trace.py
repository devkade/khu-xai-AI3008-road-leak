"""Generate trace.csv for all 348 requirements, with ONE convention (stated in DESIGN.md and in the header note).

Convention
    mechanism names the STRONGEST thing that exists TODAY in skeleton/ for that requirement:
      type    pyright rejects the violation (an attacks/typecheck case shows it)
      import  an ImportError or the AST audit in skeleton/tests/test_boundary.py stops it
      runtime a function in skeleton/roadleak_d raises or makes the violation unrepresentable
      test    no skeleton code owns it; the named module is where it would live and a test would check it
      human   a person must decide or do it
      none    no module can own it, with the reason in notes
    skeleton_backed is yes exactly for type, import and runtime rows.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

SRC = Path("/tmp/rd/requirements.md")
OUT = Path("/tmp/rd/design-D3/trace.csv")

# module, mechanism, note  for every requirement the skeleton really implements today
BACKED: dict[str, tuple[str, str, str]] = {
    "R001": ("provenance/run.py", "type", "Run -> Preregistered; functions after prereg-v1 take Preregistered (typecheck T4)"),
    "R006": ("imputation/__init__.py", "runtime", "counterfactual_imputation writes L_M(clean)+sigma*eps on the erased region only"),
    "R007": ("step7/imputations.py", "runtime", "ActualImputation adds scale*L_M(delta) to z_cf"),
    "R008": ("step7/selfcheck.py", "runtime", "compares with real Quantus NLI of the shortcut image, 1e-9"),
    "R009": ("step7/imputations.py", "runtime", "scale is a constructor argument of ActualImputation"),
    "R010": ("imputation/_nli.py", "runtime", "solve() calls noisy_linear_imputation with noise=0"),
    "R012": ("imputation/_nli.py", "import", "the only quantus import besides selfcheck (audit B3)"),
    "R013": ("imputation/_nli.py", "runtime", "noise=0.0 is hard-wired in solve()"),
    "R014": ("types.py", "runtime", "draw_stored_noise uses our SeedSequence; _nli restores the global RNG state"),
    "R016": ("scoring/cells.py", "runtime", "a non float64 imputation output raises"),
    "R017": ("scoring/cells.py", "runtime", "one astype(float32) line, audit B4 keeps it there"),
    "R019": ("tests/test_boundary.py", "import", "audit B3 refuses any quantus import outside two files and any .ROAD"),
    "R021": ("scoring/cells.py", "runtime", "_score_cell is the loop; rows are per image pair"),
    "R022": ("types.py", "runtime", "erased_count = int(n_pix*k/100)"),
    "R023": ("types.py", "runtime", "erased_region breaks ties with a per-pair seed"),
    "R035": ("scoring/cells.py", "runtime", "_guard decides which imputation may be scored in which phase"),
    "R038": ("provenance/run.py", "runtime", "Run.new takes the next free run-NNN"),
    "R039": ("paths.py", "runtime", "all output names in one module, by content"),
    "R040": ("provenance/prereg.py", "runtime", "Prereg is the only reader of configs/prereg.yaml"),
    "R048": ("imputation/__init__.py", "runtime", "identity_gap, float64 only"),
    "R049": ("types.py", "runtime", "erased_count"),
    "R052": ("paths.py", "runtime", "checks/identity.json and checks/impl-compare.json are named here"),
    "R057": ("provenance/run.py", "test", "Step 1 success is not a precondition type in D; a Step 3 entry test would check it"),
    "R064": ("imputation/__init__.py", "runtime", "leaked_part_size returns a scalar; the array never leaves"),
    "R067": ("paths.py", "runtime", "checks/exposure.json"),
    "R084": ("scoring/cells.py", "type", "score_cells overloads: a leaked imputation needs a clearance (typecheck T2)"),
    "R100": ("paths.py", "runtime", "models/gate.json"),
    "R103": ("provenance/lock/write.py", "runtime", "select_gate_passed derives the list by rule; no subset argument"),
    "R105": ("provenance/lock/write.py", "runtime", "same; write_lock has no model parameter"),
    "R111": ("scoring/cells.py", "runtime", "pre-lock the only scorable imputation is CounterfactualImputation"),
    "R112": ("types.py", "runtime", "RoadRow has no array column; nothing writes a fill"),
    "R119": ("paths.py", "runtime", "scores/counterfactual, pairs.json"),
    "R121": ("scoring/collect.py", "runtime", "collect checks every expected cell and its row count"),
    "R124": ("scoring/collect.py", "runtime", "a missing cell raises RowCountError instead of shrinking the mean"),
    "R128": ("provenance/lock/schema.py", "runtime", "summary_range_sha256 only"),
    "R129": ("provenance/lock/schema.py", "runtime", "equivalence_bound"),
    "R130": ("provenance/lock/schema.py", "runtime", "gate_passed_models with a checkpoint sha256 each"),
    "R131": ("provenance/lock/schema.py", "runtime", "pairs_sha256, checked against the tag blob"),
    "R132": ("provenance/lock/schema.py", "runtime", "direction_prediction"),
    "R133": ("provenance/lock/schema.py", "runtime", "placebo_size_rule"),
    "R135": ("provenance/lock/write.py", "runtime", "write_once(out/<run>/lock.json)"),
    "R136": ("provenance/lock/verify.py", "runtime", "require_push compares the local and remote tag"),
    "R137": ("provenance/lock/verify.py", "runtime", "tag blob vs working tree for lock.json and pairs.json"),
    "R138": ("provenance/lock/write.py", "runtime", "gate shortfall raises and sends you back to Step 4"),
    "R139": ("provenance/lock/schema.py", "runtime", "locked_paths covers imputation, scoring, step7, analysis/verdict.py (D2)"),
    "R140": ("run_step7.py", "runtime", "verify_delta_lock is the first call"),
    "R141": ("run_step7.py", "runtime", "scales argument builds ActualImputation 0.5 and 1"),
    "R142": ("step7/imputations.py", "runtime", "PlaceboImputation, same erased region and epsilon"),
    "R143": ("run_step7.py", "runtime", "models includes the negative control role from the locked list"),
    "R144": ("run_step7.py", "runtime", "noise seeds and sigma come from the caller's prereg values"),
    "R145": ("scoring/cells.py", "runtime", "scale 0 rows stay the Step 5 counterfactual shards"),
    "R146": ("paths.py", "runtime", "scores/actual"),
    "R147": ("scoring/collect.py", "runtime", "collect over the three imputations and both roles"),
    "R148": ("step7/selfcheck.py", "runtime", "100 random rows against real Quantus, tolerance 1e-9 (D4)"),
    "R149": ("step7/selfcheck.py", "runtime", "SelfCheckError stops run_step7 before any scoring"),
    "R164": ("analysis/verdict.py", "test", "stub; the verdict table is a locked path but not implemented"),
    "R169": ("step7/__init__.py", "import", "the package raises ImportError for any importer but run_step7"),
    "R170": ("scoring/cells.py", "runtime", "Step 5 cannot build a leaked imputation at all"),
    "R171": ("step7/imputations.py", "type", "LeakedImputation.__init__ needs a clearance and the subclass must live in step7 (T1)"),
    "R173": ("provenance/lock/verify.py", "runtime", "tag_commit raises when the tag is missing"),
    "R174": ("provenance/lock/verify.py", "runtime", "tag blob vs working tree"),
    "R175": ("provenance/lock/verify.py", "runtime", "git status --porcelain must be empty"),
    "R176": ("provenance/lock/verify.py", "runtime", "every check raises LockError"),
    "R177": ("provenance/lock/read.py", "runtime", "DeltaLockValues reads those four from the delta-lock blob"),
    "R178": ("provenance/lock/read.py", "runtime", "summary range from the prereg-v2 blob; SOURCE_TAG is the table"),
    "R180": ("scoring/cells.py", "runtime", "only the counterfactual path exists before the lock"),
    "R181": ("step7/imputations.py", "runtime", "both leaked imputations live in step7 and need a clearance"),
    "R182": ("types.py", "runtime", "an imputation receives only its own pair; the kept-region check refuses a foreign leak"),
    "R186": ("types.py", "runtime", "RoadRow stores p_correct, the probability"),
    "R199": ("scoring/cells.py", "runtime", "no fill is written; shards hold RoadRow columns only"),
    "R213": ("scoring/cells.py", "runtime", "the loop owns the erased region and the epsilon and hands z_cf over"),
    "R223": ("analysis/pairs.py", "runtime", "pairs.json is written in Step 5 from counterfactual scores only"),
    "R225": ("provenance/lock/schema.py", "runtime", "n_certain and n_uncertain are fields of pairs.json"),
    "R276": ("provenance/prereg.py", "runtime", "SOURCE_TAG maps each value to its owning tag"),
    "R287": ("types.py", "runtime", "apply_shortcut with WATERMARK_COLOR, bottom right, alpha blending"),
    "R290": ("types.py", "human", "pc is a dataset decision; the descriptor only records the watermark"),
    "R298": ("types.py", "runtime", "erased_count and the per-pair tie seed"),
    "R300": ("types.py", "runtime", "draw_stored_noise is called once per (seed, pair, k) by the loop"),
    "R301": ("scoring/cells.py", "runtime", "float64 everywhere, one float32 cast at the model input"),
    "R302": ("imputation/_nli.py", "runtime", "the weights are Quantus's own"),
    "R310": ("step7/imputations.py", "runtime", "implemented for measure=l2_total_on_erased; any other rule raises"),
    "R311": ("provenance/lock/write.py", "runtime", "placebo_size_rule is locked and read back from the tag"),
    "R325": ("tests/test_boundary.py", "import", "audit B1/B2: _nli and step7 are reachable only from imputation and step7"),
    "R334": ("step7/__init__.py", "import", "the physical seal plus the clearance"),
    "R335": ("provenance/lock/verify.py", "runtime", "tag and blob checks"),
    "R336": ("imputation/__init__.py", "runtime", "pre-lock code can get the size of the leaked part, never the array"),
    "R337": ("imputation/__init__.py", "runtime", "counterfactual_imputation = solve(noise=0) + stored epsilon"),
    "R338": ("scoring/cells.py", "runtime", "float64 check in the loop"),
    "R339": ("scoring/cells.py", "runtime", "one StoredNoise per (seed, pair, k) for every imputation"),
    "R340": ("scoring/cells.py", "import", "own loop; audit B3 refuses quantus.ROAD"),
    "R341": ("provenance/prereg.py", "runtime", "Prereg, Undecided, SOURCE_TAG"),
    "R343": ("provenance/run.py", "runtime", "write_once refuses an existing or committed path"),
    "R345": ("provenance/lock/write.py", "runtime", "the locked list is derived, and run_step7 demands exactly it"),
}

# requirements no module can own, with the reason
NONE: dict[str, str] = {
    "R036": "the document does not define the minimum reportable result of a step",
    "R160": "a human can always retype a number into prose; only a report generator would help",
    "R183": "the document itself admits this cannot be blocked; D narrows it (attacks I1, hand-made imputation)",
    "R200": "a performance suggestion, not a rule, and the shape of the batched solve is not fixed",
    "R342": "no module owns a commit message; the prereg-change skill and the reviewer do",
    "R344": "same as R160 for notes",
}

STEP_MODULE = {
    "Step 0": "provenance/prereg.py", "Step 1": "imputation/__init__.py", "Step 2": "imputation/__init__.py",
    "Step 3": "models/ (stub), attribution/ (stub)", "Step 4": "models/ (stub)",
    "Step 5": "scoring/, analysis/pairs.py", "Step 6": "provenance/lock/", "Step 7": "step7/, run_step7.py",
    "Step 8": "analysis/ (stub)", "Step 9": "analysis/verdict.py (stub)",
}
SECTION_MODULE = [
    ("머리말", "provenance/prereg.py"), ("1절", "imputation/__init__.py"), ("2절", "imputation/_nli.py, scoring/cells.py"),
    ("3절 도입", "paths.py, provenance/run.py"), ("3.2절", "step7/, provenance/lock/verify.py"),
    ("3.3절", "docs only"), ("3.4절", "docs only"), ("4절", "analysis/ (stub)"), ("5절", "configs/prereg.yaml"),
    ("6절", "open question"), ("AGENTS.md", "AGENTS.md"), ("의존관계", "provenance/run.py"),
]
KIND_DEFAULT = {"INVARIANT": "test", "COMPUTE": "test", "ARTIFACT": "test", "GATE": "test",
                "STAT": "test", "DECISION": "human", "PROCESS": "human"}


def module_for(section: str) -> str:
    for key, mod in STEP_MODULE.items():
        if section.startswith(key):
            return mod
    for key, mod in SECTION_MODULE:
        if section.startswith(key):
            return mod
    return "open question"


def main() -> None:
    rows = []
    for line in SRC.read_text().splitlines():
        m = re.match(r"\|\s*(R\d{3})\s*\|([^|]*)\|([^|]*)\|\s*(\w+)\s*\|\s*([^|]*)\|", line)
        if not m:
            continue
        rid, section, text, kind, enforce = (x.strip() for x in m.groups())
        if any(r["req_id"] == rid for r in rows):
            continue
        if rid in BACKED:
            module, mech, note = BACKED[rid]
        elif rid in NONE:
            module, mech, note = "open question", "none", NONE[rid]
        else:
            module = module_for(section)
            unclear = enforce.startswith("UNCLEAR")
            mech = "human" if unclear else KIND_DEFAULT.get(kind, "human")
            note = ("the document leaves this open: " + enforce.split(":", 1)[1].strip()[:90]) if unclear else {
                "test": f"not built in the skeleton; it belongs in {module} and a test would check it",
                "human": "a person decides or does this",
            }[mech]
        rows.append({"req_id": rid, "module": module, "mechanism": mech, "notes": note,
                     "skeleton_backed": "yes" if mech in ("type", "import", "runtime") else "no"})
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["req_id", "module", "mechanism", "notes", "skeleton_backed"])
        w.writeheader()
        w.writerows(rows)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["mechanism"]] = counts.get(r["mechanism"], 0) + 1
    print(f"rows {len(rows)}  {counts}  skeleton_backed yes "
          f"{sum(r['skeleton_backed'] == 'yes' for r in rows)}")


if __name__ == "__main__":
    main()
