---------------------------- MODULE Step7Resume ----------------------------
(* Step 7 of the ROAD leak experiment: score the leaked imputations, then write
   the shard manifest, which carries the Quantus self check result. A process can
   die between any two steps, and running Step 7 again must pick up where it
   stopped.
   Every action names the code it stands for (paths are repo-relative). *)
EXTENDS Naturals

CONSTANT N            \* number of cells (imputation x model x noise seed x ranking)

Cells == 1..N

VARIABLES
  pc,        \* where run_step7 is: "idle" "scoring" "manifest" "done" "crashed" "refused" "committed"
  shard,     \* shard[c]: "absent" | "tmp" (written, not yet os.replace'd) | "done"
  manifest   \* out/<run>/scores/actual/manifest.json with the self check inside:
             \* "absent" | "tmp" | "untracked" | "committed"

vars == <<pc, shard, manifest>>

(* provenance/gitio.py dirty(): `git status --porcelain`. Parquet shards and every
   *.tmp file are git-ignored (.gitignore: out/** then !out/**/*.json), so only a
   json file that exists and is not committed makes the tree dirty. The manifest is
   the only json Step 7 writes. *)
Dirty == manifest = "untracked"

(* run.py Run.write_once: refuses a file that exists, so "exists" means the final
   name is on disk; a leftover .tmp does not count. *)
Exists(f) == f \in {"untracked", "committed"}

NextCell == IF \E c \in Cells : shard[c] # "done"
            THEN CHOOSE c \in Cells : shard[c] # "done" /\ \A d \in Cells : d < c => shard[d] = "done"
            ELSE 0

Init == /\ pc = "idle"
        /\ shard = [c \in Cells |-> "absent"]
        /\ manifest = "absent"

(* run_step7.py run_step7: verify_delta_lock(...), then the clearance rechecks before any
   write: read-only counterfactual preflight, then run_selfcheck builds
   ActualImputation and leaked_imputations builds
   every LeakedImputation, and each __init__ calls clearance.recheck
   (imputation/__init__.py LeakedImputation). verify.py raises LockError on a dirty
   tree. No file is written in between, so this is one step. *)
StartOk      == /\ pc \in {"idle", "crashed"} /\ ~Dirty
                /\ pc' = "scoring" /\ UNCHANGED <<shard, manifest>>
StartRefused == /\ pc \in {"idle", "crashed"} /\ Dirty
                /\ pc' = "refused" /\ UNCHANGED <<shard, manifest>>

(* scoring/cells.py score_cells: shard_state skips a finished shard; otherwise
   _score_cell and run.write_once: tmp.write_bytes (WriteTmp) then os.replace
   (Replace). The guard's recheck runs once per score_cells call and sees the
   same clean tree, so it adds no state. *)
WriteTmp == /\ pc = "scoring" /\ NextCell # 0
            /\ shard' = [shard EXCEPT ![NextCell] = "tmp"]
            /\ UNCHANGED <<pc, manifest>>
Replace  == /\ pc = "scoring" /\ NextCell # 0 /\ shard[NextCell] = "tmp"
            /\ shard' = [shard EXCEPT ![NextCell] = "done"]
            /\ UNCHANGED <<pc, manifest>>
CellsDone == /\ pc = "scoring" /\ NextCell = 0
             /\ pc' = "manifest" /\ UNCHANGED <<shard, manifest>>

(* run_step7.py run_step7 final block: `if finish and not reg.exists(paths.ACTUAL_MANIFEST):
   write_manifest(reg, "actual", labels=..., selfcheck=result)`, which hashes every
   *.parquet shard and calls write_once (scoring/collect.py write_manifest). *)
ManifestSkip    == /\ pc = "manifest" /\ Exists(manifest)
                   /\ pc' = "done" /\ UNCHANGED <<shard, manifest>>
ManifestTmp     == /\ pc = "manifest" /\ manifest \in {"absent", "tmp"}
                   /\ manifest' = "tmp" /\ UNCHANGED <<pc, shard>>
ManifestReplace == /\ pc = "manifest" /\ manifest = "tmp"
                   /\ manifest' = "untracked" /\ pc' = "done" /\ UNCHANGED shard

(* The process dies (kill, OOM, power) at any point while run_step7 runs. Files on
   disk stay as they are. *)
Crash == /\ pc \in {"scoring", "manifest"}
         /\ pc' = "crashed" /\ UNCHANGED <<shard, manifest>>

(* The human step after a finished run: `git add` and commit the manifest
   (run_step7.py docstring: "hand it to the human to commit"). *)
HumanCommits == /\ pc = "done"
                /\ manifest' = IF manifest = "untracked" THEN "committed" ELSE manifest
                /\ pc' = "committed" /\ UNCHANGED shard

Finished == pc \in {"committed", "refused"} /\ UNCHANGED vars

Next == StartOk \/ StartRefused \/ WriteTmp \/ Replace \/ CellsDone
        \/ ManifestSkip \/ ManifestTmp \/ ManifestReplace
        \/ Crash \/ HumanCommits \/ Finished

Spec == Init /\ [][Next]_vars

TypeOK == /\ pc \in {"idle", "scoring", "manifest", "done", "crashed", "refused", "committed"}
          /\ shard \in [Cells -> {"absent", "tmp", "done"}]
          /\ manifest \in {"absent", "tmp", "untracked", "committed"}

(* P1. A manifest on disk means Step 7 finished: every cell's shard is in place.
   The self check result is a field of that same file, so it is recorded too. *)
ManifestMeansComplete == Exists(manifest) => \A c \in Cells : shard[c] = "done"

(* P2. Running Step 7 again after it died is never refused: the run picks up
   where it stopped without a human touching git (run_step7.py module docstring). *)
ResumeNeverRefused == pc # "refused"
=============================================================================
