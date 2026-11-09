---------------------------- MODULE Step7Resume ----------------------------
(* Step 7 of the ROAD leak experiment: score the leaked imputations, write the
   self check, then write the shard manifest. A process can die between any two
   steps, and running Step 7 again must pick up where it stopped.
   Every action names the code it stands for (paths are repo-relative). *)
EXTENDS Naturals

CONSTANT N            \* number of cells (imputation x model x noise seed x ranking)

Cells == 1..N

VARIABLES
  pc,        \* where run_step7 is: "idle" "scoring" "selfcheck" "manifest" "done" "crashed" "refused" "committed"
  shard,     \* shard[c]: "absent" | "tmp" (written, not yet os.replace'd) | "done"
  selfcheck, \* out/<run>/checks/step7-selfcheck.json: "absent" | "tmp" | "untracked" | "committed"
  manifest   \* out/<run>/scores/actual/manifest.json:  same values as selfcheck

vars == <<pc, shard, selfcheck, manifest>>

(* provenance/gitio.py dirty(): `git status --porcelain`. Parquet shards and every
   *.tmp file are git-ignored (.gitignore: out/** then !out/**/*.json), so only a
   json file that exists and is not committed makes the tree dirty. *)
Dirty == selfcheck = "untracked" \/ manifest = "untracked"

(* run.py Run.write_once: refuses a file that exists, so "exists" means the final
   name is on disk; a leftover .tmp does not count. *)
Exists(f) == f \in {"untracked", "committed"}

NextCell == IF \E c \in Cells : shard[c] # "done"
            THEN CHOOSE c \in Cells : shard[c] # "done" /\ \A d \in Cells : d < c => shard[d] = "done"
            ELSE 0

Init == /\ pc = "idle"
        /\ shard = [c \in Cells |-> "absent"]
        /\ selfcheck = "absent"
        /\ manifest = "absent"

(* run_step7.py:44 verify_delta_lock(...), then the clearance rechecks before any
   write: :56 run_selfcheck builds ActualImputation, :57 leaked_imputations builds
   every LeakedImputation, and each __init__ calls clearance.recheck
   (imputation/__init__.py LeakedImputation). verify.py raises LockError on a dirty
   tree. No file is written in between, so this is one step. *)
StartOk      == /\ pc \in {"idle", "crashed"} /\ ~Dirty
                /\ pc' = "scoring" /\ UNCHANGED <<shard, selfcheck, manifest>>
StartRefused == /\ pc \in {"idle", "crashed"} /\ Dirty
                /\ pc' = "refused" /\ UNCHANGED <<shard, selfcheck, manifest>>

(* scoring/cells.py score_cells: shard_state skips a finished shard; otherwise
   _score_cell and run.write_once: tmp.write_bytes (WriteTmp) then os.replace
   (Replace). The guard's recheck runs once per score_cells call and sees the
   same clean tree, so it adds no state. *)
WriteTmp == /\ pc = "scoring" /\ NextCell # 0
            /\ shard' = [shard EXCEPT ![NextCell] = "tmp"]
            /\ UNCHANGED <<pc, selfcheck, manifest>>
Replace  == /\ pc = "scoring" /\ NextCell # 0 /\ shard[NextCell] = "tmp"
            /\ shard' = [shard EXCEPT ![NextCell] = "done"]
            /\ UNCHANGED <<pc, selfcheck, manifest>>
CellsDone == /\ pc = "scoring" /\ NextCell = 0
             /\ pc' = "selfcheck" /\ UNCHANGED <<shard, selfcheck, manifest>>

(* run_step7.py:70-71: `if not reg.exists(paths.SELFCHECK): reg.write_once(SELFCHECK, ...)`. *)
SelfcheckSkip    == /\ pc = "selfcheck" /\ Exists(selfcheck)
                    /\ pc' = "manifest" /\ UNCHANGED <<shard, selfcheck, manifest>>
SelfcheckTmp     == /\ pc = "selfcheck" /\ selfcheck \in {"absent", "tmp"}
                    /\ selfcheck' = "tmp" /\ UNCHANGED <<pc, shard, manifest>>
SelfcheckReplace == /\ pc = "selfcheck" /\ selfcheck = "tmp"
                    /\ selfcheck' = "untracked" /\ pc' = "manifest" /\ UNCHANGED <<shard, manifest>>

(* run_step7.py:72-75: `if not reg.exists(paths.ACTUAL_MANIFEST): write_manifest(reg, "actual", labels=...)`,
   which hashes every *.parquet shard and calls write_once (scoring/collect.py write_manifest). *)
ManifestSkip    == /\ pc = "manifest" /\ Exists(manifest)
                   /\ pc' = "done" /\ UNCHANGED <<shard, selfcheck, manifest>>
ManifestTmp     == /\ pc = "manifest" /\ manifest \in {"absent", "tmp"}
                   /\ manifest' = "tmp" /\ UNCHANGED <<pc, shard, selfcheck>>
ManifestReplace == /\ pc = "manifest" /\ manifest = "tmp"
                   /\ manifest' = "untracked" /\ pc' = "done" /\ UNCHANGED <<shard, selfcheck>>

(* The process dies (kill, OOM, power) at any point while run_step7 runs. Files on
   disk stay as they are. *)
Crash == /\ pc \in {"scoring", "selfcheck", "manifest"}
         /\ pc' = "crashed" /\ UNCHANGED <<shard, selfcheck, manifest>>

(* The human step after a finished run: `git add` and commit the json files
   (run_step7.py docstring: "hand it to the human to commit"). *)
HumanCommits == /\ pc = "done"
                /\ selfcheck' = IF selfcheck = "untracked" THEN "committed" ELSE selfcheck
                /\ manifest' = IF manifest = "untracked" THEN "committed" ELSE manifest
                /\ pc' = "committed" /\ UNCHANGED shard

Finished == pc \in {"committed", "refused"} /\ UNCHANGED vars

Next == StartOk \/ StartRefused \/ WriteTmp \/ Replace \/ CellsDone
        \/ SelfcheckSkip \/ SelfcheckTmp \/ SelfcheckReplace
        \/ ManifestSkip \/ ManifestTmp \/ ManifestReplace
        \/ Crash \/ HumanCommits \/ Finished

Spec == Init /\ [][Next]_vars

TypeOK == /\ pc \in {"idle", "scoring", "selfcheck", "manifest", "done", "crashed", "refused", "committed"}
          /\ shard \in [Cells -> {"absent", "tmp", "done"}]
          /\ selfcheck \in {"absent", "tmp", "untracked", "committed"}
          /\ manifest \in {"absent", "tmp", "untracked", "committed"}

(* P1. A manifest on disk means Step 7 finished: every cell's shard is in place
   and the self check is recorded. *)
ManifestMeansComplete == Exists(manifest) => (\A c \in Cells : shard[c] = "done") /\ Exists(selfcheck)

(* P2. Running Step 7 again after it died is never refused: the run picks up
   where it stopped without a human touching git (run_step7.py:68-69 comment). *)
ResumeNeverRefused == pc # "refused"
=============================================================================
