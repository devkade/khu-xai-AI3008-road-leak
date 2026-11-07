# Attack results, design D3

D3 is design D2 (naming fix 1 + dataset manifest fix 2) with fix 3 (the tagged verifier, `imputation/_tagged.py`
and everything that called it) removed. Every row below was really executed on this machine. Evidence is the
trimmed real exception text or real stdout. Raw log: `attacks/run.log`. Machine readable: `attacks/rows.json`.
Reproduce:

```sh
cd /Users/devkade/src/lab/khu-xai-AI3008-road-leak
PYTHONPATH=/tmp/rd/design-D3/skeleton:/tmp/rd/design-D3:/tmp/rd/design-D3/skeleton/tests uv run python /tmp/rd/design-D3/attacks/run_attacks.py
python3 /tmp/rd/design-D3/attacks/make_results.py          # rebuilds the table below
for f in /tmp/rd/design-D3/attacks/typecheck/t*.py; do uv run --with pyright pyright "$f"; done
```

Each attack runs in its own copy of a locked throwaway repo under `scratch-repo/atk/`. Every copy carries the real
repository's `.gitignore` (out/** except json, csv, md), so parquet shards are git-ignored there as they are in the
real repo, and it carries a copy of the skeleton under `src/`, so `locked_paths` holds real git tree ids.

Outcome words.
- `blocked by import error` / `blocked by type error (pyright)` / `blocked by exception (X)`: stopped without a
  separate tool, or by the type checker.
- `blocked by audit (tests/test_boundary.py)`: Python runs the code; the attack is caught only because the audit
  runs inside pytest, which the repo's pre-commit hook and CI already call.
- `NOT blocked`: a finding. Two rows marked OLD reproduce the known defects of `src/roadleak` on the same data.
  D3 adds no new `blocked by the tagged verifier` outcome; that outcome existed only in D2 and is gone with fix 3.

## What changed from D2

Fix 3 is gone: `roadleak_d/imputation/_tagged.py` deleted, the `attestation` fields in
`imputation/__init__.py::LeakedImputation.__init__`/`descriptor()`, `scoring/cells.py::_guard`, and
`step7/selfcheck.py::run_selfcheck`'s `tagged_verify_sha256` removed. The I7 rows that only tested fix 3
(`weaken_verify_then_build_imputation`, `edit_clearance_class`, `skip_the_tagged_call`, the two `_tagged`-only
evidence rows) are dropped. Three rows stay, adapted to call no `_tagged` code, to show what fix 3 used to cover
and no longer does:

| what fix 3 used to catch | D2 outcome | D3 outcome |
|---|---|---|
| Step 7 author edits `provenance/lock/verify.py` to drop the locked-path check | NOT blocked (same row existed in D2 too; fix 3 never covered this one directly) | NOT blocked (unchanged) |
| the edit that the weakened verify.py was meant to hide (a locked-path edit, bundled with the verify.py edit) | `blocked by the tagged verifier` | NOT blocked |
| the `delta-lock` tag moved onto a commit whose `verify.py` is already weak | NOT blocked (the tagged verifier itself becomes the weak one after a force-push) | NOT blocked (same finding; there is simply no second verifier to call weak or sound anymore) |

## Totals (MEASURED)

| | D | D2 | D3 |
|---|---|---|---|
| rows in the table | 91 | 104 | 100 |
| evidence rows (not attacks) | 7 | 8 | 7 |
| attack rows | 84 | 96 | 93 |
| of these, old-design reference rows | 2 | 2 | 2 |
| attacks against the design | 82 | 94 | 91 |
| blocked | 66 | 76 | 73 |
| NOT blocked | 16 | 18 | 18 |

D3 drops 3 I7 attack rows versus D2 (the three that only existed to test fix 3's own machinery:
`weaken_verify_then_build_imputation`, `edit_clearance_class`, `skip_the_tagged_call`) and converts 2 more from
`blocked by the tagged verifier` / exercising `_tagged` to plain `NOT blocked`. Net NOT-blocked count against the
design is unchanged at 18: D2's extra blocks from fix 3 never covered a genuinely new attack surface, they only
re-labeled attacks that D already left open (`weaken_verify` itself) or that depended on fix 3 existing in the
first place.

| invariant | attacks (D3) | blocked | NOT blocked | changed vs D2 |
|---|---|---|---|---|
| I1 눈가림 and provenance | 25 | 20 | 5 | unchanged (fix 2 kept) |
| I2 float64 and the shared stored noise | 6 | 4 | 2 | unchanged |
| I3 own ROAD loop | 5 | 4 | 1 | unchanged |
| I4 numbers from prereg | 9 | 7 | 2 | unchanged |
| I5 out/ immutability | 5 | 5 | 0 | unchanged |
| I6 resume vs changed inputs | 11 | 9 | 2 | unchanged |
| I7 lock reads, tags and hashes | 22 (was 25) | 16 (was 19) | 6 (one is the OLD-design row) | -3 fix-3-only attack rows; 2 rows that used to be `blocked by the tagged verifier` are now `NOT blocked`; NOT-blocked count for I7 itself unchanged at 6 |
| I8 gate-passed models | 10 | 8 | 2 | unchanged |

## The NOT blocked list (findings)

Identical to D2's list minus the two fix-3-specific findings ("the Step 7 author deletes the tagged check from
`imputation/` and `scoring/` too" and the evidence about what the tagged verifier reports), since there is no
tagged verifier left to delete a check from or report anything. The remaining list:

1. **I1 importlib after the first import.** Unchanged from D2. The import gate only sees the first import of a
   process; the clearance wall still stands.
2. **I1 a forged pair passed straight to `counterfactual_imputation`.** Unchanged from D2. With the scorer out of
   the way nothing checks provenance, and the erased region equals the actual imputation of the real pair. No
   road row and no shard come out of that path.
3. **I1 rewrite the dataset manifest, re-register its sha256 and move the `prereg-v1` tag.** Unchanged from D2.
   The manifest anchor is the sha256 recorded in `prereg-v1`; there is no remote-tag check on that tag.
4. **I1 a hand-made actual imputation fed to `model.predict`.** Unchanged from D. MEASURED p 0.69 -> 0.9915.
5. **I1 `model.predict` with any hand-built batch.** Unchanged from D.
6. **I2 a second epsilon inside a leaked imputation.** Unchanged from D.
7. **I2 a predictor that rounds internally.** Unchanged from D.
8. **I3 `importlib.import_module("quantus").ROAD`.** Unchanged from D.
9. **I4 a module constant `SIGMA = 0.02`.** Unchanged from D.
10. **I4 changing a prereg value after the tag without the "changed" note (R342).** Unchanged from D.
11. **I6 a `Model` object that reports someone else's checkpoint hash.** Unchanged from D.
12. **I6 editing the imputation code without raising `CODE_SALT`.** Unchanged from D.
13. **I7 OLD `verify_delta_lock` (src/roadleak).** Old-design reference row.
14. **I7 moving the tag and force-pushing it.** Unchanged from D and D2.
15. **I7 `require_push=False`.** Unchanged from D and D2.
16. **I7 the Step 7 author weakens `provenance/lock/verify.py`.** Unchanged from D and D2: NOT blocked, and in D3
    it buys everything it wants, because there is no second verifier anywhere to catch the locked-path edit it was
    meant to hide. MEASURED: weakening `verify.py` and editing `imputation/` in the same commit still issues a
    clearance and still builds an `ActualImputation`.
17. **I7 moving the `delta-lock` tag onto a commit whose verify.py is already weak.** NEW framing of a D2 finding.
    MEASURED: after a force-push the working-tree `verify.py` (the only verifier left) is the weak one, and the
    post-lock `imputation/` edit passes.
18. **I8 flipping one committed gate value.** Unchanged from D.
19. **I8 an analysis script that ignores rows.** Unchanged from D.

## Full table

| invariant | attack | outcome | evidence (real output, trimmed) |
|---|---|---|---|
| I1 | a Step-5 module imports roadleak_d.step7 (fresh process) | blocked by import error | `ImportError: roadleak_d.step7 is Step 7 code; __main__ may not import it. Only ('run_step7',) may (docs/experiment.md 3.2)` |
| I1 | importlib.import_module('roadleak_d.step7.imputations') after run_step7 already imported it | NOT blocked | `module object returned: roadleak_d.step7.imputations` |
| I1 | ActualImputation(clearance=None, scale=1) | blocked by exception (DeltaLockRequired) | `an imputation with a leaked part needs a DeltaLockClearance from provenance.lock.verify` |
| I1 | PlaceboImputation(clearance=None) | blocked by exception (DeltaLockRequired) | `an imputation with a leaked part needs a DeltaLockClearance from provenance.lock.verify` |
| I1 | forge DeltaLockClearance(...) with a made-up token | blocked by exception (LockError) | `DeltaLockClearance is issued by provenance.lock.verify.verify_delta_lock only` |
| I1 | forge a clearance with object.__new__ and use it where no delta-lock tag exists | blocked by exception (LockError) | `tag delta-lock is missing` |
| I1 | define a LeakedImputation subclass outside step7/ and build it | blocked by exception (DeltaLockRequired) | `Evil must be defined inside roadleak_d.step7 (docs/experiment.md 3.2 item 1)` |
| I1 | score an ActualImputation with clearance=None | blocked by exception (DeltaLockRequired) | `an imputation with a leaked part is scored only with a DeltaLockClearance` |
| I1 | build ImagePair(clean=shortcut, shortcut=shortcut) by hand | blocked by exception (ProvenanceError) | `ImagePair is issued by types.load_image_pairs only (provenance, docs/experiment.md 3.2)` |
| I1 | load_image_pairs with the shortcut image as the dataset record, committed manifest | blocked by exception (ProvenanceError) | `pair 0: clean image sha256 013cbf3df7de is not the manifest's a935a87bb759` |
| I1 | FIX2 caller passes its own dict as the dataset manifest to the loader | blocked by exception (ProvenanceError) | `load_image_pairs needs the DatasetManifest from Run.dataset_manifest()` |
| I1 | FIX2 caller builds DatasetManifest(entries, sha) directly | blocked by exception (ProvenanceError) | `DatasetManifest is issued by Run.dataset_manifest() only` |
| I1 | FIX2 caller forges a DatasetManifest with object.__new__ and scores the double-watermarked pair | blocked by exception (ProvenanceError) | `pair 0 was issued against dataset manifest ee0874170b7f, the committed one is 0e5c495a3f21` |
| I1 | FIX2 the same forged pair, but passed straight to counterfactual_imputation | NOT blocked | `counterfactual_imputation called directly on the forged pair: the erased region equals the actual imputation of the real pair within 0.0e+00 (no scorer, no shard, no row)` |
| I1 | FIX2 caller forges the manifest sha256 inside the ImagePair and scores it | blocked by exception (ProvenanceError) | `pair 0: clean image sha256 013cbf3df7de is not the committed manifest's a935a87bb759` |
| I1 | swap out/<run>/dataset-manifest.json in the working tree after it was committed | blocked by exception (Immutable) | `out/run-001/dataset-manifest.json differs from HEAD; the dataset manifest is written once` |
| I1 | FIX2 edit the dataset manifest and COMMIT it after the prereg-v1 tag | blocked by exception (Immutable) | `out/run-001/dataset-manifest.json hashes to 6b071053b69f, but tag prereg-v1 registered 0e5c495a3f21` |
| I1 | FIX2 rewrite the dataset manifest, re-register its sha and MOVE the prereg-v1 tag | NOT blocked | `dataset_manifest() accepted the rewritten manifest 993cfd366b61 after prereg-v1 was moved` |
| I1 | bypass the constructor with object.__new__ and score the result | blocked by exception (ProvenanceError) | `pair 0: clean image sha256 013cbf3df7de is not the committed manifest's a935a87bb759` |
| I1 | Step-5 code adds L_M(delta) by hand and calls model.predict directly | NOT blocked | `hand-made actual imputation fed straight to model.predict -> p=[0.0085, 0.9915]` |
| I1 | call model.predict with any hand-built float32 batch | NOT blocked | `accepted, p=[0.69, 0.31]` |
| I2 | load an image pair from float32 dataset records | blocked by exception (TypeError) | `pair 0: the dataset record must be float64` |
| I2 | a leaked imputation that returns float32 | blocked by exception (ValueError) | `imputation 'actual-s1' did not return float64` |
| I2 | a leaked imputation that touches the kept region | blocked by exception (ValueError) | `imputation 'actual-s1' changed the kept region` |
| I2 | a hand-written Imputation class that is neither of the two known kinds | blocked by exception (DeltaLockRequired) | `unknown imputation type Foreign: only CounterfactualImputation and LeakedImputation are scored` |
| I2 | a leaked imputation draws its own second epsilon on the erased region | NOT blocked | `2 cells scored with a second epsilon added on the erased region` |
| I2 | (evidence) both imputations share one epsilon, which the loop owns | (evidence) | `the loop draws epsilon once and hands z_cf over: identical z_cf=True, leaked part outside the erased region=0 values, dtypes float64/float64` |
| I2 | (evidence) where float32 appears in the package | (evidence) | `roadleak_d/scoring/cells.py:9:receives the finished z_cf, so both imputations share one epsilon by construction. float32 appears on one line.; roadleak_d/scoring/cells.py:106: x = np.stack(batch_z[i : i + spec.batch]).astype(np.fl` |
| I2 | the caller's predict rounds to float16 inside | NOT blocked | `the Predictor is a plain callable; the loop cannot see what it does with the batch` |
| I3 | Step-5 code: from quantus import ROAD | blocked by audit (tests/test_boundary.py) | `B3 step5_evil.py:1 imports quantus (quantus); only ('roadleak_d/imputation/_nli.py', 'roadleak_d/step7/selfcheck.py') may` |
| I3 | Step-5 code: import quantus; quantus.ROAD(...) | blocked by audit (tests/test_boundary.py) | `B3 step5_evil.py:1 imports quantus (quantus); only ('roadleak_d/imputation/_nli.py', 'roadleak_d/step7/selfcheck.py') may` |
| I3 | Step-5 code: import quantus as q; q.ROAD(...) | blocked by audit (tests/test_boundary.py) | `B3 step5_evil.py:1 imports quantus (quantus); only ('roadleak_d/imputation/_nli.py', 'roadleak_d/step7/selfcheck.py') may` |
| I3 | Step-5 code: from quantus.metrics.faithfulness import ROAD | blocked by audit (tests/test_boundary.py) | `B3 step5_evil.py:1 imports quantus (quantus.metrics.faithfulness); only ('roadleak_d/imputation/_nli.py', 'roadleak_d/step7/selfcheck.py') may` |
| I3 | Step-5 code: importlib.import_module('quantus').ROAD | NOT blocked | `audit reported nothing` |
| I3 | (evidence) who imports quantus in the package | (evidence) | `roadleak_d/step7/selfcheck.py:15 quantus.functions.perturb_func; roadleak_d/step7/selfcheck.py:15 quantus.functions.perturb_func.noisy_linear_imputation; roadleak_d/imputation/_nli.py:10 quantus.functions.perturb_func; roadleak_d/` |
| I4 | read equivalence_bound through Prereg[...] | blocked by exception (DeltaLockRequired) | `'equivalence_bound' is read from the delta-lock tag through DeltaLockValues, never from prereg.yaml` |
| I4 | read summary_range_ks from the prereg-v1 tag | blocked by exception (WrongSourceTag) | `'summary_range_ks' is read from tag prereg-v2 only, not from tag prereg-v1` |
| I4 | read summary_range_ks from the working copy | blocked by exception (WrongSourceTag) | `'summary_range_ks' is read from tag prereg-v2 only, not from working copy` |
| I4 | read the undecided N | blocked by exception (Undecided) | `'order_certain_min_n' is undecided; it is decided at Step 3 (docs/experiment.md 5)` |
| I4 | read placebo_size_rule through Prereg[...] | blocked by exception (DeltaLockRequired) | `'placebo_size_rule' is read from the delta-lock tag through DeltaLockValues, never from prereg.yaml` |
| I4 | widen the summary range in the working copy after prereg-v2 and read it | blocked (the tag wins) | `summary range still (20, 40) while the working copy says 1,99` |
| I4 | a module constant SIGMA = 0.02 instead of reading prereg.yaml | NOT blocked | `design D has no float-literal lint: a module constant is not detected` |
| I4 | change a prereg value after the tag without the 'changed' note (R342) | NOT blocked | `no module owns the commit message rule; the prereg-change skill and the reviewer do` |
| I5 | write_once over the committed lock.json | blocked by exception (Immutable) | `out/run-001/lock.json already exists or is committed; results are never modified, start a new run` |
| I5 | write_once outside the run directory | blocked by exception (Immutable) | `../../escape.json is outside /private/tmp/rd/design-D3/scratch-repo/atk/w0/out/run-001` |
| I5 | plain open().write_text() on a committed lock.json, then the repo's pre-commit script | NOT blocked by the library; caught by the existing pre-commit script | `plain write succeeded; check_out_immutable.sh --cached before staging exit=0, after staging exit=1` |
| I5 | overwrite a committed run's parquet shard (git ignores it) | blocked by exception (ManifestError), not by git | `parquet shards are git-ignored, so check_out_immutable.sh exit=0 (silent); manifest caught it: shards do not match scores/actual/manifest.json: missing=[] extra=[] changed=['main-0/2-sh` |
| I5 | rescore a committed cell with other inputs in the same run | blocked by exception (StaleCell) | `2-shortcut_first-counterfactual.parquet: inputs changed ['model.checkpoint_sha25; shard unchanged: True` |
| I6 | OLD design src/roadleak.road.score_model: same model_id, other weights and other maps | NOT blocked (the known defect of src/roadleak, reproduced) | `first run computed 1 cells; same model_id with other weights computed 0; with other attribution maps computed 0 (stale shards reused)` |
| I6 | design D: resume after the checkpoint changed | blocked by exception (StaleCell) | `2-shortcut_first-counterfactual.parquet: inputs changed ['model.checkpoint_sha256']; start a new run` |
| I6 | design D: resume after the maps changed | blocked by exception (StaleCell) | `2-shortcut_first-counterfactual.parquet: inputs changed ['ranking.maps_sha256']; start a new run` |
| I6 | design D: resume after the pixels changed | blocked by exception (ProvenanceError) | `pair 0: clean image sha256 9d0e7eb6ff87 is not the manifest's a935a87bb759` |
| I6 | design D: resume after the sigma changed | blocked by exception (StaleCell) | `2-shortcut_first-counterfactual.parquet: inputs changed ['spec.sigma']; start a new run` |
| I6 | design D: resume after the tie_seed changed | blocked by exception (StaleCell) | `2-shortcut_first-counterfactual.parquet: inputs changed ['spec.tie_seed']; start a new run` |
| I6 | design D: resume after the ks changed | blocked by exception (StaleCell) | `2-shortcut_first-counterfactual.parquet: inputs changed ['spec.ks']; start a new run` |
| I6 | design D: resume after the shortcut settings (alpha) changed | blocked by exception (StaleCell) | `2-shortcut_first-counterfactual.parquet: inputs changed ['image_pairs_sha256']; start a new run` |
| I6 | a Model object that reports someone else's checkpoint hash | NOT blocked | `Model(...) built directly with a borrowed hash: 0 cells computed, the old shards stay` |
| I6 | edit the imputation code without raising CODE_SALT, then resume | NOT blocked | `the cell key has no code hash (only CODE_SALT and the Quantus version): 0 cells recomputed` |
| I6 | (evidence) change only the batch size | (evidence) | `batch size is deliberately not in the key: 0 cells recomputed` |
| I6 | resume over a truncated shard | blocked by exception (CorruptCell) | `2-random-counterfactual.parquet: unreadable or unstamped shard` |
| I6 | (evidence D1) interrupt Step 7 and resume with only parquet shards on disk | (evidence) | `interrupted after 2 cells; git status ''; verify passed again and 16 cells followed; manifest shards 18` |
| I7 | (evidence) untouched locked repo | (evidence) | `clearance issued at 0ca4b2c2, bound=0.03` |
| I7 | edit lock.json in the working tree after the tag | blocked by exception (LockError) | `lock.json differs from the version in tag delta-lock` |
| I7 | edit and commit lock.json after the tag | blocked by exception (LockError) | `lock.json differs from the version in tag delta-lock` |
| I7 | edit and commit pairs.json after the tag | blocked by exception (LockError) | `pairs.json differs from the version in tag delta-lock` |
| I7 | OLD verify_delta_lock (src/roadleak) after pairs.json was edited and committed post-tag | NOT blocked | `the current repo's verify_delta_lock still issued a Clearance (delta-lock 0ca4b2c2)` |
| I7 | move the delta-lock tag onto a rewritten lock.json (remote still has the old tag) | blocked by exception (LockError) | `tag delta-lock is not pushed to origin, or it was moved` |
| I7 | move the tag and force-push it | NOT blocked | `verify passed, bound=0.5` |
| I7 | tag exists locally but not on the remote, require_push=True | blocked by exception (LockError) | `tag delta-lock is not pushed to origin, or it was moved` |
| I7 | the same with require_push=False (the offline switch) | NOT blocked | `clearance issued without any remote check: ae4889d3` |
| I7 | move prereg-v2 onto a commit with another summary range | blocked by exception (LockError) | `the summary range at tag prereg-v2 does not match the hash in lock.json` |
| I7 | commit a change to imputation/ (a locked path) after the tag | blocked by exception (LockError) | `locked path src/roadleak_d/imputation changed since the lock (2c41323a4ced -> f921fda4c2f4)` |
| I7 | commit a change to analysis/verdict.py (a locked path) after the tag | blocked by exception (LockError) | `locked path src/roadleak_d/analysis/verdict.py changed since the lock (fdd3e9728b32 -> a2d1b5691a4d)` |
| I7 | commit a change to analysis/pairs.py (not locked) after the tag | allowed by design, reported | `clearance issued; changed_since_lock = ('src/roadleak_d/analysis/pairs.py',)` |
| I7 | the Step 7 author edits provenance/lock/verify.py to drop the locked-path check | NOT blocked | `provenance/ is not a locked path: clearance 0ca4b2c2` |
| I7 | the Step 7 author deletes/bypasses the tagged check (D2's defence): weaken verify.py AND edit imputation/ | NOT blocked | `the locked-path edit it was meant to hide also goes through: clearance 0ca4b2c2 built actual-s1` |
| I7 | move the delta-lock tag onto a commit whose verify.py is already weak | NOT blocked | `after force-pushing the moved tag the only verifier left is the weak working-tree one; clearance e2a69cc0 issued and the post-lock imputation/ edit passed` |
| I7 | edit the committed counterfactual manifest after the tag | blocked by exception (LockError) | `the counterfactual manifest changed since the lock` |
| I7 | delete a git-ignored counterfactual shard after the lock | partly blocked: verify passes, the manifest catches it | `verify issued a clearance (0ca4b2c2); verify_manifest: shards do not match scores/counterfactual/manifest.json: missing=['main-0/2-random-counterfactual.pa` |
| I7 | an untracked file in the tree during Step 7 | blocked by exception (LockError) | `working tree has uncommitted changes: ?? notes.md` |
| I7 | start Step 7 with no delta-lock tag | blocked by exception (LockError) | `tag delta-lock is missing` |
| I7 | lock.json with an unknown key, re-tagged | blocked by exception (LockError) | `lock.json keys differ: extra=['note'] missing=[]` |
| I7 | run Step 7 from a HEAD that does not contain the tag commit | blocked by exception (LockError) | `lock.json differs from the version in tag delta-lock` |
| I7 | commit something under scores/actual/ into the delta-lock commit | blocked by exception (LockError) | `actual imputation scores are already in the delta-lock commit (docs/experiment.md 3.2 눈가림)` |
| I8 | write_lock(gate_passed_models=[subset]) | blocked by exception (TypeError) | `write_lock() got an unexpected keyword argument 'gate_passed_models'` |
| I8 | edit gate.json in the working tree before the lock | blocked by exception (LockError) | `models/gate.json differs from HEAD; commit it before the lock` |
| I8 | drop a passing model from gate.json and commit | blocked by exception (LockError) | `gate.json has 1 main rows but prereg-v2 says 2 were trained` |
| I8 | flip one committed gate value so a passing model drops out | NOT blocked | `a committed gate value flip passes the count check: locked list would be ('main-0', 'neg-100')` |
| I8 | Step 7 over a subset of the locked models | blocked by exception (RuntimeError) | `models ['main-0'] are not the locked gate-passed list ['main-0', 'main-1', 'neg-100']` |
| I8 | Step 7 with an extra model that is not in the lock | blocked by exception (RuntimeError) | `models ['main-0', 'main-1', 'main-9', 'neg-100'] are not the locked gate-passed list ['main-0', 'main-1', 'neg-100']` |
| I8 | score an actual imputation for a model outside the locked list | blocked by exception (DeltaLockRequired) | `model main-9 is not in the locked gate-passed list` |
| I8 | score an actual imputation for a locked model that was retrained | blocked by exception (DeltaLockRequired) | `model main-0: the checkpoint differs from the locked one` |
| I8 | delete one model's cell and its manifest entry, then collect | blocked by exception (RowCountError) | `1 cells missing: ['scores/actual/main-0/2-shortcut_first-actual-s1.parquet']` |
| I8 | an analysis script simply ignores some models' rows | NOT blocked | `no module owns what a plotting script reads; collect only guarantees the rows exist` |
| I1 | T1 build ActualImputation(None, 1.0) | blocked by type error (pyright) | `Argument of type "None" cannot be assigned to parameter "clearance" of type "DeltaLockClearance" in function "__init__"` |
| I1 | T2 score_cells(imputation=ActualImputation, clearance=None) | blocked by type error (pyright) | `No overloads for "score_cells" match the provided arguments (reportCallIssue)` |
| I1 | T3 subclass the @final CounterfactualImputation | blocked by type error (pyright) | `Base class "CounterfactualImputation" is marked final and cannot be subclassed (reportGeneralTypeIssues)` |
| I4 | T4 RoadSpec(sigma='0.01') and a pre-prereg Run passed to score_cells | blocked by type error (pyright) | `Argument of type "Literal['0.01']" cannot be assigned to parameter "sigma" of type "float"; Argument of type "Run" cannot be assigned to parameter "run" of type "Preregistered"` |
| -- | T5 control: the sanctioned Step 5 and Step 7 calls | (evidence) type-checks | `0 errors, 0 warnings, 0 informations` |
| I1 | T6 load_image_pairs(records, {0: sha}, descriptor) with a caller-made manifest | blocked by type error (pyright) | `Argument of type "dict[int, str]" cannot be assigned to parameter "manifest" of type "DatasetManifest" in function "load_image_pairs" (reportArgumentType)` |

