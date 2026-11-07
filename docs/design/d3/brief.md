# Brief for design D (the merged structure) skeleton, attacks and toy run

## Goal
Build and test a skeleton of a NEW codebase structure for executing docs/experiment.md. It merges the lessons of three earlier designs (A step-aligned, B data-flow, C thin typed core; see /tmp/rd/design-{A,B,C}/DESIGN.md and attacks/RESULTS.md). It is verified by actually attacking it and running a toy end-to-end. It is NOT the final implementation. Build only the three risky seams (S1 delta-lock, S2 resumable scoring key, S3 lock) plus the minimum around them.

HARD RULES. Never modify any file inside /Users/devkade/src/lab/khu-xai-AI3008-road-leak (read-only). Write only under /tmp/rd/design-D/. Run with the repo env: `cd /Users/devkade/src/lab/khu-xai-AI3008-road-leak && PYTHONPATH=/tmp/rd/design-D/skeleton uv run python <script>` (use `uv run --with pyright pyright ...` for type checks; if a tool cannot run, say so). Any git experiments happen in a throwaway repo under /tmp/rd/design-D/scratch-repo, which MUST be created with a copy of the repo's real .gitignore (it ignores out/** except *.json, *.csv, *.md, so parquet shards are ignored by git while small json files are not). This matters: earlier designs tested with scratch repos lacking that .gitignore.

## Read first (raw material, do not rely on summaries)
docs/experiment.md (full), GLOSSARY.md (the ledger of names), AGENTS.md, src/roadleak/ and tests/ (current code), /tmp/rd/requirements.md (348 requirements), /tmp/rd/design-{A,B,C}/DESIGN.md and attacks/RESULTS.md and skeleton/ (reuse good code by copying), /tmp/rd/BRIEF.md (the earlier shared brief; its output list and invariants I1-I8 still apply), /tmp/rd/changes/E1..E8 (real doc changes for replay).

## Naming (mandatory). Names come from GLOSSARY.md. Words in its _Avoid_ lines must not appear in code.
No `blind`, `blinding`, `photo`, `sample`, `marked`, `watermarked`. Use:
ImagePair(id, label, clean, shortcut) float64 (C,H,W); ErasedRegion; StoredNoise; Imputation (protocol), CounterfactualImputation, ActualImputation(scale), PlaceboImputation (no FillKind enum); AttributionMaps; RoadSpec; RoadRow; ModelRole{MAIN, PILOT, NEGATIVE_CONTROL}; DeltaLockClearance; DeltaLockValues; DeltaLockRequired (error); GatePassedModels; OrderCertainPairs; VerdictInput; Run; Preregistered; run_counterfactual_road; leaked_part_size; WATERMARK_COLOR, PLACEBO_COLOR. Keep the package name `step7/` (tests/test_invariants.py and the lock-delta skill assume it). If you need a concept not in GLOSSARY.md, list it in a NEW_TERMS section instead of silently inventing a name.

## Structure to build (package name `roadleak_d` to coexist with the old `roadleak`)
```
roadleak_d/
  types.py        ImagePair, ErasedRegion, StoredNoise, RoadSpec, RoadRow, ModelRole
  paths.py        output file names under out/<run>/ in one place
  provenance/     prereg.py (Prereg, Undecided, value->required-tag table), run.py (Run, Preregistered, write_once), gitio.py,
                  lock/ schema.py write.py read.py verify.py   (verify.py issues DeltaLockClearance; owned by the Step 6 author)
  imputation/     CounterfactualImputation, leaked_part_size (scalar only), identity_gap, _nli.py (private)
  scoring/        key.py (cell key = hash of inputs), cells.py (ROAD loop, shard writing), collect.py (row-count + manifest check)
  step7/          imputations.py (ActualImputation, PlaceboImputation), selfcheck.py   (physical seal; only run_step7.py outside may import it)
run_step7.py      the only file outside step7/ allowed to import step7
```
attribution/, models/, analysis/ can be stubs (an empty package with a docstring) except that analysis/pairs.py needs a tiny OrderCertainPairs writer for pairs.json.

## Decisions already taken (implement exactly)
D1 Resume vs clean tree: do NOT change the clean-tree rule. Parquet shards are git-ignored so they do not dirty the tree. Small json outputs (selfcheck result, manifest.json) are written once AFTER all Step 7 scoring and then committed, never mid-run. At the end of Step 7 write `manifest.json` holding the sha256 of every shard; `collect` verifies shards against it. Prove with a test that an interrupted-then-resumed Step 7 passes verify when only parquet shards are present.
D2 Locked code scope: lock.json records `locked_paths` with a tree hash each: imputation/, scoring/, step7/, analysis/verdict.py (stub file fine). Step 7 verify recomputes these hashes at HEAD and fails on mismatch. analysis/ other files and steps/ are NOT locked. Also make the report-side helper `changed_since_lock(paths)` that lists files changed after the delta-lock tag (so edits to unlocked analysis code are visible).
D3 verify location: provenance/lock/verify.py. step7/ calls it. DeltaLockClearance can be issued only there. A Step 7 author cannot weaken it without touching provenance/.
D4 Step 7 acceptance check: selfcheck.py must call quantus.functions.perturb_func.noisy_linear_imputation(shortcut_image, idx, noise=sigma) for real (save/restore numpy global RNG state), pick ~100 random (image pair, ranking, k, seed) rows across rankings and seeds, and compare the scale-1 ActualImputation with 1e-9 tolerance. NOT a comparison against your own solver.
D5 lock.json (out/<run>/lock.json) fields: schema_version, pairs_sha256, gate_passed_model_ids with checkpoint sha256 each, summary_range_sha256 (value read from the prereg-v2 tag), equivalence_bound, direction_prediction, placebo_size_rule, locked_paths(+hashes), counterfactual_manifest_sha256. pairs.json (out/<run>/pairs.json): list of {a, b, certain, counterfactual_diff_ci95}, plus n_certain and n_uncertain (uncertain pairs are KEPT with certain=false). Every value is read ONLY from its required tag (delta-lock for lock-owned values, prereg-v2 for summary range) via DeltaLockValues. Do NOT choose a value for N; read it from the prereg-v2 tag as an undecided-capable value.

## Close the known hole
All three earlier designs let pre-lock code build ImagePair(clean=shortcut_image, shortcut=shortcut_image) and score it with the counterfactual path, which yields an actual imputation. Fix it structurally: make the ImagePair constructor private and let only a loader issue it, recording a dataset-record sha256 of the clean image and the shortcut descriptor (watermark settings). The scorer must refuse an ImagePair whose provenance does not show shortcut = apply(shortcut_descriptor, clean) with clean matching its record. State honestly what still bypasses it.

## Required outputs in /tmp/rd/design-D/
1. DESIGN.md (Korean, short declarative sentences, no long dashes, no mid-sentence colon). Sections: tree and core types with creator and reader per type; Step 0-9 to module map; per invariant I1-I8 the structure that blocks it and the bypass that remains; weaknesses; what a human must still decide; current-code to D table (keep/split/drop/new); NEW_TERMS needing GLOSSARY entries. Label every claim MEASURED, READ or GUESS.
2. trace.csv for all 348 requirement IDs (req_id,module,mechanism,notes), mechanism in {type,import,runtime,test,human,none}. IMPORTANT: use ONE convention and state it. A row may use type/import/runtime ONLY if the skeleton really implements it; otherwise use `test` (a test would verify it) or `human` or `none`. Add a column `skeleton_backed` (yes/no).
3. skeleton/roadleak_d/ (type annotated, `pyright` 0 errors, report the real output) and tests under skeleton/tests/ that run with pytest.
4. attacks/ plus RESULTS.md. Run for real. Cover EVERY attack category the earlier designs used (read their RESULTS.md and reproduce the equivalent against D so numbers are comparable: I1 delta-lock/import boundary/typecheck/importlib/forged clearance/hand-made input, I2 float64 and shared noise, I3 quantus.ROAD, I4 numbers only from prereg, I5 out/ immutability, I6 stale resume incl. weights, maps, images, settings, lying model hash, I7 lock reads and pairs/gate hash and moved tag and code committed after the tag, I8 gate list) PLUS new ones for D1-D5 and the provenance fix (ImagePair(clean=shortcut,...), a forged provenance record, locked_paths edit after the tag, analysis/verdict.py edit after the tag, analysis other file edit allowed and reported by changed_since_lock, a Step 7 author weakening verify). Table columns: invariant | attack | outcome (blocked by import error / type error / exception / NOT blocked) | evidence (real trimmed output). Report the totals and the NOT blocked list. Also re-measure on D the old stale-shard defect idea so the comparison is direct.
5. replay.md for E1..E8 (which D files change; docs-only noted). Say clearly these are estimates because the real changes touched only docs.
6. toy_run.py + TOY_OUTPUT.txt: synthetic 20 image pairs, fake deterministic predictor, two rankings, two k values. Steps: leaked_part_size (Step 2 style); counterfactual scoring (Step 5 style) written as shards; pairs.json written; lock.json written and tag delta-lock in the scratch repo; Step 7 start verify; ActualImputation (scale 0.5 and 1) and PlaceboImputation scoring with the real Quantus selfcheck; INTERRUPT Step 7 midway and resume (must pass verify because shards are git-ignored); manifest.json written after scoring and committed; collect verifies the manifest; then change the model weights hash and show a stale cell is refused; then a new run.
7. Measure: skeleton line counts (wc -l), pyright output, pytest output.

## Honesty
Do not invent numbers. If something fails or cannot be tested, say so. A NOT blocked attack is a finding, report it. Do not spawn further subagents.

## Final reply (under 250 words)
Paths, trace row counts by mechanism and the skeleton_backed count, attack totals (blocked/total) and the NOT blocked list in one line each, replay counts E1..E8, line counts, pyright and pytest results, NEW_TERMS count, and the three biggest remaining weaknesses.
