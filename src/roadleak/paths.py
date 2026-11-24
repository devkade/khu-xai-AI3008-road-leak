"""Every output file name under out/<run>/ in one place (E8 named outputs by content, not by Step number).

Small json files are committed (.gitignore keeps out/**/*.json, *.csv, *.md); parquet shards are ignored by git,
so an interrupted Step 7 leaves a clean tree and can be resumed (DESIGN.md D1).
"""

from __future__ import annotations

LOCK = "lock.json"
PAIRS = "pairs.json"
GATE = "models/gate.json"
CHECKPOINTS = "models/checkpoints.json"
DATASET_MANIFEST = "dataset-manifest.json"
EXPOSURE = "checks/exposure.json"
IDENTITY = "checks/identity.json"
IMPL_COMPARE = "checks/impl-compare.json"
IMPL_COMPARE_INDEPENDENT = "checks/impl-compare-independent.json"
COUNTERFACTUAL_DIR = "scores/counterfactual"
ACTUAL_DIR = "scores/actual"
MANIFEST_NAME = "manifest.json"
COUNTERFACTUAL_MANIFEST = f"{COUNTERFACTUAL_DIR}/{MANIFEST_NAME}"
ACTUAL_MANIFEST = f"{ACTUAL_DIR}/{MANIFEST_NAME}"

DELTA_LOCK_TAG = "delta-lock"
STEP7_ENTRYPOINT = "src/roadleak/steps/step7_run.py"
PREREG_V1_TAG = "prereg-v1"
PREREG_V2_TAG = "prereg-v2"
PREREG_FILE = "configs/prereg.yaml"
REGISTRATION = "registration.json"

# What the lock covers (DESIGN.md D2). `types.py` and `run_step7.py` are in because they decide the erased region,
# the stored noise, which models Step 7 runs and when it stops; leaving them out would make the hash a decoration.
# `stats.py` is in because every interval and p-value the verdict reads comes from it, and `step8_shapes.py` because
# it holds the watermark-shape hypothesis rules (#69). The other files of steps/ are not locked on purpose.
LOCKED_PATHS = (
    "src/roadleak/types.py",
    "src/roadleak/imputation",
    "src/roadleak/scoring",
    "src/roadleak/steps/step7",
    STEP7_ENTRYPOINT,
    "src/roadleak/stats.py",
    "src/roadleak/steps/step9_verdict.py",
    "src/roadleak/steps/step8_shapes.py",
    "run_step7.py",
)


def shard(kind: str, model_id: str, noise_seed: int, ranking: str, imputation: str) -> str:
    """One shard per cell (model, noise seed, ranking, imputation)."""
    base = COUNTERFACTUAL_DIR if kind == "counterfactual" else ACTUAL_DIR
    return f"{base}/{model_id}/{noise_seed}-{ranking}-{imputation}.parquet"
