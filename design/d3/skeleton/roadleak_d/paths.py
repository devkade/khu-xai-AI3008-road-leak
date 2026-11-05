"""Every output file name under out/<run>/ in one place (E8 named outputs by content, not by Step number).

Small json files are committed (.gitignore keeps out/**/*.json, *.csv, *.md); parquet shards are ignored by git,
so an interrupted Step 7 leaves a clean tree and can be resumed (DESIGN.md D1).
"""

from __future__ import annotations

LOCK = "lock.json"
PAIRS = "pairs.json"
GATE = "models/gate.json"
DATASET_MANIFEST = "dataset-manifest.json"
EXPOSURE = "checks/exposure.json"
IDENTITY = "checks/identity.json"
IMPL_COMPARE = "checks/impl-compare.json"
SELFCHECK = "checks/step7-selfcheck.json"
COUNTERFACTUAL_DIR = "scores/counterfactual"
ACTUAL_DIR = "scores/actual"
MANIFEST_NAME = "manifest.json"
COUNTERFACTUAL_MANIFEST = f"{COUNTERFACTUAL_DIR}/{MANIFEST_NAME}"
ACTUAL_MANIFEST = f"{ACTUAL_DIR}/{MANIFEST_NAME}"

DELTA_LOCK_TAG = "delta-lock"
PREREG_V1_TAG = "prereg-v1"
PREREG_V2_TAG = "prereg-v2"
PREREG_FILE = "configs/prereg.yaml"

# Code that the lock covers (DESIGN.md D2). analysis/ other files and steps/ are not locked on purpose.
LOCKED_PATHS = (
    "src/roadleak_d/imputation",
    "src/roadleak_d/scoring",
    "src/roadleak_d/step7",
    "src/roadleak_d/analysis/verdict.py",
)


def shard(kind: str, model_id: str, noise_seed: int, ranking: str, imputation: str) -> str:
    """One shard per cell (model, noise seed, ranking, imputation)."""
    base = COUNTERFACTUAL_DIR if kind == "counterfactual" else ACTUAL_DIR
    return f"{base}/{model_id}/{noise_seed}-{ranking}-{imputation}.parquet"
