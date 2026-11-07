"""Step 6 writes lock.json. It derives the passed-model list by rule and never takes a subset argument.

Committing, tagging `delta-lock` and pushing stay with the human (the lock-delta skill).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from roadleak import paths
from roadleak.provenance.gitio import path_hash, show
from roadleak.provenance.lock.schema import (
    SCHEMA_VERSION,
    GatePassedModel,
    GatePassedModels,
    LockError,
    LockFile,
    OrderCertainPairs,
)
from roadleak.provenance.prereg import as_lock_writer
from roadleak.provenance.run import Preregistered
from roadleak.types import sha_bytes


def canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _committed(reg: Preregistered, name: str) -> bytes:
    """A Step 4/5 output as committed in HEAD and equal to the working copy. Uncommitted inputs cannot be locked."""
    blob = show(reg.repo, "HEAD", reg.rel(name))
    if reg.read(name) != blob:
        raise LockError(f"{name} differs from HEAD; commit it before the lock")
    return blob


def select_gate_passed(reg: Preregistered) -> GatePassedModels:
    """Derived from models/gate.json and the prereg thresholds. Every passing model is in, none can be dropped."""
    p = reg.prereg_at(paths.PREREG_V2_TAG)
    rows = json.loads(_committed(reg, paths.GATE))
    for role, key in (("main", "n_main_models"), ("negative_control", "n_negative_control_models")):
        have = sum(r["role"] == role for r in rows)
        if have != p[key]:
            raise LockError(f"gate.json has {have} {role} rows but prereg-v2 says {p[key]} were trained")
    main = [r for r in rows if r["role"] == "main" and r["gate"] >= p["gate_main_min"]]
    neg = [r for r in rows if r["role"] == "negative_control" and r["gate"] <= p["gate_negative_control_max"]]
    if len(main) < p["min_main_pass"] or len(neg) < p["min_negative_control_pass"]:
        raise LockError(
            f"gate shortfall: main {len(main)}/{p['min_main_pass']}, negative control {len(neg)}/{p['min_negative_control_pass']}: go back to Step 4"
        )
    return GatePassedModels(GatePassedModel(r["id"], r["role"], r["checkpoint_sha256"]) for r in main + neg)


def write_lock(reg: Preregistered) -> Path:
    """Pure function of the prereg-v2 tag, models/gate.json, pairs.json, the counterfactual manifest and HEAD code."""
    pairs_blob = _committed(reg, paths.PAIRS)
    OrderCertainPairs.from_bytes(pairs_blob)  # schema check before anything is locked
    manifest_blob = _committed(reg, paths.COUNTERFACTUAL_MANIFEST)
    v2 = reg.prereg_at(paths.PREREG_V2_TAG)
    proposal = as_lock_writer(reg.prereg_at(paths.PREREG_V1_TAG))  # the team's Step 0 proposal
    lock = LockFile(
        schema_version=SCHEMA_VERSION,
        run=reg.name,
        pairs_sha256=sha_bytes(pairs_blob),
        gate_passed_models=tuple(select_gate_passed(reg)),
        summary_range_sha256=sha_bytes(canon(list(v2["summary_range_ks"]))),
        equivalence_bound=float(proposal.proposal("equivalence_bound")),
        direction_prediction=str(proposal.proposal("direction_prediction")),
        placebo_size_rule=dict(proposal.proposal("placebo_size_rule")),
        locked_paths={p: path_hash(reg.repo, "HEAD", p) for p in paths.LOCKED_PATHS},
        counterfactual_manifest_sha256=sha_bytes(manifest_blob),
    )
    return reg.write_once(paths.LOCK, lock.to_bytes())
