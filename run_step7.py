"""The only file outside step7/ that may import step7 (docs/experiment.md 3.2).

Order: verify the delta-lock, read the locked values from their tags, run the Quantus self check, score the three
imputations, then write the shard manifest once and hand it to the human to commit.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from roadleak import paths
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import DeltaLockClearance, verify_delta_lock
from roadleak.provenance.run import Preregistered
from roadleak.scoring.cells import score_cells
from roadleak.scoring.collect import write_manifest
from roadleak.scoring.key import AttributionMaps, Model
from roadleak.step7.imputations import ActualImputation, PlaceboImputation
from roadleak.step7.selfcheck import run_selfcheck
from roadleak.types import ImagePair, RoadSpec


def leaked_imputations(clearance: DeltaLockClearance, scales: Sequence[float]) -> list[Any]:
    return [ActualImputation(clearance, s) for s in scales] + [PlaceboImputation(clearance)]


def run_step7(
    reg: Preregistered,
    *,
    models: Sequence[Model],
    pairs: Sequence[ImagePair],
    rankings: Sequence[AttributionMaps],
    noise_seeds: Sequence[int],
    spec: RoadSpec,
    scales: Sequence[float],
    require_push: bool,
    selfcheck_rows: int = 100,
    finish: bool = True,
    stop_after: int | None = None,
) -> dict[str, Any]:
    """`stop_after` exists so a test can interrupt the run in the middle and resume it."""
    clearance = verify_delta_lock(reg, require_push=require_push)
    expected = reg.prereg_at(paths.PREREG_V1_TAG)
    if float(expected["sigma"]) != float(spec.sigma):
        raise RuntimeError(f"sigma {spec.sigma} is not the prereg value {expected['sigma']}")
    if sorted(noise_seeds) != sorted(expected["noise_seeds_measure"]):
        raise RuntimeError(f"noise seeds {list(noise_seeds)} are not the prereg value {expected['noise_seeds_measure']}")
    if sorted(scales) != sorted(expected["leaked_part_scales"]):
        raise RuntimeError(f"scales {list(scales)} are not the prereg value {expected['leaked_part_scales']}")
    values = DeltaLockValues(clearance)
    locked_ids = values.gate_passed_models.ids()
    if sorted(m.id for m in models) != sorted(locked_ids):
        raise RuntimeError(f"models {sorted(m.id for m in models)} are not the locked gate-passed list {sorted(locked_ids)}")
    result = run_selfcheck(clearance, pairs=pairs, rankings=rankings, spec=spec, noise_seeds=noise_seeds, n_rows=selfcheck_rows)
    leaked = leaked_imputations(clearance, scales)
    computed = 0
    for imputation in leaked:
        for model in models:
            if stop_after is not None and computed >= stop_after:
                return {"selfcheck": result, "cells": computed, "interrupted": True}
            computed += score_cells(
                reg, model=model, pairs=pairs, rankings=rankings, imputation=imputation,
                noise_seeds=noise_seeds, spec=spec, clearance=clearance,
            )
    if finish:
        # the self check is written before the manifest: if the process dies between the two, the next run must still
        # be able to record it, and the manifest (which gates on the shards) is the last thing written
        if not reg.exists(paths.SELFCHECK):
            reg.write_once(paths.SELFCHECK, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
        if not reg.exists(paths.ACTUAL_MANIFEST):
            labels = {"by_scale": {f"{i.scale:g}": i.label for i in leaked if isinstance(i, ActualImputation)},
                      "leak_control": next(i.label for i in leaked if isinstance(i, PlaceboImputation))}
            write_manifest(reg, "actual", labels=labels)
    return {"selfcheck": result, "cells": computed, "interrupted": False}
