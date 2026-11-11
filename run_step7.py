"""The only file outside step7/ that may import step7 (docs/experiment.md 3.2).

Order: verify the delta-lock, read the locked values from their tags, run the Quantus self check, score the three
imputations, then write the shard manifest once (with the self check result inside) and hand it to the human to
commit. The manifest is the only git-visible file Step 7 writes, and it is written last in one atomic step, so a
run that dies at any point leaves only git-ignored shards and resumes with the same command.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from roadleak import paths
from roadleak.provenance.lock.read import DeltaLockValues
from roadleak.provenance.lock.verify import DeltaLockClearance, verify_delta_lock
from roadleak.provenance.run import Preregistered
from roadleak.scoring.cells import require_counterfactual_cell, score_cells
from roadleak.scoring.collect import verify_manifest, write_manifest
from roadleak.scoring.key import AttributionMaps, Model
from roadleak.steps.step7.imputations import ActualImputation, PlaceboImputation
from roadleak.steps.step7.selfcheck import run_selfcheck
from roadleak.types import ImagePair, RoadSpec


def leaked_imputations(clearance: DeltaLockClearance, scales: Sequence[float]) -> list[Any]:
    return [ActualImputation(clearance, s) for s in scales] + [PlaceboImputation(clearance)]


def run_step7(
    reg: Preregistered,
    *,
    models: Sequence[Model],
    pairs: Sequence[ImagePair],
    rankings: Sequence[AttributionMaps] | Mapping[str, Sequence[AttributionMaps]],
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
    if isinstance(rankings, Mapping):
        if set(rankings) != set(locked_ids):
            raise ValueError("rankings must cover exactly the locked model ids")
        by_model = rankings
    else:
        by_model = {model.id: rankings for model in models}
    # Validate all comparisons before building a leaked imputation or writing any shard.
    verify_manifest(reg, "counterfactual")
    for model in models:
        if not by_model[model.id]:
            raise ValueError(f"model {model.id} has no rankings")
        for maps in by_model[model.id]:
            for seed in noise_seeds:
                require_counterfactual_cell(reg, model, pairs, maps, seed, spec)
    all_maps = [maps for model in models for maps in by_model[model.id]]
    result = run_selfcheck(clearance, pairs=pairs, rankings=all_maps, spec=spec, noise_seeds=noise_seeds, n_rows=selfcheck_rows)
    leaked = leaked_imputations(clearance, scales)
    computed = 0
    for imputation in leaked:
        for model in models:
            if stop_after is not None and computed >= stop_after:
                return {"selfcheck": result, "cells": computed, "interrupted": True}
            computed += score_cells(
                reg, model=model, pairs=pairs, rankings=by_model[model.id], imputation=imputation,
                noise_seeds=noise_seeds, spec=spec, clearance=clearance,
            )
    if finish and not reg.exists(paths.ACTUAL_MANIFEST):
        labels = {"by_scale": {f"{i.scale:g}": i.label for i in leaked if isinstance(i, ActualImputation)},
                  "leak_control": next(i.label for i in leaked if isinstance(i, PlaceboImputation))}
        write_manifest(reg, "actual", labels=labels, selfcheck=result)
    return {"selfcheck": result, "cells": computed, "interrupted": False}
